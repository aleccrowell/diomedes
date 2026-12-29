using Diomedes
using DataFrames
using JSON3
using CSV
using Random
using Statistics
using LinearAlgebra
using Test
using Serialization: serialize, deserialize
using Dates: Date, Day
using Turing: logjoint
using Distributions: Normal, cdf, ccdf, logpdf
using ADTypes: AutoForwardDiff, AutoReverseDiff
import SpecialFunctions
import Turing
import Distributions

const FIXTURES = joinpath(@__DIR__, "fixtures")

# A circuit table (#81) for the races of `g`, in the columns of `circuit_table()`:
# five layouts shared across rounds and seasons, conditions cycling dry, dry, mixed, wet.
function synthetic_circuits(g, rng)
    evs = unique(g.rows.event_id)
    rnd = [parse(Int, last(e, 2)) for e in evs]
    return DataFrame(
        event_id = evs, season = [parse(Int, first(e, 4)) for e in evs],
        circuit_id = ["c$(r % 5)" for r in rnd], length_km = [4.0 + 0.3 * (r % 5) for r in rnd],
        street = rand(rng, length(evs)), W = rand(rng, 0:2, length(evs)), S = rand(rng, 0:2, length(evs)),
        temp_c = 15 .+ 15 .* rand(rng, length(evs)), condition = ["dry", "dry", "mixed", "wet"][mod1.(rnd, 4)]
    )
end

# Simulated circuit-racing results for the retirement model (#13): per season,
# `n_car` cars with two drivers each race `n_race` races of `L` laps. Retirement
# hazards per race distance: mechanical exp(a[1] + car), incident exp(a[2] + driver),
# collision exp(a[3] + β_col·driver), plus first-lap jumps exp(b1). Returns the
# results table (and the true effects as a second value with `truth = true`).
function sim_retirements(
        rng; n_season = 3, n_race = 6, n_car = 6, L = 50, a = [-1.0, -2.0, -2.5],
        b1 = [-3.0, -2.0, -1.5], σ_car = 0.6, σ_drv = 0.5, β_col = 0.5, truth = false
    )
    n_drv = 2n_car + 4
    drv = σ_drv .* randn(rng, n_drv)
    car = Dict{String, Float64}()
    rows = DataFrame()
    for s in 1:n_season
        seats = shuffle(rng, 1:n_drv)[1:2n_car]        # drivers change seats between seasons
        for c in 1:n_car
            car["c$(c)_$(2000 + s)"] = σ_car * randn(rng)
        end
        for r in 1:n_race, (j, dv) in enumerate(seats)
            c = cld(j, 2)
            η = [a[1] + car["c$(c)_$(2000 + s)"], a[2] + drv[dv], a[3] + β_col * drv[dv]]
            n, status = L, "Finished"
            for lap in 1:L
                h = exp.(η) .* (exp.(b1) .* (lap == 1) .+ 1 / L)
                if rand(rng) < 1 - exp(-sum(h))
                    k = findfirst(cumsum(h) ./ sum(h) .> rand(rng))
                    n, status = lap - 1, ("Engine", "Accident", "Collision")[k]
                    break
                end
            end
            push!(
                rows, (
                    series = "sim", season = 2000 + s, event_id = "$(2000 + s)-$r", stage_id = "race",
                    competitor_id = "d$dv", machine_id = "c$c", laps = n, status = status,
                )
            )
        end
    end
    return truth ? (rows, (; drv, car)) : rows
end

# log(Φ(b) - Φ(a)) at high precision, using whichever tail keeps the difference representable.
refdiff(a, b) = setprecision(BigFloat, 2048) do
    Float64(
        a > 0 ? log(ccdf(Normal(), big(a)) - ccdf(Normal(), big(b))) :
            log(cdf(Normal(), big(b)) - cdf(Normal(), big(a)))
    )
end

# Opt-in test groups (set the variable to "1"):
#   DIOMEDES_SLOW_TESTS     - model fitting with NUTS (minutes on small hardware)
#   DIOMEDES_NETWORK_TESTS  - hit the live APIs
opt_in(name) = get(ENV, name, "") == "1"

# Build a Jolpica cache directory holding one synthetic page for the 2019 season
# (rounds 1-2 only), so `JolpicaF1` can be exercised end-to-end without network.
function jolpica_fixture_cache()
    dir = mktempdir()
    races = [
        JSON3.read(read(joinpath(FIXTURES, "jolpica", "2019_$r.json"), String)).MRData.RaceTable.Races[1]
            for r in 1:2
    ]
    total = sum(length(r.Results) for r in races)
    page = Dict("MRData" => Dict("total" => string(total), "RaceTable" => Dict("Races" => races)))
    src = JolpicaF1(; cache_dir = dir)
    url = "$(src.base_url)/2019/results.json?limit=$(Diomedes.JOLPICA_PAGE)&offset=0"
    write(Diomedes.cache_path(dir, url), JSON3.write(page))
    return src
end


include(joinpath(@__DIR__,"lap_golden.jl"))
@testset "part" begin

    @testset "joint race + lap model (#128)" begin
        rng = Xoshiro(128)
        res = fetch_results(ErgastCSV(joinpath(FIXTURES, "ergast")), 2019)
        res2 = copy(res); res2.season .= 2020; res2.event_id .= replace.(res2.event_id, "2019" => "2020")
        g = prepare_gaps(vcat(res, res2))
        # laps (a later season, as in the joint fit) for three of the race's drivers and a rookie, in two cars,
        # with ages inside the race data's bins
        drv = [g.competitors[1:3]; "rookie"]
        birth = Dict(r.competitor_id => r.competitor_birth for r in eachrow(res))
        bd = [get(birth, c, Date(2000, 1, 1)) for c in drv]
        rows = DataFrame(
            series = "f1", season = 2021, event_id = repeat(["2021-01", "2021-02"]; inner = 4),
            competitor_id = repeat(drv, 2), machine_id = repeat(["m1", "m1", "m2", "m2"], 2),
            competitor_birth = repeat(bd, 2), event_date = repeat([Date(2019, 3, 17), Date(2019, 3, 31)]; inner = 4)
        )
        lt = DataFrame(
            series = String[], season = Int[], event_id = String[], competitor_id = String[], lap = Int[],
            time_ms = Float64[], position = Union{Missing, Int}[]
        )
        for e in ("2021-01", "2021-02"), (k, c) in enumerate(drv), l in 1:12
            push!(lt, ("f1", 2021, e, c, l, 90_000.0 * (1 + 0.002k + 0.001randn(rng)) * (l == 1 ? 1.1 : 1.0), missing))
        end
        d = prepare_laps(lt, rows; pits = :inferred)
        @test all(!isnan, d.comp_age) && length(d.age_years) >= 3
        jd = JointDrivers(g, d)
        nr, nl = length(g.competitors), length(d.competitors)
        @test jd.ids == [g.competitors; "rookie"] && length(jd.both) == 3
        @test jd.ids[jd.race_idx] == g.competitors && jd.ids[jd.lap_idx] == d.competitors
        @test jd.Sr * collect(1.0:length(jd.ids)) == jd.race_idx && jd.Sl * collect(1.0:length(jd.ids)) == jd.lap_idx
        @test size(jd.Pr) == (nr, 3) && size(jd.Pl) == (nl, 3) && sum(jd.Pr) == 3 && sum(jd.Pl) == 3

        rm = Diomedes.paceloss_effects(g; loss_duration = true, era = :rw, pace_scale = true, age = true, slopes = true)
        lm = lap_effects(d; slopes = true, age = true)
        @test_throws ArgumentError joint_effects(Diomedes.paceloss_effects(g; loss_duration = true, era = :rw, pace_scale = true), lm, jd)
        @test_throws ArgumentError joint_effects(rm, lap_effects(d), jd)
        # the common age centre: a race-only driver keeps the race model's own; the rookie the lap model's;
        # a driver in both has race results and lap seasons balanced around one reference
        rm2, lm2, lapage = Diomedes.joint_ages(rm, lm, jd)
        cr0, cr2 = rm.args.career_rows.rows, rm2.args.career_rows.rows
        ro = findfirst(c -> c ∉ drv, g.competitors)
        @test cr2.agec[cr2.comp .== ro] ≈ cr0.agec[cr0.comp .== ro]
        rk = findfirst(==("rookie"), d.competitors)
        @test lm2.args.d.agec[d.comp .== rk] ≈ d.agec[d.comp .== rk]
        b = 1                                                        # g.competitors[1], in both
        bl = findfirst(==(g.competitors[b]), d.competitors)
        nlr = length(unique(d.race[d.comp .== bl]))
        @test sum(cr2.agec[cr2.comp .== b]) + nlr * mean(lm2.args.d.agec[d.comp .== bl]) ≈ 0 atol = 1.0e-9
        @test g.age_years[lapage] == d.age_years

        # dev = :both (#128's first fit): a deviation in each part
        jm = joint_effects(rm, lm, jd; dev = :both)
        vns = string.(collect(keys(Turing.DynamicPPL.VarInfo(jm))))
        @test all(in(vns), ["σ_a", "a", "τ_l", "τ_age", "e_age", "τ_slope", "u_slope", "race.σ", "lap.σ"])
        @test !any(
            in(vns), [
                "race.σ_comp", "race.z_comp", "race.τ_slope", "race.u_slope", "race.τ_age", "race.e_age",
                "lap.σ_comp", "lap.a_comp", "lap.τ_slope", "lap.u_slope", "lap.τ_age", "lap.e_age",
            ]
        )
        # the joint log density = the shared priors + each submodel's with its driver terms given
        θr = (;
            σ_mach = 0.4, σ = 0.3, γ = 0.1 .* randn(rng, length(g.races)), μ_γ = 0.0, a_π = -1.5, a_λ = 0.5,
            β_dur_π = 0.05, β_dur_λ = -0.05, τ_π_rw = 0.1, τ_λ_rw = 0.1, e_π_rw = [0.2], e_λ_rw = [-0.1], τ_κ = 0.1,
            e_κ = [0.1], b_mach = 0.1 .* randn(rng, length(g.machines)),
        )
        nrl = length(d.races)
        θl = (;
            σ_mach = 0.3, σ = 0.5, b_mach = 0.1 .* randn(rng, length(d.machines)), μ_γ = 0.1,
            γ = 0.2 .* randn(rng, nrl), μ_δ = -1.0, τ_δ = 0.3, δ = randn(rng, nrl), β = [0.02, 0.01], a_π = -1.2, a_λ = 0.3,
        )
        na = length(g.age_years)
        θj = (;
            σ_a = 0.6, a = 0.5 .* randn(rng, length(jd.ids)), τ_r = 0.2, δ_r = 0.2 .* randn(rng, 3), τ_l = 0.1,
            δ_l = 0.1 .* randn(rng, 3), τ_age = 0.1, e_age = randn(rng, na - 1), τ_slope = 0.3, u_slope = randn(rng, length(jd.ids)),
        )
        a = θj.a
        ar = a[jd.race_idx] .+ jd.Pr * θj.δ_r
        al = a[jd.lap_idx] .+ jd.Pl * θj.δ_l
        @test al[end] == a[end]          # the rookie: lap effect = shared ability
        fage = Diomedes.age_curve(θj.τ_age, θj.e_age, rm.args.age_basis)
        sl = Diomedes.career_slopes(θj.τ_slope, θj.u_slope)
        H(s) = Turing.truncated(Normal(0, s); lower = 0)
        s0 = rm.args.ps.s
        lp_shared = logpdf(H(2s0), θj.σ_a) + sum(logpdf.(Normal(0, θj.σ_a), θj.a)) +
            logpdf(H(0.5), θj.τ_r) + sum(logpdf.(Normal(0, θj.τ_r), θj.δ_r)) +
            logpdf(H(0.5), θj.τ_l) + sum(logpdf.(Normal(0, θj.τ_l), θj.δ_l)) +
            logpdf(H(0.2s0), θj.τ_age) + sum(logpdf.(Normal(), θj.e_age)) +
            logpdf(H(0.5s0), θj.τ_slope) + sum(logpdf.(Normal(), θj.u_slope))
        want = lp_shared + logjoint(Diomedes.race_given(rm2, ar, fage, jd.Sr * sl), θr) +
            logjoint(Diomedes.lap_given(lm2, al, jd.Sl * sl, fage[lapage]), θl)
        @test logjoint(jm, (; θj..., race = θr, lap = θl)) ≈ want
        # given terms: each model as if it had sampled them (σ_comp = 1 and z = the drivers; a slope vector
        # with mean 0 as τ·(u - ū) with τ = 1; the age curve from the same steps on the model's own basis)
        slr = randn(rng, nr); slr .-= mean(slr)
        fr = Diomedes.age_curve(0.1, θj.e_age, rm.args.age_basis)
        @test Turing.DynamicPPL.loglikelihood(Diomedes.race_given(rm, ar, fr, slr), θr) ≈
            Turing.DynamicPPL.loglikelihood(
            rm, merge(
                θr, (;
                    σ_comp = 1.0, z_comp = ar, τ_age = 0.1, e_age = θj.e_age,
                    τ_slope = 1.0, u_slope = slr,
                )
            )
        )
        sll = randn(rng, nl); sll .-= mean(sll)
        el = randn(rng, length(d.age_years) - 1)
        fl = Diomedes.age_curve(0.05, el, lm.args.age_basis)
        @test Turing.DynamicPPL.loglikelihood(Diomedes.lap_given(lm, al, sll, fl), θl) ≈
            Turing.DynamicPPL.loglikelihood(
            lm, merge(
                θl, (;
                    σ_comp = 1.0, a_comp = al, τ_slope = 1.0, u_slope = sll,
                    τ_age = 0.05, e_age = el,
                )
            )
        )
        @test_throws DimensionMismatch logjoint(Diomedes.lap_given(lm, al[1:2], sll, fl), θl)
        # the gradient through both submodels (ReverseDiff, as the sampler) against ForwardDiff
        LDF = Turing.DynamicPPL.LogDensityFunction
        LDP = Turing.DynamicPPL.LogDensityProblems
        rd = LDF(jm, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
        fd = LDF(jm, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = AutoForwardDiff())
        for _ in 1:3
            x = 0.3 .* randn(rng, LDP.dimension(rd))
            @test LDP.logdensity_and_gradient(rd, x)[2] ≈ LDP.logdensity_and_gradient(fd, x)[2]
        end
        # starting values: race drivers, age curve and slopes from the race draw, the rookie from the lap draw,
        # the drivers in both with lap deviations that reproduce the lap draw
        rdraw = merge(
            θr, (;
                σ_comp = 0.5, z_comp = randn(rng, nr), τ_age = 0.1, e_age = randn(rng, na - 1), τ_slope = 0.4,
                u_slope = randn(rng, nr),
            )
        )
        ldraw = merge(θl, (; σ_comp = 0.3, a_comp = 0.2 .* randn(rng, nl), τ_slope = 0.2, u_slope = randn(rng, nl)))
        p = Diomedes.joint_init_values(rdraw, ldraw, jd; dev = :both)
        @test p.σ_a == 0.5 && all(iszero, p.δ_r) && p.τ_age == 0.1 && p.e_age == rdraw.e_age && p.τ_slope == 0.4
        @test !any(haskey(p.race, k) for k in (:z_comp, :τ_slope, :u_slope, :τ_age, :e_age))
        @test !any(haskey(p.lap, k) for k in (:a_comp, :τ_slope, :u_slope))
        @test p.u_slope[jd.race_idx] ≈ rdraw.u_slope .- mean(rdraw.u_slope) && p.u_slope[end] == 0
        aj = p.a
        @test aj[jd.race_idx] ≈ 0.5 .* (rdraw.z_comp .- mean(rdraw.z_comp))
        alj = aj[jd.lap_idx] .+ jd.Pl * p.δ_l
        @test alj .- mean(alj) ≈ ldraw.a_comp .- mean(ldraw.a_comp)
        ch = Turing.sample(
            Xoshiro(1), jm, Turing.NUTS(20, 0.8; adtype = Diomedes.gap_sampler().adtype), 10;
            progress = false, initial_params = joint_init(rdraw, ldraw, jd; dev = :both)
        )
        @test size(ch[:τ_l]) == (10, 1) && all(isfinite, Array(ch[:τ_l]))
        # dev = :lap (the default): a driver in both has a = their race effect and a lap deviation only
        jl = joint_effects(rm, lm, jd)
        vnl = string.(collect(keys(Turing.DynamicPPL.VarInfo(jl))))
        @test all(in(vnl), ["σ_a", "a", "τ_l", "δ_l"]) && !any(in(vnl), ["τ_r", "δ_r"])
        θl2 = (; (k => v for (k, v) in pairs(θj) if k ∉ (:τ_r, :δ_r))...)
        lp_l = lp_shared - logpdf(H(0.5), θj.τ_r) - sum(logpdf.(Normal(0, θj.τ_r), θj.δ_r))
        @test logjoint(jl, (; θl2..., race = θr, lap = θl)) ≈
            lp_l + logjoint(Diomedes.race_given(rm2, a[jd.race_idx], fage, jd.Sr * sl), θr) +
            logjoint(Diomedes.lap_given(lm2, al, jd.Sl * sl, fage[lapage]), θl)
        rdl = LDF(jl, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
        fdl = LDF(jl, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = AutoForwardDiff())
        let x = 0.3 .* randn(rng, LDP.dimension(rdl))
            @test LDP.logdensity_and_gradient(rdl, x)[2] ≈ LDP.logdensity_and_gradient(fdl, x)[2]
        end
        pl = Diomedes.joint_init_values(rdraw, ldraw, jd)
        @test !haskey(pl, :τ_r) && !haskey(pl, :δ_r) && pl.a == p.a && pl.δ_l == p.δ_l
        @test_throws ArgumentError joint_effects(rm, lm, jd; dev = :race)
        # dev = :scaled (#210): the lap part continues the race part's pace scale. A driver in both parts without a
        # deviation has the same advantage in the lap part, in %, as in the race part's last season times exp(l_κ)
        js = joint_effects(rm, lm, jd; dev = :scaled)
        θs = Diomedes.draw_params(Turing.sample(Xoshiro(5), js, Turing.Prior(), 1; progress = false))
        rs = NamedTuple(Symbol(string(k)[6:end]) => v for (k, v) in pairs(θs) if startswith(string(k), "race."))
        κL = Diomedes.season_pace_scale(rs)[end] * exp(θs.l_κ)
        q = Diomedes.joint_drivers(θs, jd)
        @test q.κL ≈ κL && length(q.a) == length(jd.ids) && q.a[jd.race_idx] == θs.a
        @test q.a_lap ≈ κL .* (jd.Sl * q.a) .+ jd.Pl * q.δ                     # as `joint_model`'s, with the scale
        on = merge(θs, (; a_l = κL .* (jd.Sl * q.a)))
        @test all(<(1.0e-12), abs.(Diomedes.joint_drivers(on, jd).δ))
        val(θ) = Turing.DynamicPPL.returned(js, Diomedes.joint_resume_values(θ))
        r = val(on)
        both = [(findfirst(==(i), jd.lap_idx), i) for i in jd.both]
        (la, ra), (lb, rb) = both[1], both[2]
        κ20 = Diomedes.season_pace_scale(rs)[end]
        @test r.a_l[la] - r.a_l[lb] ≈ κ20 * (r.a[ra] - r.a[rb]) * exp(θs.l_κ)
        # the prior: a_l ~ N(κ_L·a, τ_l) for drivers in both, N(0, κ_L·σ_a) for the others
        lpr(θ) = Turing.DynamicPPL.logprior(js, Diomedes.joint_resume_values(θ))
        k = findfirst(>(length(jd.race_idx)), jd.lap_idx)
        moved = copy(θs.a_l); moved[k] += 0.1; moved[la] -= 0.2
        @test lpr(merge(θs, (; a_l = moved))) - lpr(θs) ≈
            logpdf(Normal(0, κL * θs.σ_a), moved[k]) - logpdf(Normal(0, κL * θs.σ_a), θs.a_l[k]) +
            logpdf(Normal(κL * q.a[ra], θs.τ_l), moved[la]) - logpdf(Normal(κL * q.a[ra], θs.τ_l), θs.a_l[la])
        rds = LDF(js, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
        fds = LDF(js, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = AutoForwardDiff())
        x = 0.1 .* randn(rng, LDP.dimension(rds))
        @test LDP.logdensity_and_gradient(rds, x)[2] ≈ LDP.logdensity_and_gradient(fds, x)[2]
        # restarting a dev = :lap fit from a dev = :both draw: each driver in both keeps both effects
        let dr = (; θj..., Symbol("race.σ") => 0.3, Symbol("lap.σ") => 0.5)
            v = Diomedes.joint_restart_values(dr, jd)
            @test !haskey(v, :τ_r) && !haskey(v, :δ_r) && v.race.σ == 0.3 && v.lap.σ == 0.5 && v.τ_l == θj.τ_l
            @test v.a[jd.race_idx] ≈ ar                                      # the race effects
            @test v.a[jd.lap_idx] .+ jd.Pl * v.δ_l ≈ al                      # the lap effects
            @test v.a[setdiff(eachindex(v.a), jd.both)] == θj.a[setdiff(eachindex(v.a), jd.both)]
        end
        # the metric from a dev = :both fit, matched by name (τ_r, δ_r dropped)
        let (jr2, n2) = Diomedes.varranges(jl), (jo2, no2) = Diomedes.varranges(jm)
            Mm = Diomedes.joint_metric_from(jl, jm, collect(1.0:no2))
            @test length(Mm) == n2 && Mm[jr2["σ_a"]] == jo2["σ_a"] .* 1.0 && Mm[jr2["δ_l"]] == jo2["δ_l"] .* 1.0 &&
                Mm[jr2["race.σ"]] == jo2["race.σ"] .* 1.0
        end
        # the race model's starting values as a function (shared with fit_paceloss)
        iv = Diomedes.paceloss_init_values(
            g, rm; rng = Xoshiro(2), loss_duration = true, era = :rw, pace_scale = true,
            age = true, slopes = true
        )
        @test length(iv.z_comp) == nr && haskey(iv, :b_mach) && !haskey(iv, :z_mach) && length(iv.e_κ) == 1 &&
            length(iv.u_slope) == nr
        # the shared incident offsets (#128): the race part's dinc and the lap part's incident term, one
        # offset per driver given to both; each part keeps its own baseline and sizes
        rmi = Diomedes.paceloss_effects(
            g; loss_duration = true, era = :rw, pace_scale = true, age = true, slopes = true,
            big_loss = true, dinc = true
        )
        lmi = lap_effects(d; slopes = true, age = true, ctx = LapContext(d, lt; short = true), incident = true)
        @test_throws ArgumentError joint_effects(rmi, lm, jd)                       # the term in one part only
        @test_throws ArgumentError joint_effects(rm, lmi, jd)
        jmi = joint_effects(rmi, lmi, jd)
        vni = string.(collect(keys(Turing.DynamicPPL.VarInfo(jmi))))
        @test all(in(vni), ["τ_inc", "u_inc", "race.a_π", "race.a_ρ", "lap.a_πi", "lap.a_λi", "lap.a_ρi", "lap.δ_λi"])
        @test !any(in(vni), ["race.τ_dinc", "race.u_dinc", "lap.τ_inc", "lap.u_inc"])
        rdi = LDF(jmi, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
        fdi = LDF(jmi, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = AutoForwardDiff())
        for _ in 1:2
            x = 0.3 .* randn(rng, LDP.dimension(rdi))
            @test LDP.logdensity_and_gradient(rdi, x)[2] ≈ LDP.logdensity_and_gradient(fdi, x)[2]
        end
        # given offsets replace the race part's own
        ri = Diomedes.race_given(rmi, zeros(nr), zeros(length(g.age_years)), zeros(nr), zeros(nr))
        @test !haskey(NamedTuple(getfield(LDF(ri), :_varname_ranges)), :τ_dinc)
        rdrawi = merge(rdraw, (; a_ρ = -2.5, δ_λ2 = 2.0, τ_dinc = 0.3, u_dinc = randn(rng, nr)))
        ldrawi = merge(ldraw, (; a_ρ = -3.0, δ_λ2 = 1.5))
        pv = Diomedes.joint_init_values(rdrawi, ldrawi, jd; incident = true)
        @test pv.τ_inc == 0.3 && pv.u_inc[jd.race_idx] ≈ rdrawi.u_dinc .- mean(rdrawi.u_dinc) && pv.u_inc[end] == 0
        @test !haskey(pv.race, :τ_dinc) && !haskey(pv.lap, :a_ρ) && !haskey(pv.lap, :δ_λ2)
        @test pv.lap.a_πi == rdrawi.a_π && pv.lap.δ_λi == rdrawi.δ_λ2
        @test haskey(Diomedes.joint_init_values(rdrawi, ldrawi, jd).race, :τ_dinc)   # without: the race part's own
        # the warm metric: the lap part from a lap fit's variances, the race part and the shared terms
        # from a race fit's (here the same models, each variance its index), unit elsewhere
        jr, nj = Diomedes.varranges(jmi)
        lr, nlr = Diomedes.varranges(lmi)
        rr, nrr = Diomedes.varranges(rmi)
        Mw = Diomedes.joint_warm_metric(jmi, lmi, collect(1.0:nlr); race = (rmi, collect(1.0:nrr) .+ 1000))
        @test length(Mw) == nj && Mw[jr["lap.σ"]] == lr["σ"] .* 1.0 && Mw[jr["race.σ"]] == rr["σ"] .+ 1000.0
        @test Mw[jr["e_age"]] == rr["e_age"] .+ 1000.0 && Mw[jr["τ_inc"]] == rr["τ_dinc"] .+ 1000.0
        @test all(==(median(rr["u_dinc"] .+ 1000.0)), Mw[jr["u_inc"]])          # another length: the block's median
        @test all(==(1.0), Mw[jr["a"]]) && Mw[jr["lap.a_πi"]] == lr["a_πi"] .* 1.0   # here the lap fit has them
        @test Diomedes.joint_warm_metric(jmi, lmi, collect(1.0:nlr))[jr["race.σ"]] == [1.0]
        chi = Turing.sample(
            Xoshiro(1), jmi, Turing.NUTS(10, 0.8; adtype = Diomedes.gap_sampler().adtype), 5;
            progress = false, initial_params = joint_init(rdrawi, ldrawi, jd; incident = true)
        )
        @test all(isfinite, Array(chi[:τ_inc]))
    end


end
