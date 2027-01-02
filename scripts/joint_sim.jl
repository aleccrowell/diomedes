# Known-answer test of the joint model (#210): simulate a smaller data set from known values, then fit it as the real one.
#
#   julia --project scripts/joint_sim.jl check|fit <seed> <chain> [draws=300] [warmup=300] [race=2010-2020] [laps=2021]
#   julia --project scripts/joint_sim.jl report <seed> [chains=2]
#
# The covariates, calendar, tyres and traffic are the real ones; every pace, effect and loss is drawn from the model, at
# the levels and scales of one draw of the real fit (`levels=<block>`, default chain `seed mod 4`'s last saved block). `check` compares the row terms (joint_terms.jl) with the model's own likelihood and stops.
# Writes output/sim<seed>_truth.jls and output/sim<seed>_chain<k>_block<j>.jls.
using Diomedes, Statistics, Printf, Random, Serialization, CSV, DataFrames
using Accessors: @set
import Turing
import MCMCDiagnosticTools as MDT
include("gap_data.jl"); include("joint_setup.jl"); include("joint_labels.jl"); include("joint_carry.jl"); include("joint_terms.jl")
const D = Diomedes
opt(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit = 2)[2]))
args = filter(a -> !occursin('=', a), ARGS)
action, seed = args[1], parse(Int, args[2])

"A start file cut to this data's seasons: the seasons' steps have no labels, and end in the same season."
function cut_start(start, jm)
    n = jm.args.rm.args.cov.n_seasons - 1
    v, m = copy(start.values), copy(start.Minv)
    for q in ("race.e_κ", "race.e_π_rw", "race.e_λ_rw")
        v[q], m[q] = v[q][(end - n + 1):end], m[q][(end - n + 1):end]
    end
    return merge(start, (; values = v, Minv = m))
end

"`v` with the levels and scales (not the standardised terms, nor what has an entry per race, driver or car) of a real draw."
function real_levels(v, real)
    std_term(k) = startswith(string(k), r"[uz]_|e_")
    take(a, b) = NamedTuple(
        k => (haskey(b, k) && !(x isa NamedTuple) && !std_term(k) && length(x) <= 14 && length(x) == length(b[k]) ? b[k] : x) for (k, x) in pairs(a)
    )
    return merge(take(v, real), (; race = take(v.race, real.race), lap = take(v.lap, real.lap)))
end

"Known values: `v`'s levels and scales, every effect drawn given them."
function draw_truth(rng, v, jm)
    rm, lm, jd = jm.args.rm, jm.args.lm, jm.args.jd
    d, dr, rwk, xl, g = lm.args.d, lm.args.dr, lm.args.rw.rwk, lm.args.xl, rm.args.g
    std_(nt) = map(((k, x),) -> k => (x isa AbstractVector && startswith(string(k), r"[uz]_|e_age") ? randn(rng, length(x)) : x), collect(pairs(nt)))
    θ = merge((; std_(v)...), (; race = (; std_(v.race)...), lap = (; std_(v.lap)...)))
    θ = merge(θ, (; a = θ.σ_a .* randn(rng, length(θ.a))))
    θ = @set θ.race.μ_γ = mean(θ.race.γ)                         # the races' paces are the real ones, so this is their level
    κ = D.season_pace_scale(θ.race)
    θ = @set θ.race.b_mach = θ.race.σ_mach .* κ[rm.args.cov.mach_season] .* randn(rng, length(g.machines))
    κL, nr = κ[end] * exp(θ.l_κ), length(jd.race_idx)
    al = [i <= nr ? κL * θ.a[i] + θ.τ_l * randn(rng) : κL * θ.σ_a * randn(rng) for i in jd.lap_idx]
    l = θ.lap
    # the cars' drift: each race's states given the race before, their mean 0 (how the model pins them)
    sd = D.race_walk_sd(l.τ_cr, l.τ_co, l.σ0_ch, l.δ_own, l.δ_reg, rwk)
    x = zeros(length(sd))
    for r in sort(unique(rwk.race))
        js = findall(==(r), rwk.race)
        x[js] = [rwk.first[j] ? 0.0 : x[rwk.prev[j]] for j in js] .+ sd[js] .* randn(rng, length(js))
        x[js] .-= sd[js] .^ 2 ./ sum(abs2, sd[js]) .* sum(x[js])
    end
    l = merge(
        l, (;
            xt_cr = x .+ lm.args.rw.W * (al .- mean(al)), δ = l.μ_δ .+ l.τ_δ .* randn(rng, length(l.δ)),
            lπ_r = l.a_π .+ d.race_track * l.β_track_π .+ l.τ_rl[1] .* randn(rng, length(d.races)),
            lλ_r = l.a_λ .+ d.race_track * l.β_track_λ .+ l.τ_rl[2] .* randn(rng, length(d.races)),
            κπ_r = l.κ_fp[1] .+ l.τ_κr[1] .* randn(rng, length(d.races)), κλ_r = l.κ_fp[2] .+ l.τ_κr[2] .* randn(rng, length(d.races)),
            ν_x = l.μ_x[xl.gt] .+ l.τ_x[xl.gt] .* randn(rng, length(xl.gt)),
        )
    )
    θ = merge(θ, (; a_l = al, lap = l))
    m, _ = lap_race_means(θ, jm)
    w = l.τ_cw .* randn(rng, length(dr.sizes))
    return @set θ.lap.t_dr = m .+ w[dr.group] .+ l.τ_dr .* randn(rng, length(m))
end

"The joint model on data drawn from it at θ."
function simulate_joint(rng, θ, jm)
    rm, lm = jm.args.rm, jm.args.lm
    g, d, inc = rm.args.g, lm.args.d, lm.args.inc
    r, L = race_row_terms(θ, jm), lap_row_terms(θ, jm)
    z = [r.μ[i] + r.σ * randn(rng) + (rand(rng) < r.q[i] ? randexp(rng) * (rand(rng) < r.ρ ? r.λ2 : r.λ[i]) : 0.0) for i in eachindex(r.μ)]
    nt, w = length(g.y), g.hi .- g.lo
    lo = g.lo .+ w .* floor.((z[(nt + 1):end] .- g.lo) ./ w)     # a lapped car: the interval its gap falls in, on a fixed grid
    ys = map((L.clean, L.start, L.other)) do s
        [s.e[j] + s.σ[j] * randn(rng) + (rand(rng) < s.q[j] ? s.λ[j] * randexp(rng) : 0.0) for j in eachindex(s.e)]
    end
    rows = [Tuple{Int, Int}[] for _ in inc.comp]            # each driver-race's laps, as (segment, row)
    for (s, grp) in enumerate((inc.gc, inc.gs, inc.go)), j in eachindex(grp)
        push!(rows[grp[j]], (s, j))
    end
    for k in eachindex(rows)
        rand(rng) < L.inc.π[k] || continue
        s, j = rand(rng, rows[k])
        ys[s][j] += randexp(rng) * (rand(rng) < L.inc.ρI ? L.inc.λI2 : L.inc.λI1)[inc.race[k]]
    end
    d2 = LapData((f === :y ? ys[1] : f === :s_y ? ys[2] : f === :x_y ? ys[3] : getfield(d, f) for f in fieldnames(LapData))...)
    rm2 = paceloss_effects(values(merge(rm.args, (; g = @set(@set(@set(g.y = z[1:nt]).lo = lo).hi = lo .+ w))))...)
    return D.joint_scaled_model(rm2, lap_effects(values(merge(lm.args, (; d = d2)))...), jm.args.jd, jm.args.lapage, jm.args.incident)
end

function setup()
    y0, y1 = split(opt("race", "2010-2020"), "-")
    l0, l1 = parse.(Int, split(opt("laps", "2021") * "-" * opt("laps", "2021"), "-"))[[1, end]]
    f = "output/sim_setup_one_$(y0)_$(y1)_$(l0)_$(l1).jls"
    if !isfile(f)
        serialize(f, (joint_race_model(; mode = "jolpica$y0-$y1+partial"), joint_lap_model(; seasons = l0:l1)))
    end
    R, L = deserialize(f)
    jm = joint_effects(R.rm, L.lm, JointDrivers(R.g, L.d); dev = :scaled)
    v, _ = joint_carry(cut_start(deserialize("output/start_chain1.jls"), jm), jm)
    rng = Xoshiro(seed)
    lev = opt("levels", "")
    if lev == ""
        fs = filter(f -> occursin(Regex("^\\Q$(joint_tag())\\E.*_chain$(seed % 4 + 1)_block\\d+\\.jls\$"), f), readdir("output"))
        lev = joinpath("output", argmax(f -> parse(Int, match(r"block(\d+)", f)[1]), fs))
    end
    ch = D.block_chain(lev)
    println("levels and scales: the last draw of $lev")
    θ = draw_truth(rng, real_levels(v, nest_draw(D.draw_params(ch, size(ch[:σ_a], 1)))), jm)
    for k in (:σ_a, :τ_l, :τ_slope, :τ_inc, :l_κ)
        println("  $k ", round(θ[k]; digits = 3))
    end
    for k in (:τ_rl, :τ_κr, :a_πi, :a_λi, :τ_dr, :τ_cw, :τ_cr, :β_track_π, :κ_fp, :σ_x, :g1)
        println("  lap.$k ", round.(θ.lap[k]; digits = 3))
    end
    println("  races' loss shares ", sort(round.(1 ./ (1 .+ exp.(-θ.lap.lπ_r)); digits = 2)))
    return θ, simulate_joint(rng, θ, jm)
end

if action in ("check", "fit")
    θ, js = setup()
    println("race $(js.args.rm.args.g); $(js.args.lm.args.d); $(js.args.jd)")
    DP = Turing.DynamicPPL
    vi = last(DP.init!!(js, DP.VarInfo(js), Turing.InitFromParams(θ), DP.UnlinkAll()))
    own = rows_loglik(θ, js)
    @printf("log likelihood at the truth: model %.4f, row terms %.4f (race %.4f, laps %.4f)\n", DP.getloglikelihood(vi), sum(own), own...)
    flush(stdout)
    isapprox(DP.getloglikelihood(vi), sum(own); rtol = 1.0e-8) || error("the row terms differ from the model")
    action == "check" && exit()
    k = parse(Int, args[3])
    k == 1 && serialize("output/sim$(seed)_truth.jls", (; θ, js))
    start = deserialize("output/start_chain$k.jls")
    v0, M0 = joint_carry(cut_start(start, js), js)           # as a fit of real data starts
    t = @elapsed ch = D.run_nuts_checkpointed(
        js, Turing.InitFromParams(v0), "output/sim$(seed)_chain$k"; n_samples = parse(Int, opt("draws", "300")), n_adapts = parse(Int, opt("warmup", "300")),
        δ = 0.8, block = 50, seed = 500 + k, progress_log = stdout, log_every = 25, external = lap_warm_sampler(M0, start.ϵ; δ = 0.8)
    )
    @printf("SAVED chain %d after %.1f min, mean steps %.1f\n", k, t / 60, mean(ch[:n_steps]))
elseif action == "report"
    (; θ, js) = deserialize("output/sim$(seed)_truth.jls")
    chains = map(1:parse(Int, opt("chains", "2"))) do k
        fs = filter(isfile, ["output/sim$(seed)_chain$(k)_block$j.jls" for j in 1:40])
        ch = reduce(vcat, D.block_chain.(fs))
        [nest_draw(D.draw_params(ch, i)) for i in 1:size(ch[:σ_a], 1)]
    end
    n = minimum(length, chains)
    function row(name, f)
        A = reshape(reduce(hcat, [Float64.(f.(c[1:n])) for c in chains]), n, length(chains), 1)
        tv, a, s = f(θ), mean(A), std(A)
        return @printf("%-13s truth %7.3f  fit %7.3f ± %.3f  z %+.1f  R-hat %.3f  ESS %4.0f\n", name, tv, a, s, (a - tv) / s, MDT.rhat(A)[1], MDT.ess(A)[1])
    end
    κL(t) = shared_terms(t, js).κL
    row("κ_L", κL)
    for k in keys(θ)
        θ[k] isa Real && row(string(k), t -> t[k])
    end
    for part in (:race, :lap), k in keys(θ[part])
        x = θ[part][k]
        x isa Real ? row("$part.$k", t -> t[part][k]) : length(x) <= 9 && foreach(i -> row("$part.$k[$i]", t -> t[part][k][i]), eachindex(x))
    end
    draws = reduce(vcat, chains)
    function covers(name, T)
        A, tr = reduce(hcat, [T(t) for t in draws]), T(θ)
        lo, hi = [quantile(r, 0.05) for r in eachrow(A)], [quantile(r, 0.95) for r in eachrow(A)]
        mu, sd = vec(mean(A; dims = 2)), vec(std(A; dims = 2))
        return @printf("%-26s n %4d  90%% intervals cover %.0f%%  corr %.3f  rms error %.3f  mean sd %.3f\n", name, length(tr), 100mean(lo .<= tr .<= hi), cor(mu, tr), sqrt(mean(abs2, mu .- tr)), mean(sd))
    end
    cen(x) = x .- mean(x)
    covers("race drivers", t -> cen(t.a)); covers("lap drivers", t -> cen(t.a_l)); covers("driver-races", t -> cen(t.lap.t_dr))
    covers("cars' drift", t -> last(lap_race_means(t, js))); covers("race cars", t -> t.race.b_mach)
    covers("races' loss share, 0-1", t -> 1 ./ (1 .+ exp.(-t.lap.lπ_r)))
    covers("races' loss share, logit", t -> t.lap.lπ_r); covers("races' loss size", t -> t.lap.lλ_r)
    covers("loss share by field pace", t -> t.lap.κπ_r); covers("loss size by field pace", t -> t.lap.κλ_r)
    covers("traffic by circuit", t -> D.traffic_circuit_devs(t.lap.τ_tc, t.lap.u_tc, length(js.args.lm.args.ctx.tcirc)))
else
    error("unknown action $action (check, fit, report)")
end
