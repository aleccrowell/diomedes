# The fixes of the pre-refit review of the F1 model (#210).

const FD210 = Base.require(Base.PkgId(Base.UUID("f6369f11-7733-5829-9624-2563aa707210"), "ForwardDiff"))

@testset "race times from laps, on a clock without stoppages (#210)" begin
    # 20 laps of 100 s; a 2000 s stoppage that the winner and the retiree carry in lap 11, the others in lap 10
    car(pace, stop; n = 20) = [pace * 1000 + (l == stop ? 2.0e6 : 0.0) for l in 1:n]
    T = Dict("w" => car(100.0, 11), "a" => car(100.5, 10), "b" => car(101.0, 10), "r" => car(100.2, 11; n = 13))
    laps = DataFrame(
        series = "f1", season = 2016, event_id = "2016-01", competitor_id = vcat((fill(c, length(v)) for (c, v) in T)...),
        lap = vcat((1:length(v) for v in values(T))...), time_ms = vcat(values(T)...), position = Union{Missing, Int}[missing for _ in 1:73]
    )
    res = DataFrame(
        series = "f1", season = 2016, event_id = "2016-01", stage_id = "race", competitor_id = ["w", "a", "b", "r"],
        machine_id = ["m1", "m1", "m2", "m2"], time_ms = Union{Missing, Float64}[4.0e6, 4.01e6, 4.0e6 + 500, missing],
        suspended_ms = 2.0e6, laps = Union{Missing, Int}[20, 20, 20, 13], status = ["Finished", "Finished", "Finished", "Engine"],
        classified = [true, true, true, false], position = Union{Missing, Int}[1, 2, 3, missing]
    )
    raw = cumulative_laps(laps)
    # at lap 10 the raw cumulative times put the winner and the retiree 2000 s ahead of the others
    @test raw[("2016-01", "a")][10] - raw[("2016-01", "w")][10] ≈ 2.0e6 + 5000
    @test_throws ErrorException partial_gaps(res, raw; trim = 3)
    clock = racing_clock(res, laps)
    @test clock[("2016-01", "w")] ≈ 1.0e5 .* (1:20) && clock[("2016-01", "r")][end] ≈ 13 * 100_200
    pg = partial_gaps(res, clock; trim = 3)
    @test only(pg.y_hat) ≈ 100 * log(1.002) atol = 1.0e-6
    # the official time of "b" is its gap to the car ahead (Abu Dhabi 2020): the laps give the real one
    fixed = lap_race_times(res, clock)
    g = prepare_gaps(fixed)
    y(c) = g.y[findfirst(==(c), g.rows.competitor_id[g.rows.kind .== :timed])]
    @test y("a") ≈ 100 * log(1.005) && y("b") ≈ 100 * log(1.01)
    # a "+N Laps" car that stopped before the winner finished is a retirement; one at the flag has its exact gap
    res2 = copy(res); res2.status[4] = "+7 Laps"
    @test lap_race_times(res2, clock).status[4] == "Retired"
    slow = copy(laps[laps.competitor_id .== "r", :]); slow.time_ms .= [160_000 + (l == 11 ? 2.0e6 : 0.0) for l in 1:13]
    l3 = vcat(laps[laps.competitor_id .!= "r", :], slow)
    f3 = lap_race_times(res2, racing_clock(res2, l3))
    @test f3.status[4] == "+7 Laps" && f3.own_time_ms[4] ≈ 13 * 160_000 + 2.0e6
    # official times corrected from a table
    tab = tempname(); write(tab, "event_id,competitor_id,field,seconds\n2016-01,,winner,4100\n2016-01,a,gap,12\n")
    c = correct_official_times(res; path = tab)
    @test c.time_ms[1] ≈ 4.1e6 && c.time_ms[2] ≈ 4.112e6 && c.time_ms[3] ≈ 4.1e6 + 500
    @test isempty(setdiff(unique(correct_official_times(DataFrame(res)).event_id), ["2016-01"]))
end

@testset "shared cars (#210)" begin
    res = DataFrame(
        series = "f1", season = 1951, event_id = "1951-01", stage_id = "race", competitor_id = ["a", "b", "c", "d"],
        machine_id = ["m1", "m1", "m2", "m2"], time_ms = Union{Missing, Float64}[1.0e6, 1.0e6, 1.01e6, 1.02e6],
        suspended_ms = 0.0, laps = Union{Missing, Int}[20, 20, 20, 20], status = "Finished", classified = true,
        position = Union{Missing, Int}[1, 1, 2, 3]
    )
    r2 = copy(res); r2.event_id .= "1951-02"; r2.position .= [1, 2, 3, 4]
    m = merge_shared_cars(vcat(res, r2))
    @test nrow(m) == 7 && m.shared_with[1] == "b" && all(ismissing, m.shared_with[2:end])
    g = prepare_gaps(m)
    sc = Diomedes.SharedCars(g)
    a = [1.0, 3.0, 5.0, 7.0]
    o = Diomedes.shared_offsets(a, sc)
    @test count(!iszero, o) == 1 && a[g.t_comp[findfirst(!iszero, o)]] + only(filter(!iszero, o)) == 2.0      # the mean of a and b
    f(x) = sum(abs2, Diomedes.shared_offsets(x, sc) .- 0.3)
    @test Diomedes.ReverseDiff.gradient(f, a) ≈ FD210.gradient(f, a)
end

@testset "one pace per driver and race (#210)" begin
    lt, rows = lap_golden_data()
    d = prepare_laps(lt, rows; pits = :inferred)
    rwk = Diomedes.RaceWalk(zeros(Int, 0), Bool[], Float64[], Float64[], Float64[], Int[], Int[], String[], Int[], Int[])
    # a walk state per car-season and race, without the car tables
    ks = sort(unique(vcat(collect(zip(d.mach, d.race)), collect(zip(d.s_mach, d.s_race)))))
    id = Dict(k => i for (i, k) in enumerate(ks))
    prev = [i > 1 && ks[i - 1][1] == k[1] ? i - 1 : 0 for (i, k) in enumerate(ks)]
    n = length(ks); rc = last.(ks)
    rwk = Diomedes.RaceWalk(prev, prev .== 0, zeros(n), zeros(n), zeros(n), rc, [count(==(r), rc) for r in eachindex(d.races)], string.(ks), [id[k] for k in zip(d.mach, d.race)], [id[k] for k in zip(d.s_mach, d.s_race)])
    dr = Diomedes.DriverRaces(d, rwk)
    @test length(dr.comp) == length(unique(vcat(collect(zip(d.comp, d.race)), collect(zip(d.s_comp, d.s_race)))))
    @test all(j -> (dr.comp[dr.cells.lap[j]], dr.race[dr.cells.lap[j]]) == (d.comp[j], d.race[j]), eachindex(d.y))
    @test all(i -> rwk.race[dr.state[i]] == dr.race[i], eachindex(dr.comp))
    # the scatter's density, with the car's part integrated out: a multivariate normal per car and race
    rng = Xoshiro(210); e = randn(rng, length(dr.comp)); τd, τc = 0.3, 0.2
    want = sum(1:length(dr.sizes)) do k
        i = findall(==(k), dr.group)
        logpdf(Distributions.MvNormal(zeros(length(i)), τd^2 * [a == b for a in i, b in i] .+ τc^2), e[i])
    end
    @test Diomedes.driver_race_logpdf(e, τd, τc, dr) ≈ want
    f(x) = Diomedes.driver_race_logpdf(x[3:end], x[1], x[2], dr)
    x = vcat(τd, τc, e)
    _, pb = Diomedes.ChainRulesCore.rrule(Diomedes._driver_race_logpdf, e, τd, τc, (; dr.group, dr.sizes))
    _, ge, gd, gc = pb(1.0)
    @test vcat(gd, gc, ge) ≈ FD210.gradient(f, x)
    # the means and their rule
    nc, nm, nx = length(d.competitors), length(d.machines), rand(rng, length(d.races), 2)
    p = (randn(rng, nc), randn(rng, nc), randn(rng, length(d.age_years)), randn(rng, 2nm), randn(rng, n))
    m = Diomedes.driver_race_means(p..., dr, nx)
    c = 1
    @test m[c] ≈ p[1][dr.comp[c]] + p[2][dr.comp[c]] * dr.agec[c] + (dr.abin[c] > 0 ? p[3][dr.abin[c]] : 0.0) + p[5][dr.state[c]] +
        p[4][dr.mach[c]] * nx[dr.race[c], 1] + p[4][nm + dr.mach[c]] * nx[dr.race[c], 2]
    w = randn(rng, length(m))
    _, pb = Diomedes.ChainRulesCore.rrule(Diomedes._driver_race_means, p..., (; dr, race_x = nx))
    G = pb(w)[2:6]
    for k in 1:5
        fk(v) = sum(w .* Diomedes.driver_race_means((q == k ? v : p[q] for q in 1:5)..., dr, nx))
        isempty(p[k]) || @test G[k] ≈ FD210.gradient(fk, p[k])
    end
    # the walk given zero race means: its density times this factor integrates to 1 over the contrasts. With two cars and
    # one step, x = (u, -u) at both races, the conditional of the second contrast is N(first, τ/√2) in u
    w2 = Diomedes.RaceWalk([0, 0, 1, 2], [true, true, false, false], zeros(4), zeros(4), zeros(4), [1, 1, 2, 2], [2, 2], fill("", 4), Int[], Int[])
    sd = [1.0, 1.0, 0.1, 0.1]
    lp(u, v) = Diomedes.walk_states_logpdf([u, -u, v, -v], sd, w2.prev) + Diomedes.walk_mean_logpdf([u, -u, v, -v], sd, w2)
    want2(u, v) = logpdf(Normal(0, 1 / √2), u) + logpdf(Normal(u, 0.1 / √2), v)
    @test lp(0.3, 0.35) - lp(0.3, 0.1) ≈ want2(0.3, 0.35) - want2(0.3, 0.1)
    # … and as a function of the step sd, where the factor matters (it was one step sd per race too many)
    at(s, v) = (q = [1.0, 1.0, s, s]; Diomedes.walk_states_logpdf([0.3, -0.3, v, -v], q, w2.prev) + Diomedes.walk_mean_logpdf([0.3, -0.3, v, -v], q, w2))
    @test at(0.2, 0.4) - at(0.1, 0.4) ≈ logpdf(Normal(0.3, 0.2 / √2), 0.4) - logpdf(Normal(0.3, 0.1 / √2), 0.4)
    # against the walk's joint Gaussian conditioned on its race means, at any step sd: 4 cars, 3 races, one car missing
    # race 2, one new at race 3 (so that the predecessors' mean isn't 0)
    race, prev = [1, 1, 1, 2, 2, 3, 3, 3, 3], [0, 0, 0, 1, 2, 4, 5, 3, 0]
    w3 = Diomedes.RaceWalk(prev, prev .== 0, zeros(9), zeros(9), zeros(9), race, [3, 2, 4], fill("", 9), Int[], Int[])
    P = [prev[i] == j ? 1.0 : 0.0 for i in 1:9, j in 1:9]
    M = [race[j] == r ? 1 / w3.counts[r] : 0.0 for r in 1:3, j in 1:9]
    N = nullspace(M)
    gap = map((1.0e-3, 0.05, 1.0)) do s
        sd3 = ifelse.(prev .== 0, 1.0, s)
        # race by race, the states less their mean direction (B): a normal given the race before
        byrace(x) = sum(1:3) do r
            i = findall(==(r), race)
            B = nullspace(ones(1, length(i)))
            K = Symmetric(B' * Diagonal(1 ./ sd3[i] .^ 2) * B)
            e = B' * x[i] - K \ (B' * ((P * x)[i] ./ sd3[i] .^ 2))
            (logdet(K) - e' * K * e) / 2
        end
        x1, x2 = N * (s .* randn(Xoshiro(1), 6)), N * (s .* randn(Xoshiro(2), 6))
        d = [Diomedes.walk_centred_logpdf(x, sd3, w3) - byrace(x) for x in (x1, x2)]
        @test d[1] ≈ d[2]
        d[1]
    end
    @test gap[1] ≈ gap[2] ≈ gap[3]
end

@testset "laps neutralised by the clock, pit-lane starts (#210)" begin
    lt, rows = lap_golden_data()
    d0 = prepare_laps(lt, rows; pits = :inferred)
    r = d0.rows[findfirst(==(5), d0.rows.lap), :]
    k = (r.event_id, r.competitor_id)
    d1 = prepare_laps(lt, rows; pits = :inferred, neutral = Set([(k..., 5)]), pitlane = Set([k]))
    gone = setdiff(Set(zip(d0.rows.event_id, d0.rows.competitor_id, d0.rows.lap)), Set(zip(d1.rows.event_id, d1.rows.competitor_id, d1.rows.lap)))
    @test (k..., 5) in gone && all(x -> (x[1], x[2]) == k && x[3] in (5, 6), gone)      # that car's lap and its restart lap only
    @test length(d1.s_y) == length(d0.s_y) - (any(j -> d0.races[d0.s_race[j]] == k[1] && d0.competitors[d0.s_comp[j]] == k[2], eachindex(d0.s_y)))
    cond = DataFrame(event_id = "e", driver_number = [1, 1, 2], lap = [3, 4, 4], neutral = [1, 0, 1])
    @test Diomedes.neutral_laps(cond, Dict(("e", 1) => "a", ("e", 2) => "b")) == Set([("e", "a", 3), ("e", "b", 4)])
end

@testset "each race's own loss share and size (#210)" begin
    lt, rows = lap_golden_data()
    LDF, LDP = Turing.DynamicPPL.LogDensityFunction, Turing.LogDensityProblems
    d = prepare_laps(lt, rows; pits = :inferred, alllaps = true)
    c = LapContext(d, lt; traffic = true)
    ctx = LapContext(c.tbin, c.tnames, [0.4 * sin(0.9j) for j in eachindex(d.y)], true, true, true)
    kw = (; starts = true, slopes = true, ctx, cond = lap_golden_conditions(d, lt), alllaps = true, incident = true)
    m0, m = lap_effects(d; kw...), lap_effects(d; kw..., raceloss = true)
    nr = length(d.races)
    # races at the shared values: the same likelihood as the model without the term
    vn(model) = Turing.DynamicPPL.link!!(Turing.DynamicPPL.VarInfo(Xoshiro(3), model), model)
    rd, fd = LDF(m; adtype = Diomedes.gap_sampler().adtype), LDF(m; adtype = AutoForwardDiff())
    rg, rg0 = NamedTuple(getfield(rd, :_varname_ranges)), NamedTuple(getfield(LDF(m0), :_varname_ranges))
    n, n0 = LDP.dimension(rd), LDP.dimension(LDF(m0))
    @test n == n0 + 2nr + 2
    x = lap_golden_x(n)
    for (k, r) in pairs(rg)
        s = string(k)
        (startswith(s, "σ") || startswith(s, "τ") || k in (:δ_own, :δ_reg, :δ_λi)) && (x[r.range] .= 0.3 .+ abs.(x[r.range]))
    end
    x[rg.a_πi.range] .= -1.0
    x[rg.τ_rl.range] .= [0.8, 0.4]
    v1, g1 = LDP.logdensity_and_gradient(rd, x)
    v2, g2 = LDP.logdensity_and_gradient(fd, x)
    @test v1 ≈ v2 && isapprox(g1, g2; rtol = 1.0e-7, atol = 1.0e-8)
    x[rg.lπ_r.range] .= x[rg.a_π.range]; x[rg.lλ_r.range] .= x[rg.a_λ.range]
    x0 = zeros(n0)
    foreach(k -> x0[rg0[k].range] = x[rg[k].range], keys(rg0))
    H = Turing.truncated(Normal(0, 1); lower = 0)
    want = nr * (logpdf(Normal(0, 0.8), 0.0) + logpdf(Normal(0, 0.4), 0.0)) + logpdf(H, 0.8) + logpdf(H, 0.4)
    @test LDP.logdensity(LDF(m), x) - LDP.logdensity(LDF(m0), x0) ≈ want
    # one race's share only moves that race's laps; the prior is the normal one
    e = [0.3, -0.7, 1.1]
    @test Diomedes.race_loss_logpdf(e, 0.6) ≈ sum(logpdf.(Normal(0, 0.6), e))
end

@testset "each race's own slopes of the losses on the field pace (#210)" begin
    lt, rows = lap_golden_data()
    LDF, LDP = Turing.DynamicPPL.LogDensityFunction, Turing.LogDensityProblems
    d = prepare_laps(lt, rows; pits = :inferred, alllaps = true)
    c = LapContext(d, lt; traffic = true)
    ctx = LapContext(c.tbin, c.tnames, [0.4 * sin(0.9j) for j in eachindex(d.y)], true, true, true)
    kw = (; starts = true, slopes = true, ctx, cond = lap_golden_conditions(d, lt), alllaps = true, incident = true, raceloss = true)
    m0, m = lap_effects(d; kw...), lap_effects(d; kw..., racekappa = true)
    nr = length(d.races)
    rd, fd = LDF(m; adtype = Diomedes.gap_sampler().adtype), LDF(m; adtype = AutoForwardDiff())
    rg, rg0 = NamedTuple(getfield(rd, :_varname_ranges)), NamedTuple(getfield(LDF(m0), :_varname_ranges))
    n, n0 = LDP.dimension(rd), LDP.dimension(LDF(m0))
    @test n == n0 + 2nr + 2
    x = lap_golden_x(n)
    for (k, r) in pairs(rg)
        s = string(k)
        (startswith(s, "σ") || startswith(s, "τ") || k in (:δ_own, :δ_reg, :δ_λi)) && (x[r.range] .= 0.3 .+ abs.(x[r.range]))
    end
    x[rg.a_πi.range] .= -1.0
    x[rg.τ_κr.range] .= [0.4, 0.1]
    x[rg.κπ_r.range] .= [0.3 * (-1)^r + 0.05r for r in 1:nr]; x[rg.κλ_r.range] .= [0.1 * (-1)^r - 0.03r for r in 1:nr]
    v1, g1 = LDP.logdensity_and_gradient(rd, x)
    v2, g2 = LDP.logdensity_and_gradient(fd, x)
    @test v1 ≈ v2 && isapprox(g1, g2; rtol = 1.0e-7, atol = 1.0e-8)
    # a race whose laps are nearly all held up (the loss share rounds to 1), or none of them: still a true gradient
    for s in (300.0, -3000.0)
        y = copy(x); y[first(rg.κπ_r.range)] = s
        v, g = LDP.logdensity_and_gradient(rd, y)
        @test isfinite(v) && all(isfinite, g)
        u = [0.1 * sin(3.1i) for i in 1:n]
        @test isapprox((LDP.logdensity(rd, y .+ 1.0e-6 .* u) - LDP.logdensity(rd, y .- 1.0e-6 .* u)) / 2.0e-6, dot(g, u); rtol = 1.0e-4)
    end
    # races at the shared slopes: the same likelihood as the model without the term
    x[rg.κπ_r.range] .= x[first(rg.κ_fp.range)]; x[rg.κλ_r.range] .= x[last(rg.κ_fp.range)]
    x0 = zeros(n0)
    foreach(k -> x0[rg0[k].range] = x[rg[k].range], keys(rg0))
    H(s) = Turing.truncated(Normal(0, s); lower = 0)
    want = nr * (logpdf(Normal(0, 0.4), 0.0) + logpdf(Normal(0, 0.1), 0.0)) + logpdf(H(2.0), 0.4) + logpdf(H(0.5), 0.1)
    @test LDP.logdensity(LDF(m), x) - LDP.logdensity(LDF(m0), x0) ≈ want
    @test_throws ArgumentError lap_effects(d; kw..., ctx = LapContext(c.tbin, c.tnames, zeros(length(d.y)), true, false, true), racekappa = true)
end

@testset "incidents of one size (#210)" begin
    lt, rows = lap_golden_data()
    LDF, LDP = Turing.DynamicPPL.LogDensityFunction, Turing.LogDensityProblems
    d = prepare_laps(lt, rows; pits = :inferred, alllaps = true)
    c = LapContext(d, lt; traffic = true)
    ctx = LapContext(c.tbin, c.tnames, [0.4 * sin(0.9j) for j in eachindex(d.y)], true, true, true)
    kw = (; starts = true, slopes = true, ctx, cond = lap_golden_conditions(d, lt), alllaps = true, incident = true, raceloss = true, racekappa = true)
    m0, m = lap_effects(d; kw...), lap_effects(d; kw..., onesize = true)
    rd, fd = LDF(m; adtype = Diomedes.gap_sampler().adtype), LDF(m; adtype = AutoForwardDiff())
    rg, rg0 = NamedTuple(getfield(rd, :_varname_ranges)), NamedTuple(getfield(LDF(m0), :_varname_ranges))
    n, n0 = LDP.dimension(rd), LDP.dimension(LDF(m0))
    @test n == n0 - 2 && Set(setdiff(keys(rg0), keys(rg))) == Set((:a_ρi, :δ_λi))
    x = lap_golden_x(n)
    for (k, r) in pairs(rg)
        s = string(k)
        (startswith(s, "σ") || startswith(s, "τ") || k in (:δ_own, :δ_reg)) && (x[r.range] .= 0.3 .+ abs.(x[r.range]))
    end
    x[rg.a_πi.range] .= -1.0
    v1, g1 = LDP.logdensity_and_gradient(rd, x)
    v2, g2 = LDP.logdensity_and_gradient(fd, x)
    @test v1 ≈ v2 && isapprox(g1, g2; rtol = 1.0e-7, atol = 1.0e-8)
    # the two-size model where the big size is the routine one, whatever the share
    x0 = zeros(n0)
    foreach(k -> x0[rg0[k].range] = x[rg[k].range], keys(rg))
    δ = 1.0e-12
    for ρ in (-3.0, 1.0)
        x0[rg0.a_ρi.range] .= ρ; x0[rg0.δ_λi.range] .= δ
        want = logpdf(Normal(log(0.05 / 0.95), 1), ρ) + logpdf(Turing.truncated(Normal(log(10), 1); lower = 0), δ)
        @test LDP.logdensity(LDF(m0), x0) - v1 ≈ want atol = 1.0e-6
    end
    @test_throws ArgumentError lap_effects(d; starts = true, onesize = true)
end
