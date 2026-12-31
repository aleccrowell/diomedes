# One pace per driver and race in the lap model (#210).
#
# A driver's laps in one race share a good or bad day: team-mates' gaps vary 12 to 16 times as much from race to race as
# independent laps allow. And most of a car's change from race to race is gone at the next one: a random walk alone
# (#108) read each weekend as a lasting step, and so leant on the last race.
#
# Everything that is the same on all of a driver's laps in a race is put in one value t[d, r], and the laps see only that:
#
#     t[d, r] = m[d, r] + w[car, r] + v[d, r],   w ~ N(0, τ_cw),   v ~ N(0, τ_dr),
#     m = driver + career slope + age curve + the car's slow drift (the race walk) + its circuit slopes.
#
# - t is sampled itself, with this as its prior: about 50 laps pin it far tighter than τ_dr, and the drivers' levels,
#   walks and slopes then meet the laps only through a small Gaussian.
# - w is integrated out: the cars' two t's are correlated given m (`driver_race_logpdf`).
# - Starts, in- and out-laps and restarts use the same t, so career terms are on every lap. Laps behind the safety car
#   don't (`OtherLaps.pace`): there the data show no pace of driver or car.

"""
    DriverRaces(d::LapData, rwk::RaceWalk)

The driver-races of `d` (every driver and race with a lap, start or other lap): their driver, car-season, race, walk state
and age terms (`agec`, `abin`, from `d`'s clean laps of that driver and season), `group`, the car they ran in
(car-season × race) and `sizes` its drivers. `cells` maps laps and starts to them, in the form of a `RaceWalk`, so that
the lap likelihoods read t where they read the race walk's states.
"""
struct DriverRaces
    comp::Vector{Int}
    mach::Vector{Int}
    race::Vector{Int}
    state::Vector{Int}
    agec::Vector{Float64}
    abin::Vector{Int}
    group::Vector{Int}
    sizes::Vector{Int}
    cells::RaceWalk
end
function DriverRaces(d::LapData, rwk::RaceWalk)
    key, comp, mach, race = Dict{Tuple{Int, Int}, Int}(), Int[], Int[], Int[]
    function cell(c, m, r)
        return get!(key, (c, r)) do
            push!(comp, c); push!(mach, m); push!(race, r); length(comp)
        end
    end
    lap = [cell(d.comp[j], d.mach[j], d.race[j]) for j in eachindex(d.y)]
    start = [cell(d.s_comp[j], d.s_mach[j], d.s_race[j]) for j in eachindex(d.s_y)]
    foreach(k -> cell(d.x_comp[k], d.x_mach[k], d.x_race[k]), eachindex(d.x_y))
    st = Dict{Tuple{Int, Int}, Int}()
    for j in eachindex(d.y)
        st[(d.mach[j], d.race[j])] = rwk.lap[j]
    end
    for j in eachindex(d.s_y)
        st[(d.s_mach[j], d.s_race[j])] = rwk.start[j]
    end
    state = [st[(m, r)] for (m, r) in zip(mach, race)]
    agec, abin = driver_race_ages(comp, race, d)
    gid = Dict{Tuple{Int, Int}, Int}()
    group = [get!(gid, (m, r), length(gid) + 1) for (m, r) in zip(mach, race)]
    sizes = [count(==(g), group) for g in 1:length(gid)]
    n = length(comp)
    cells = RaceWalk(zeros(Int, n), falses(n), zeros(n), zeros(n), zeros(n), race, [count(==(r), race) for r in eachindex(d.races)], String[], lap, start)
    return DriverRaces(comp, mach, race, state, agec, abin, group, sizes, cells)
end

# each driver-race's centred age and age bin: the same on all of a driver's laps in a season
function driver_race_ages(comp, race, d::LapData)
    a = Dict{Tuple{Int, Int}, Tuple{Float64, Int}}()
    for j in eachindex(d.y)
        a[(d.comp[j], d.race_season[d.race[j]])] = (d.agec[j], d.abin[j])
    end
    v = [get(a, (c, d.race_season[r]), (0.0, 0)) for (c, r) in zip(comp, race)]
    return first.(v), last.(v)
end
"`dr` with the ages of `d` (the joint model moves `d.agec` to its shared centres)."
function with_ages(dr::DriverRaces, d::LapData)
    agec, abin = driver_race_ages(dr.comp, dr.race, d)
    return DriverRaces(dr.comp, dr.mach, dr.race, dr.state, agec, abin, dr.group, dr.sizes, dr.cells)
end

"""
    driver_race_means(a, sl, fage, cx, xr, dr::DriverRaces, race_x) -> Vector

m[d, r]: driver `a`, career slope `sl` × centred age, age curve `fage`, the car's race-walk state `xr` and its circuit
slopes `cx` (as `circuit_term`), per driver-race.
"""
driver_race_means(a, sl, fage, cx, xr, dr::DriverRaces, race_x) = _driver_race_means(a, sl, fage, cx, xr, (; dr, race_x))
function _driver_race_means(a, sl, fage, cx, xr, k::NamedTuple)
    (; dr, race_x) = k
    nm = length(cx) ÷ max(size(race_x, 2), 1)
    T = promote_type(eltype(a), eltype(sl), eltype(fage), eltype(cx), eltype(xr))
    return T[
        a[dr.comp[i]] + sl[dr.comp[i]] * dr.agec[i] + (dr.abin[i] > 0 ? fage[dr.abin[i]] : zero(T)) + xr[dr.state[i]] +
            circuit_term(cx, race_x, dr.mach[i], dr.race[i], nm) for i in eachindex(dr.comp)
    ]
end
function ChainRulesCore.rrule(::typeof(_driver_race_means), a, sl, fage, cx, xr, k::NamedTuple)
    (; dr, race_x) = k
    nm = length(cx) ÷ max(size(race_x, 2), 1)
    function pullback(Δ)
        g = ChainRulesCore.unthunk(Δ)
        ga, gsl, gf, gcx, gx = zeros(length(a)), zeros(length(sl)), zeros(length(fage)), zeros(length(cx)), zeros(length(xr))
        for i in eachindex(dr.comp)
            w, c = g[i], dr.comp[i]
            ga[c] += w; gsl[c] += w * dr.agec[i]; gx[dr.state[i]] += w
            dr.abin[i] > 0 && (gf[dr.abin[i]] += w)
            for q in axes(race_x, 2)
                gcx[(q - 1) * nm + dr.mach[i]] += w * race_x[dr.race[i], q]
            end
        end
        return NoTangent(), ga, gsl, gf, gcx, gx, NoTangent()
    end
    return _driver_race_means(a, sl, fage, cx, xr, k), pullback
end
for Ts in _TA_OR_CONST, Tf in _TA_OR_CONST, Tc in _TA_OR_CONST
    @eval ReverseDiff.@grad_from_chainrules _driver_race_means(
        a::ReverseDiff.TrackedArray, sl::$Ts, fage::$Tf, cx::$Tc, xr::ReverseDiff.TrackedArray, k::NamedTuple
    )
end

"""
    driver_race_logpdf(e, τd, τc, dr::DriverRaces) -> Real

Log density of the driver-races' deviations `e = t - m`: v + w with v ~ N(0, τd) per driver and w ~ N(0, τc) shared by a
car's drivers in the race, w integrated out. For a car with k drivers, S = Σe, Q = Σe², V = τd² + k·τc²:
log p = -(k log 2π + (k - 1) log τd² + log V + Q/τd² - τc²·S²/(τd²·V)) / 2.
"""
driver_race_logpdf(e, τd, τc, dr::DriverRaces) = _driver_race_logpdf(e, τd, τc, (; dr.group, dr.sizes))
function _driver_race_logpdf(e, τd, τc, k::NamedTuple)
    S, Q = zeros(eltype(e), length(k.sizes)), zeros(eltype(e), length(k.sizes))
    for i in eachindex(e)
        S[k.group[i]] += e[i]; Q[k.group[i]] += e[i]^2
    end
    A, B = τd^2, τc^2
    return sum(
        -(n * log(2π) + (n - 1) * log(A) + log(A + n * B) + q / A - B * s^2 / (A * (A + n * B))) / 2
            for (n, s, q) in zip(k.sizes, S, Q)
    )
end
function ChainRulesCore.rrule(::typeof(_driver_race_logpdf), e, τd, τc, k::NamedTuple)
    S, Q = zeros(length(k.sizes)), zeros(length(k.sizes))
    for i in eachindex(e)
        S[k.group[i]] += e[i]; Q[k.group[i]] += e[i]^2
    end
    A, B = τd^2, τc^2
    val, gA, gB = 0.0, 0.0, 0.0
    c = zeros(length(S))
    for j in eachindex(S)
        n, s, q = k.sizes[j], S[j], Q[j]
        V = A + n * B
        val -= (n * log(2π) + (n - 1) * log(A) + log(V) + q / A - B * s^2 / (A * V)) / 2
        gA += -((n - 1) / A + 1 / V - q / A^2 + B * s^2 * (V + A) / (A * V)^2) / 2
        gB += (-n / V + s^2 / V^2) / 2
        c[j] = B * s / (A * V)
    end
    ge = [c[k.group[i]] - e[i] / A for i in eachindex(e)]
    gs = (2τd * gA, 2τc * gB)
    pullback(Δ) = (NoTangent(), Δ .* ge, Δ * gs[1], Δ * gs[2], NoTangent())
    return val, pullback
end
ReverseDiff.@grad_from_chainrules _driver_race_logpdf(
    e::ReverseDiff.TrackedArray, τd::ReverseDiff.TrackedReal, τc::ReverseDiff.TrackedReal, k::NamedTuple
)

"""
    walk_centred_logpdf(xr, sd, rwk::RaceWalk) -> Real

The log density of a race walk's states given that each race's mean state is 0 (#210), at states `xr` that have it
(`center_by`). Only then is it a density: at states with other means the part that takes the means' own density out grows
as (mean / step sd)², and with a small step sd no pin on the means holds them (a chain of the first fit ran off so).
"""
walk_centred_logpdf(xr, sd, rwk::RaceWalk) = walk_states_logpdf(xr, sd, rwk.prev) + walk_mean_logpdf(xr, sd, rwk)

"""
    walk_mean_logpdf(xr, sd, rwk::RaceWalk) -> Real

What conditioning a race walk on zero mean state per race adds to its log density at states `xr` with zero means: the
walk's own density of the race means comes out (with it in, every race held one step too many and the step sd came out
about 5 % low). Race r's mean, given the race before, is N(p, V) with p the mean of the states' predecessors and
V = Σ sd² / n²; minus its log density at 0 is (log V + p²/V) / 2 (and a constant).
"""
function walk_mean_logpdf(xs, sd, rwk::RaceWalk)
    first_of = [findfirst(==(r), rwk.race) for r in eachindex(rwk.counts)]
    m(v) = (v .- center_by(v, rwk.race, rwk.counts))[first_of]
    V = m(sd .^ 2) ./ rwk.counts
    p = m(xs .- walk_diffs(xs, rwk.prev))
    return sum(log.(V) .+ p .^ 2 ./ V) / 2
end
