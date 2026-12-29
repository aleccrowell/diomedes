# Held-out races (#120): the joint model with some races' data hidden.

"""
    hide_races(lm, races) -> model

The lap model `lm` (`lap_effects(…)`, or the joint model's lap part) without the data of `races` (event ids): their
clean laps, starts and other laps leave the likelihood. Every level stays, so parameters line up with a fit of the full
data, and those of a hidden race (its level, its cars' states in the race walk, its stint slope) follow their priors
given the other races: a draw of them is a prediction. The laps' covariates keep the centring of the full data; they
are known before a result is.
"""
function hide_races(lm, races)
    d, out = lm.args.d, Set(races)
    isempty(setdiff(out, d.races)) || throw(ArgumentError("races not in the data: $(join(setdiff(out, d.races), ", "))"))
    return hide_laps(lm, (c, r) -> d.races[r] in out)
end

"""
    hide_entries(lm, entries) -> model
    hide_entries(rm, entries) -> model

The lap model `lm`, or the race model `rm`, without the data of some drivers in some races: `entries` are pairs
(competitor id, event id). As `hide_races` and `hide_results`, every level stays; the others in those races stay in the
likelihood, measured against the mean of those left.
"""
function hide_entries(m, entries)
    out = Set{Tuple{String, String}}(entries)
    if hasproperty(m.args, :d)
        d = m.args.d
        return hide_laps(m, (c, r) -> (d.competitors[c], d.races[r]) in out)
    end
    g = m.args.g
    ev = _row_events(g)
    comp = g.competitors[vcat(g.t_comp, g.c_comp)]
    return hide_rows(m, [(c, e) ∉ out for (c, e) in zip(comp, ev)])
end

# the lap model without the laps for which `hidden(driver, race)`
function hide_laps(lm, hidden)
    d, a = lm.args.d, lm.args
    seen(comp, race) = [!hidden(c, r) for (c, r) in zip(comp, race)]
    k, ks, kx = seen(d.comp, d.race), seen(d.s_comp, d.s_race), seen(d.x_comp, d.x_race)
    # the laps and starts left per race, by which its mean is taken; a race with none left keeps its number (unused)
    left(race, keep, old) = (c = [count(==(r), race[keep]) for r in eachindex(d.races)]; ifelse.(c .> 0, c, old))
    race_n, s_race_n = left(d.race, k, d.race_n), left(d.s_race, ks, d.s_race_n)
    n, ns, nx = length(k), length(ks), length(kx)
    # a per-lap, per-start or per-other-lap vector keeps the seen races' entries
    laps(v) = length(v) == n ? v[k] : v
    d2 = LapData(
        (
            f in (:y, :comp, :mach, :race, :frac, :fracc, :stint, :agec, :posc, :lead, :stint_cd, :stint_cm, :era, :abin) ?
                getfield(d, f)[k] :
                f in (:s_y, :s_comp, :s_mach, :s_race, :s_grid, :s_abin) ? getfield(d, f)[ks] :
                f in (:x_y, :x_comp, :x_mach, :x_race, :x_type, :x_group) ? getfield(d, f)[kx] :
                f === :race_n ? race_n : f === :s_race_n ? s_race_n :
                f === :rows ? d.rows[k, :] : getfield(d, f) for f in fieldnames(LapData)
        )...
    )
    c = a.cond
    cond = LapConditions(
        (
            f in (:comp, :wet, :tt, :rain, :tage, :tage_cd, :tage_cm) ? laps(getfield(c, f)) : getfield(c, f)
                for f in fieldnames(LapConditions)
        )...
    )
    x = a.ctx
    ctx = LapContext(size(x.tbin, 1) == n ? x.tbin[k, :] : x.tbin, x.tnames, laps(x.fp), x.traffic, x.fpace, x.short, x.tcirc)
    rw = a.rw
    if rw !== nothing
        q = rw.rwk
        rwk = RaceWalk(q.prev, q.first, q.boundary, q.own, q.reg, q.race, q.counts, q.names, q.lap[k], q.start[ks])
        rw = merge(
            rw, (;
                rwk, W = rw.W === nothing ? nothing : walk_driver_shares(d2, rwk),
                Ws = rw.Ws === nothing ? nothing : walk_driver_shares(d2, rwk; age = true),
            )
        )
    end
    dr = a.dr
    if dr !== nothing       # every driver-race stays, a hidden race's without laps
        q = dr.cells
        cells = RaceWalk(q.prev, q.first, q.boundary, q.own, q.reg, q.race, q.counts, q.names, q.lap[k], q.start[ks])
        dr = DriverRaces(dr.comp, dr.mach, dr.race, dr.state, dr.agec, dr.abin, dr.group, dr.sizes, cells)
    end
    xl = a.xl === nothing ? nothing :
        OtherLaps(
            d2, dr !== nothing ? dr.cells : rw === nothing ? nothing : rw.rwk; centred = a.xl.centred, τ_sd = a.xl.τ_sd,
            bydriver = dr !== nothing
        )
    inc = a.inc
    if inc !== nothing      # the driver-races left; each race's length as in the full data
        i2 = IncidentRows(d2; starts = !isempty(inc.gs), other = !isempty(inc.go))
        inc = IncidentRows(i2.gc, i2.go, i2.gs, i2.comp, i2.race, i2.n, inc.laps)
    end
    return lap_effects(values(merge(a, (; d = d2, cond, ctx, rw, xl, inc, dr)))...)
end

"""
    hide_results(rm, races) -> model

The race model `rm` (`paceloss_effects(g; …)`, or the joint model's race part) without the results of `races` (event
ids), as `hide_races` for the lap model: every level and covariate stays, the rows leave the likelihood.
"""
hide_results(rm, races) = hide_rows(rm, results_seen(rm.args.g, races))
# the race model with only the rows `seen` (timed, then lapped)
function hide_rows(rm, seen)
    a = rm.args
    n = length(seen)
    # per-row fields of the row tables, timed rows first as in GapData
    cut(v) = v isa AbstractVector && length(v) == n ? v[seen] : v isa AbstractMatrix && size(v, 1) == n ? v[seen, :] : v
    cut(x::Union{CareerRows, DevRows, CircuitRows, CarWalks, SharedCars}) =
        typeof(x)((cut(getfield(x, f)) for f in fieldnames(typeof(x)))...)
    career = a.career_rows === nothing ? nothing : merge(a.career_rows, (; rows = cut(a.career_rows.rows)))
    c = a.cov
    cov = c.cars === nothing ? c : @set(c.cars = cut(c.cars))
    other = NamedTuple(k => cut(v) for (k, v) in pairs(a) if v isa Union{DevRows, CircuitRows})
    sh = get(a.ext, :shared, nothing)
    sh === nothing || (other = (; other..., ext = merge(a.ext, (; shared = cut(sh)))))
    return paceloss_effects(values(merge(a, (; g = subset_gaps(a.g, seen), cov, career_rows = career), other))...)
end

"Whether each row of `g` (timed, then lapped) is from a race not in `races` (event ids)."
function results_seen(g::GapData, races)
    out = Set(races)
    return [e ∉ out for e in _row_events(g)]
end
_row_events(g::GapData) = vcat(g.rows.event_id[g.rows.kind .== :timed], g.rows.event_id[g.rows.kind .== :lapped])

"""
    pair_folds(pairs, K; min_races, rng) -> Dict{Tuple{String, String}, Int}

Folds of driver–team pairs for the new-pair test (#120): `pairs` has a (driver, team) per driver-race. Every team of a
driver who raced for two or more (each `min_races` or more times) gets a fold, a driver's teams in different folds as far
as there are folds, so a driver hidden with one team is seen with another. The others have no fold: never hidden.
"""
function pair_folds(pairs::AbstractVector{<:Tuple}, K::Int; min_races::Int = 5, rng = Xoshiro(121))
    n = Dict{Tuple{String, String}, Int}()
    foreach(p -> n[p] = get(n, p, 0) + 1, pairs)
    teams = Dict{String, Vector{String}}()
    for ((d, t), c) in n
        c >= min_races && push!(get!(teams, d, String[]), t)
    end
    fold, load = Dict{Tuple{String, String}, Int}(), zeros(Int, K)
    for d in shuffle(rng, sort!(collect(keys(teams))))
        ts = shuffle(rng, sort(teams[d]))
        length(ts) > 1 || continue
        # the driver's teams to the folds with the fewest races so far, each fold once before any twice
        free = Int[]
        for t in sort(ts; by = t -> -n[(d, t)])
            isempty(free) && (free = collect(1:K))
            k = free[argmin(load[free])]
            deleteat!(free, findfirst(==(k), free))
            fold[(d, t)] = k
            load[k] += n[(d, t)]
        end
    end
    return fold
end

"""
    race_folds(events, K; rng) -> Vector{Int}

A fold (1 to `K`) for each race, balanced within every season: `events` are ids "season-round".
"""
function race_folds(events::AbstractVector{<:AbstractString}, K::Int; rng = Xoshiro(120))
    fold = zeros(Int, length(events))
    seasons = first.(split.(events, "-"))
    next = 0
    for s in sort(unique(seasons))
        i = shuffle(rng, findall(==(s), seasons))
        for (j, r) in enumerate(i)
            fold[r] = mod1(next + j, K)
        end
        next += length(i)       # seasons whose races don't divide by K don't all favour the same folds
    end
    return fold
end
