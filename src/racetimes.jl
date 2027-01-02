# Race times from laps, and corrected official times (#210).
#
# Jolpica's official times are wrong in places: Malaysia 2009's winner has 1:10:52 for a 55:31 race, and Ocon and
# Stroll at Abu Dhabi 2020 have their gaps to the car ahead. They also include time penalties added after the race,
# which aren't pace. From 1996 every car's laps are known, so its time over the distance is their sum. Before 1996 a
# few times are corrected from a table (reference/f1/).
#
# Red flags. Since 2005 a race's lap times include the stoppage, in one lap of each car, and that lap's number differs
# between cars. A cumulative time at lap n then holds the stoppage for some cars and not for others: Räikkönen's gap at
# Australia 2016 came out 45.7 % ahead of the winner. The racing clock below takes each stoppage's length (the same for
# every car) off a car's cumulative time once the car has been through it.

const RACE_TIME_CORRECTIONS = joinpath(dirname(@__DIR__), "reference", "f1", "race_time_corrections.csv")

"""
    correct_official_times(results; path = reference/f1/race_time_corrections.csv) -> DataFrame

`results` with the official times in the table corrected (races before 1996; see reference/f1/README.md): a corrected
winner's time moves every finisher's by the same amount, a corrected gap changes that finisher's.
"""
function correct_official_times(results::AbstractDataFrame; path::AbstractString = RACE_TIME_CORRECTIONS)
    df = copy(results)
    tab = CSV.read(path, DataFrame; stringtype = String, types = Dict(:event_id => String))
    byevent = groupby(df, :event_id)
    for c in eachrow(tab)
        key = (event_id = c.event_id,)
        haskey(byevent, key) || continue
        g = byevent[key]
        timed = most_laps(g, findall(!ismissing, g.time_ms))
        w = timed[argmin(g.time_ms[timed])]
        if c.field == "winner"
            shift = 1000c.seconds - g.time_ms[w]
            g.time_ms[timed] .+= shift
        elseif c.field == "gap"
            i = only(filter(j -> g.competitor_id[j] == c.competitor_id, timed))
            g.time_ms[i] = g.time_ms[w] + 1000c.seconds
        else
            throw(ArgumentError("unknown field $(c.field) in $path"))
        end
    end
    return df
end

"""
    racing_clock(results, laps) -> Dict{Tuple{String,String},Vector{Float64}}

Cumulative lap times (ms) per (event_id, competitor_id) on the race's racing clock: as `cumulative_laps`, less each
red-flag stoppage from the lap in which the car went through it. Stoppages are looked for only in races whose results
have a suspension (`suspended_ms > 0`): a lap over `SUSPENSION_FACTOR` × the car's median lap. Their lengths are the
medians, over the cars that ran at least 90 % of the race, of the first, second, … such lap's excess. A lap too far
from them (a garage repair; more than half a stoppage off) stays in the car's time.
"""
function racing_clock(results::AbstractDataFrame, laps::AbstractDataFrame)
    out = cumulative_laps(laps)
    susp = Set(
        r.event_id for r in eachrow(results) if hasproperty(r, :suspended_ms) && coalesce(r.suspended_ms, 0.0) > 0
    )
    cars = Dict{String, Vector{String}}()
    for (e, c) in keys(out)
        e in susp && push!(get!(cars, e, String[]), c)
    end
    for (e, cs) in cars
        T = Dict(c => diff(vcat(0.0, out[(e, c)])) for c in cs)
        long = Dict(c => (m = median(v); [(l, t - m) for (l, t) in enumerate(v) if t > SUSPENSION_FACTOR * m]) for (c, v) in T)
        L = maximum(length, values(T))
        full = [long[c] for c in cs if length(T[c]) >= 0.9L]
        K = round(Int, median(length.(full)))
        S = [median(x[k][2] for x in full if length(x) >= k) for k in 1:K]
        for c in cs
            k = 1                                # the stoppage the car's next long lap can be
            C = out[(e, c)]
            for (l, x) in long[c]
                j = findfirst(q -> abs(x - S[q]) <= S[q] / 2, k:K)
                j === nothing && continue
                s = S[k + j - 1]
                C[l:end] .-= s
                k += j
            end
        end
    end
    return out
end

"""
    lap_race_times(results, clock) -> DataFrame

`results` with race times from the cars' laps where they are complete (`clock`, see `racing_clock`):
- **Lead-lap finishers** (also those marked "+1 Lap" with the winner's lap count, Malaysia 2009): the sum of their
  laps, so a wrong official time or a penalty added afterwards doesn't count as pace.
- **Lapped cars**: their own time over the laps they completed (`own_time_ms`), as Jolpica gives from 2023. One less
  than the winner's means the car stopped before the flag: it is a retirement ("Retired"), not a slow finisher.
- Lapped cars that weren't classified and have no laps to check are retirements too; a "+N Laps" status then says
  how far behind the car was when it stopped.
Races whose winner's laps are incomplete keep their official times.
"""
function lap_race_times(results::AbstractDataFrame, clock)
    df = copy(results)
    hasproperty(df, :own_time_ms) || (df.own_time_ms = Vector{Union{Missing, Float64}}(missing, nrow(df)))
    for g in groupby(df, :event_id)
        for i in eachindex(g.status)
            if is_lapped_status(g.status[i]) && !g.classified[i] && !haskey(clock, (g.event_id[i], g.competitor_id[i]))
                g.status[i] = "Retired"
            end
        end
        timed = most_laps(g, findall(!ismissing, g.time_ms))
        isempty(timed) && continue
        L = g.laps[timed[1]]
        ismissing(L) && continue
        susp = coalesce(first(g.suspended_ms), 0.0)
        own(i) = (
            C = get(clock, (g.event_id[i], g.competitor_id[i]), nothing); l = g.laps[i];
            C === nothing || ismissing(l) || length(C) != l ? nothing : C[end] + susp
        )
        w = timed[argmin(g.time_ms[timed])]
        own(w) === nothing && continue
        for i in eachindex(g.status)
            t, l = own(i), g.laps[i]
            t === nothing && continue
            if l == L && (g.status[i] == "Finished" || is_lapped_status(g.status[i]))
                g.time_ms[i] = t
                g.status[i] = "Finished"
            end
        end
        Tw = minimum(g.time_ms[timed])
        for i in eachindex(g.status)
            (is_lapped_status(g.status[i]) || g.status[i] == "Not classified") || continue
            t, l = own(i), g.laps[i]
            (t === nothing || l >= L) && continue
            if t < Tw
                g.status[i] = "Retired"
                g.own_time_ms[i] = missing
            else
                g.own_time_ms[i] = t
            end
        end
    end
    return df
end

"""
    merge_shared_cars(results) -> DataFrame

One row per car where drivers shared it (50 cars, 1950–1964): the results list each of its drivers at the car's
position, so its gap would count once per driver. The first listed driver keeps the row, and `shared_with` names the
others (`;` between them; `missing` elsewhere). The race model gives the car the mean of its drivers' abilities
(`SharedCars`): how the laps were split isn't in the data.
"""
function merge_shared_cars(results::AbstractDataFrame)
    df = copy(results)
    df.shared_with = Vector{Union{Missing, String}}(missing, nrow(df))
    keep = trues(nrow(df))
    first_of = Dict{Tuple{String, String, Int}, Int}()
    for (i, r) in enumerate(eachrow(df))
        (r.classified && !ismissing(r.position)) || continue
        k = get!(first_of, (r.event_id, r.machine_id, r.position), i)
        k == i && continue
        keep[i] = false
        df.shared_with[k] = ismissing(df.shared_with[k]) ? r.competitor_id : df.shared_with[k] * ";" * r.competitor_id
    end
    return df[keep, :]
end

"""
    SharedCars(g::GapData)

The other drivers of each row's car (`merge_shared_cars`), rows in GapData order (timed, then lapped): `idx[i, k]`
and `w[i, k]` so that Σ_k w[i, k]·a[idx[i, k]] turns the row's driver effect `a[driver]` into the mean over the car's
drivers. Column 1 is the row's own driver; w is 0 in rows of one driver. A co-driver with no results of their own
isn't in the data, and is left out of the mean.
"""
struct SharedCars
    idx::Matrix{Int}
    w::Matrix{Float64}
end
function SharedCars(g::GapData)
    comp = vcat(g.t_comp, g.c_comp)
    sh = vcat(g.rows.shared_with[g.rows.kind .== :timed], g.rows.shared_with[g.rows.kind .== :lapped])
    pos = Dict(c => i for (i, c) in enumerate(g.competitors))
    others = [ismissing(s) ? Int[] : [pos[c] for c in split(s, ";") if haskey(pos, c)] for s in sh]
    K = 1 + maximum(length, others; init = 0)
    idx, w = ones(Int, length(comp), K), zeros(length(comp), K)
    for (i, o) in enumerate(others)
        idx[i, 1] = comp[i]
        isempty(o) && continue
        n = length(o) + 1
        w[i, 1] = 1 / n - 1
        for (k, c) in enumerate(o)
            idx[i, k + 1] = c; w[i, k + 1] = 1 / n
        end
    end
    return SharedCars(idx, w)
end

"Whether the results of `g` mark shared cars (`merge_shared_cars`), with at least one."
has_shared(g::GapData) = hasproperty(g.rows, :shared_with) && any(!ismissing, g.rows.shared_with)

"What sharing the car adds to each row's driver effect (0 for a car with one driver); see `SharedCars`."
shared_offsets(a, sc::SharedCars) = _shared_offsets(a, (; sc.idx, sc.w))
function _shared_offsets(a, rows::NamedTuple)
    (; idx, w) = rows
    out = zeros(eltype(a), size(idx, 1))
    for i in axes(idx, 1)
        iszero(w[i, 1]) && continue
        for k in axes(idx, 2)
            out[i] += w[i, k] * a[idx[i, k]]
        end
    end
    return out
end
function ChainRulesCore.rrule(::typeof(_shared_offsets), a, rows::NamedTuple)
    (; idx, w) = rows
    function pullback(ȳ)
        ȳ = ChainRulesCore.unthunk(ȳ)
        ∂a = zeros(length(a))
        for i in axes(idx, 1)
            iszero(w[i, 1]) && continue
            for k in axes(idx, 2)
                ∂a[idx[i, k]] += ȳ[i] * w[i, k]
            end
        end
        return NoTangent(), ∂a, NoTangent()
    end
    return _shared_offsets(a, rows), pullback
end
ReverseDiff.@grad_from_chainrules _shared_offsets(a::ReverseDiff.TrackedArray, rows::NamedTuple)
