# Lap-time model (#12): per-lap pace instead of whole-race times.
#
# Outcome: y = 100·log(t / m_race), a lap time in % of the race's median clean
# lap, on the same % scale as the race-time models. Laps kept are "clean" green-
# flag racing laps. Excluded:
#   - lap 1 (standing start),
#   - race-wide slow laps (the field's median lap > SLOW_RACE × the race median:
#     safety car, VSC, red flag) and the lap after each (the restart); with `neutral`,
#     also every lap a car ran partly under one, by the clock (#210): the median misses
#     laps neutralised for part of their length, and a lapped car meets the safety car
#     on another lap number than the leader,
#   - a car's laps over STOPPAGE × its own median lap (a red-flag stoppage is in
#     one lap per car, at different lap numbers; also very long stops), unless
#     `stoppage = false`,
#   - in- and out-laps of pit stops, recorded (Ergast pit stops, 2011 on) or
#     inferred from lap times (see `infer_pit_stops`).
# Other slow laps (traffic, mistakes, damage) stay in: the pace + loss noise
# treats them as incident losses, as in the race-time model. Inferred stops and
# the per-car STOPPAGE cut drop a car's laps by their size, so they also drop its
# largest incidents (#108: about 5 per 1,000 laps in 2011–2026, more for
# incident-prone drivers). With recorded stops and `stoppage = false`, no lap is
# dropped for its own size: only stops, race-wide neutralisations and lap 1 (its
# own model) are left out, and the big-loss component (`big`) takes the largest
# losses.
#
# Covariates: the lap's fraction of the race distance (fuel burn, track
# evolution; a slope per race), the tyres' stint age in laps since the last
# stop (`stint`, 1 on the first lap after the out-lap), the driver's age in the
# season minus their mean age over their laps (`agec`, decades; for career
# slopes, as in the race-time model), and the race's position in its season
# minus its car's mean position (`posc`; for in-season car development, #14),
# and whether the car led the race on that lap (`lead`, from its position at the
# end of the lap; #66).

# Seasons with in-race refuelling (1994–2009): the fuel load jumps back up at each
# stop, so within a stint fuel burn follows stint age as tyre wear does. The shared
# stint-age curve is separate for these seasons and the rest (#66).
const REFUEL_SEASONS = 1994:2009

const SLOW_RACE = 1.25      # race-wide slow lap: field median over this × race median lap
const STOPPAGE = 2.0        # a car's lap over this × its median lap is excluded
# `alllaps` (#170): an other lap over this × the race's median clean lap holds a red-flag suspension (or a garage
# repair). On 2021–2026 the other laps have none between ×2.8 and ×4.7 (+104% and +156% on the log scale), and
# those above are in red-flagged races or long stops; the safety-car and VSC laps reach about ×2.6 (+94%).
const SUSPENSION = 3.0
const PIT_EXCESS_MS = 12_000.0   # inferred stop: in-lap + out-lap this much slower than neighbouring laps

"""
    infer_pit_stops(times::Vector{Float64}, skip::AbstractSet{Int}) -> Vector{Int}

In-laps of a car's pit stops inferred from its lap times (`times[l]` = lap l):
lap l is a stop if its excess and the next lap's, over the median of the car's
laps within ±5 (leaving out lap 1 and `skip`, the race-wide slow laps), sum to
more than `PIT_EXCESS_MS`, the pit-lane loss. Overlapping candidates keep the
largest. Against Ergast's recorded stops 2011–2019 (within ±1 lap): recall
0.986, precision 0.85; most "false" stops have a stop-sized excess (median
23 s), e.g. drive-through penalties, which Ergast does not list as stops.
"""
function infer_pit_stops(times::AbstractVector{<:Real}, skip::AbstractSet{Int})
    n = length(times)
    ex = fill(NaN, n)
    for l in 2:n
        l in skip && continue
        nb = [times[k] for k in max(1, l - 5):min(n, l + 5) if k != l && k != 1 && !(k in skip)]
        length(nb) >= 3 && (ex[l] = times[l] - median(nb))
    end
    cand = [
        (ex[l] + (l < n && !isnan(ex[l + 1]) ? ex[l + 1] : 0.0), l) for l in 2:n
            if !isnan(ex[l]) && !((l + 1) in skip) && !((l - 1) in skip)
    ]
    stops = Int[]
    for (s, l) in sort(filter(c -> c[1] > PIT_EXCESS_MS, cand); rev = true)
        any(abs(l - c) <= 1 for c in stops) || push!(stops, l)
    end
    return sort(stops)
end

"""
    LapData

Clean laps for `lap_effects`: per lap the outcome `y` (% of the race's median
clean lap), driver, machine-season and race indices, race-distance fraction
`frac`, stint age `stint`, the driver's centred season age `agec` (decades; 0
when the age is unknown), the race's centred season position `posc` and `lead`
(1 if the car was leading at the end of the lap). With ages, `abin` is the lap's
age bin (the driver's season age in whole years, an index into `age_years`; 0
when unknown) for the population age curve; with circuits, `race_x` holds each
race's standardised circuit covariates (see `prepare_laps`).
"""
struct LapData
    y::Vector{Float64}
    comp::Vector{Int}
    mach::Vector{Int}
    race::Vector{Int}
    frac::Vector{Float64}
    fracc::Vector{Float64}        # frac minus its mean over the race's laps
    stint::Vector{Float64}
    agec::Vector{Float64}         # season age minus the driver's mean age over their laps, decades
    posc::Vector{Float64}         # race's season position (0 first round … 1 last) minus its car's mean
    lead::Vector{Float64}         # 1 if the car led the race at the end of the lap, else 0 (#66)
    stint_cd::Vector{Float64}     # stint/10 minus its mean over the driver's laps (tyre management, #66)
    stint_cm::Vector{Float64}     # stint/10 minus its mean over the car-season's laps
    era::Vector{Int}              # index into `eras` of the lap's season: refuelling or not (#66)
    eras::Vector{Symbol}          # eras present, in order: :refuel (1994–2009), :norefuel
    # lap 1 (starts, #66), one row per car that started from the grid:
    s_y::Vector{Float64}          # lap-1 time in % of the race's median lap-1 time
    s_comp::Vector{Int}
    s_mach::Vector{Int}
    s_race::Vector{Int}
    s_grid::Vector{Float64}       # (grid slot - 1) / 10
    s_race_n::Vector{Int}         # starts per race
    mach_season::Vector{Int}      # season index of each machine level
    race_season::Vector{Int}      # season index of each race
    seasons::Vector{Int}
    competitors::Vector{String}
    machines::Vector{String}
    races::Vector{String}
    race_n::Vector{Int}           # laps per race
    rows::DataFrame               # laps used
    excluded::Dict{Symbol, Int}    # laps dropped, by reason
    # population age curve (#12): one-year bins of the drivers' season ages
    abin::Vector{Int}             # per lap: index into age_years, 0 if the age is unknown
    s_abin::Vector{Int}           # per start
    age_years::Vector{Int}        # the bins (whole years of age)
    age_rows::Vector{Float64}     # laps per bin
    # circuit covariates (#14): per race, standardised across the races
    race_x::Matrix{Float64}       # races × covariates (0 columns without circuits)
    race_x_raw::Matrix{Float64}   # the same, unstandardised
    race_x_names::Vector{Symbol}  # :speed (km/h), :street (score 0–1), :temp (°C)
    # incident covariates (#108, as the race model's track terms, #81): per race
    race_track::Matrix{Float64}   # races × covariates (0 columns without circuits)
    race_track_names::Vector{Symbol}  # :tight (walls score / 2), :mixed, :wet
    # the other laps (`alllaps`, the joint model's lap part, #128): every lap the clean-lap model
    # leaves out but lap 1 (the start model's), each with its type (`LAP_TYPES`) and the
    # field-level group whose shift it shares; empty without `alllaps`
    x_y::Vector{Float64}          # % of the race's median clean lap, as y
    x_comp::Vector{Int}
    x_mach::Vector{Int}
    x_race::Vector{Int}
    x_type::Vector{Int}           # index into LAP_TYPES
    x_group::Vector{Int}          # index into the groups below
    group_type::Vector{Int}       # each group's type
    group_label::Vector{String}   # "<race>/<type>[/lap <l>]"
    comp_age::Vector{Float64}     # each driver's mean season age over their laps (years, NaN if unknown): agec's centre
end

"""
The lap types the clean-lap model leaves out (`prepare_laps(…; alllaps = true)`, #128):
neutralised (the field's median over SLOW_RACE × the race's: safety car, VSC, red flag) and
restart laps share a shift per race-lap; the others a shift per race.
"""
const LAP_TYPES = (:neutral, :restart, :inlap, :outlap, :inlap_neutral, :outlap_neutral, :stoppage)

"""
    RaceWalk(d::LapData, cars = car_table())

Race-level chassis walk states for the lap model (#108): one state per works per
race it ran, in race order, so a car's form can move from race to race (upgrades,
B-specs, fades) as well as across seasons. `prev` is the works' previous state (0
for its first); `boundary` marks a step across an off-season, with `own` and `reg`
for a change of ownership and a major chassis rule change in between; `race` and
`counts` give each state's race and the states per race (the states are centred
within race); `lap` and `start` index each lap's and each start's state. A car's
works is its car-season's F1DB constructor's works (see `CarWalks`). `RaceWalk()`
is the empty walk (no states), for a model without it.
"""
struct RaceWalk
    prev::Vector{Int}
    first::Vector{Bool}
    boundary::Vector{Float64}
    own::Vector{Float64}
    reg::Vector{Float64}
    race::Vector{Int}
    counts::Vector{Int}
    names::Vector{String}
    lap::Vector{Int}
    start::Vector{Int}
end
RaceWalk() = RaceWalk(Int[], Bool[], Float64[], Float64[], Float64[], Int[], Int[], String[], Int[], Int[])

"""
    walk_driver_shares(d::LapData, rwk::RaceWalk) -> Matrix{Float64}

States × drivers: each driver's share of the laps of each race-walk state (a works at a race),
so `W * a` is that car's lap-weighted mean driver effect there (rows of states without laps
are 0). With `rwrel` the sampler draws x̃ = x + W·a in place of the states x (#116, the
driver/car ridge): a shear, so the model is unchanged and its Jacobian is 1.
"""
function walk_driver_shares(d::LapData, rwk::RaceWalk; age::Bool = false)
    W = zeros(length(rwk.prev), length(d.competitors))
    n = zeros(length(rwk.prev))
    for j in eachindex(d.y)
        W[rwk.lap[j], d.comp[j]] += age ? d.agec[j] : 1.0
        n[rwk.lap[j]] += 1
    end
    for s in axes(W, 1)
        n[s] > 0 && (W[s, :] ./= n[s])
    end
    return W
end
# With `age = true`, W_s: each driver's summed centred age (`agec`) over a state's laps, over its laps, so
# W_s·sl is the car's lap-weighted mean career-slope term there (`rwrels`: x̃ = x + W·a + W_s·sl).
# Kept for reference: in probe 116e it helped the walk and slopes but moved the slow direction onto the
# drivers' levels against the age curve (age curve R-hat 1.184, ESS 17 over 4 × 200), so `rwrel` is the one to use.

function Base.show(io::IO, d::LapData)
    return print(
        io, "LapData($(length(d.y)) laps, $(length(d.competitors)) drivers, $(length(d.machines)) ",
        "machine-seasons, $(length(d.races)) races; excluded ",
        join(("$k $v" for (k, v) in sort(collect(d.excluded))), ", "), ")"
    )
end

"""
    age_groups(lapbin, comp, rows, k) -> Dict{Int,Int}

The age bins pooled so that each has at least `k` distinct drivers (#124): the laps' whole-year ages
(`lapbin`, negative: unknown) are merged into groups of neighbouring ages, from the oldest down, each
closed once its drivers (`comp`) number `k`; a youngest group with fewer joins the next older one. Each
age maps to its group's lap-weighted mean age, rounded (the youngest age in the group if that would
not keep the groups in order). With `k = 0` every age is its own group. On 2021–2026 with `k = 3`:
41–45 (Alonso, Hamilton, Räikkönen), 38–40, 36–37, 34–35 and 18–19 are pooled, the other ages kept.
"""
function age_groups(lapbin::AbstractVector{<:Integer}, comp::AbstractVector{<:Integer}, k::Int)
    ages = sort(unique(filter(>=(0), lapbin)))
    k <= 0 && return Dict(a => a for a in ages)
    drv = Dict(a => Set(comp[[j for j in eachindex(lapbin) if lapbin[j] == a]]) for a in ages)
    nl = Dict(a => count(==(a), lapbin) for a in ages)
    groups = Vector{Vector{Int}}()
    cur, seen = Int[], Set{Int}()
    for a in reverse(ages)
        push!(cur, a); union!(seen, drv[a])
        if length(seen) >= k
            push!(groups, cur); cur, seen = Int[], Set{Int}()
        end
    end
    if !isempty(cur)                            # the youngest ages lack k drivers: into the next older group
        isempty(groups) ? push!(groups, cur) : append!(groups[end], cur)
    end
    reverse!(groups)                            # youngest first
    labels = [round(Int, sum(a * nl[a] for a in g) / sum(nl[a] for a in g)) for g in groups]
    issorted(labels; lt = <=) || (labels = [minimum(g) for g in groups])
    return Dict(a => labels[i] for (i, g) in enumerate(groups) for a in g)
end

"""
    prepare_laps(laps, results; pits = :recorded, pit_stops = nothing, machine_key, circuits = nothing) -> LapData

Clean laps (see the file header) from `laps` (`LAP_SCHEMA`) with each car's
machine from `results` (`RESULT_SCHEMA`). `pits = :recorded` takes in-laps from
`pit_stops` (`PIT_SCHEMA`); `pits = :inferred` infers them from the lap times
(`infer_pit_stops`). Races without lap data for their winner are skipped.

`circuits` (e.g. `circuit_table()`): one row per race with `event_id`,
`length_km`, `street` and `temp_c` (and optionally `circuit_id`). Each race then
gets three covariates (#14): average lap speed (layout length ÷ the median clean
lap, km/h), the street score and the race-window air temperature, standardised
across the races (`race_x`; raw values in `race_x_raw`). With `circuit_id`, the
speed is averaged over the races on the same layout (circuit and length), so it
describes the circuit rather than the day: a wet race isn't a slow circuit.
Every race must be in the table.

`alllaps = true` (#128) also keeps the laps left out above but lap 1, typed and grouped (`LAP_TYPES`). With
`suspension` (e.g. `SUSPENSION`, #170), the other laps slower than that multiple of the race's median clean lap
are left out (`excluded[:suspension]`): red-flag suspensions and garage repairs. With `pit_switch`
(`pit_tyre_switches`, #170), the in- and out-laps of stops between slicks and wet tyres form their own groups
per race and switch (`<race>/inlap/to wet`).

`neutral` (`neutral_laps`, #210): the `(event_id, competitor_id, lap)` run partly under a safety car, VSC or red flag,
left out with the car's next lap as the race-wide slow laps are. `pitlane` (`pit_lane_starts()`): the
`(event_id, competitor_id)` that started from the pit lane, whatever grid slot the results give; no start row.
"""
function prepare_laps(
        laps::AbstractDataFrame, results::AbstractDataFrame; pits::Symbol = :recorded,
        pit_stops = nothing, machine_key = r -> string(r.machine_id, "_", r.season),
        circuits = nothing, stoppage::Bool = true, keep_laps = nothing, age_min_drivers::Int = 0,
        alllaps::Bool = false, suspension::Real = Inf, pit_switch = nothing, neutral = nothing, pitlane = nothing
    )
    pits in (:recorded, :inferred) || throw(ArgumentError("pits must be :recorded or :inferred"))
    pits === :recorded && pit_stops === nothing && throw(ArgumentError("pits = :recorded needs pit_stops"))
    mkey = Dict((r.event_id, r.competitor_id) => machine_key(r) for r in eachrow(results))
    gridof = Dict((r.event_id, r.competitor_id) => (hasproperty(results, :grid) ? r.grid : missing) for r in eachrow(results))
    hasage = hasproperty(results, :competitor_birth) && hasproperty(results, :event_date)
    age = Dict(
        (r.event_id, r.competitor_id) =>
            hasage && !ismissing(r.competitor_birth) && !ismissing(r.event_date) ?
            Dates.value(r.event_date - r.competitor_birth) / 365.2425 : NaN for r in eachrow(results)
    )
    recorded = Dict{Tuple{String, String}, Set{Int}}()
    if pits === :recorded
        for r in eachrow(pit_stops)
            push!(get!(recorded, (r.event_id, r.competitor_id), Set{Int}()), r.lap)
        end
    end
    excl = Dict(:lap1 => 0, :slow_race => 0, :stoppage => 0, :pit => 0, :no_machine => 0)
    # lap 1 (starts, #66): kept apart, with the car's grid slot; pit-lane starts and
    # unknown grid slots are left out
    start = DataFrame(
        event_id = String[], competitor_id = String[], machine_key = String[], time_ms = Float64[],
        grid = Int[]
    )
    keep = DataFrame(
        season = Int[], event_id = String[], competitor_id = String[], machine_key = String[],
        lap = Int[], time_ms = Float64[], frac = Float64[], stint = Int[], lead = Float64[]
    )
    # the other laps, with `alllaps` (#128): type and field-level group key
    other = DataFrame(
        event_id = String[], competitor_id = String[], machine_key = String[], lap = Int[],
        time_ms = Float64[], type = Int[], group = String[]
    )
    for ev in groupby(laps, :event_id)
        L = maximum(ev.lap)
        base = median(ev.time_ms)
        bylap = Dict{Int, Vector{Float64}}()
        for r in eachrow(ev)
            push!(get!(bylap, r.lap, Float64[]), r.time_ms)
        end
        slow = Set(l for (l, v) in bylap if median(v) > SLOW_RACE * base)
        # race laps exempt from the slow-lap cut (`keep_laps`, e.g. green-flag wet laps, #116)
        keep_laps === nothing || filter!(l -> (first(ev.event_id), l) ∉ keep_laps, slow)
        for car in groupby(ev, :competitor_id)
            k = (first(car.event_id), first(car.competitor_id))
            if !haskey(mkey, k)
                excl[:no_machine] += nrow(car); continue
            end
            car = sort(car, :lap)
            car.lap == 1:nrow(car) || continue                  # gaps in a car's laps: unusable
            times = car.time_ms
            # the car's neutralised laps: the race-wide slow ones and, by the clock, its own; restart laps too
            nlaps = neutral === nothing ? slow : union(slow, Set(l for l in car.lap if (k..., l) in neutral))
            skip = union(nlaps, Set(l + 1 for l in nlaps))
            pos = hasproperty(car, :position) ? car.position : fill(missing, nrow(car))
            stops = pits === :recorded ? sort(collect(get(recorded, k, Set{Int}()))) : infer_pit_stops(times, skip)
            pitlaps = Set(vcat(stops, stops .+ 1))
            med = median(times)
            g0 = gridof[k]
            if !ismissing(g0) && g0 >= 1 && !isempty(times) && (pitlane === nothing || k ∉ pitlane)
                push!(start, (k[1], k[2], mkey[k], times[1], g0))
            end
            for l in eachindex(times)
                reason = l == 1 ? :lap1 : l in skip ? :slow_race : stoppage && times[l] > STOPPAGE * med ? :stoppage :
                    l in pitlaps ? :pit : nothing
                if reason !== nothing
                    excl[reason] += 1
                    if alllaps && reason !== :lap1          # lap 1 stays the start model's
                        ip, op, neu = l in stops, l - 1 in stops, l in skip
                        t = ip ? (neu ? :inlap_neutral : :inlap) : op ? (neu ? :outlap_neutral : :outlap) :
                            l in nlaps ? :neutral : l in skip ? :restart : :stoppage
                        ti = findfirst(==(t), LAP_TYPES)
                        grp = t in (:neutral, :restart) ? "$(k[1])/$(t)/lap $(l)" : "$(k[1])/$(t)"
                        # a stop switching slicks and wet tyres: its in- and out-laps grouped apart (#170)
                        if pit_switch !== nothing && t in (:inlap, :outlap, :inlap_neutral, :outlap_neutral)
                            sw = get(pit_switch, (k[1], k[2], ip ? l : l - 1), nothing)
                            sw === nothing || (grp *= "/to $(sw)")
                        end
                        push!(other, (k[1], k[2], mkey[k], l, times[l], ti, grp))
                    end
                    continue
                end
                last = findlast(<(l), stops)
                stint = last === nothing ? l - 1 : l - stops[last] - 1     # laps since the out-lap, from 1
                push!(
                    keep, (
                        first(car.season), k[1], k[2], mkey[k], l, times[l], l / L, stint,
                        coalesce(pos[l], 0) == 1 ? 1.0 : 0.0,
                    )
                )
            end
        end
    end
    # outcome relative to each race's median clean lap
    keep.y = zeros(nrow(keep))
    medclean = Dict{String, Float64}()
    for g in groupby(keep, :event_id)
        medclean[first(g.event_id)] = median(g.time_ms)
        g.y .= 100 .* log.(g.time_ms ./ median(g.time_ms))
    end
    seasons = sort(unique(keep.season))
    si = Dict(s => i for (i, s) in enumerate(seasons))
    comps, machs, races = sort(unique(keep.competitor_id)), sort(unique(keep.machine_key)), sort(unique(keep.event_id))
    ci = Dict(l => i for (i, l) in enumerate(comps))
    mi = Dict(l => i for (i, l) in enumerate(machs))
    ri = Dict(l => i for (i, l) in enumerate(races))
    mach_season, race_season = zeros(Int, length(machs)), zeros(Int, length(races))
    for r in eachrow(keep)
        mach_season[mi[r.machine_key]] = si[r.season]
        race_season[ri[r.event_id]] = si[r.season]
    end
    race = [ri[e] for e in keep.event_id]
    race_n = [count(==(r), race) for r in eachindex(races)]
    # centred age (career slopes): the driver's age in the season (mean over their
    # laps that season) minus their mean age over all their laps. Ages to the day
    # vary by only ~0.05 decades within a season, so within-season pace changes
    # (learning, car development, mid-season moves) became huge per-decade slopes
    # for short careers (#12); season ages leave the slopes only between-season
    # change, and a one-season driver none.
    comp = [ci[c] for c in keep.competitor_id]
    ages = [age[(e, c)] for (e, c) in zip(keep.event_id, keep.competitor_id)]
    ssum, sn = Dict{Tuple{Int, Int}, Float64}(), Dict{Tuple{Int, Int}, Int}()
    for (k, s, a) in zip(comp, keep.season, ages)
        isnan(a) && continue
        ssum[(k, s)] = get(ssum, (k, s), 0.0) + a; sn[(k, s)] = get(sn, (k, s), 0) + 1
    end
    sage = [isnan(a) ? NaN : ssum[(k, s)] / sn[(k, s)] for (k, s, a) in zip(comp, keep.season, ages)]
    asum, an = zeros(length(comps)), zeros(length(comps))
    for (k, a) in zip(comp, sage)
        isnan(a) || (asum[k] += a; an[k] += 1)
    end
    amean = asum ./ max.(an, 1)
    comp_age = [an[k] > 0 ? amean[k] : NaN for k in eachindex(amean)]   # each driver's mean season age over their laps
    agec = [isnan(a) ? 0.0 : (a - amean[k]) / 10 for (k, a) in zip(comp, sage)]
    # season position of each race (0 at the season's first round in the data, 1 at
    # its last), centred on each car's mean over its laps (in-season development)
    rnd = Dict(e => parse(Int, split(e, "-")[end]) for e in races)
    lo, hi = Dict{Int, Int}(), Dict{Int, Int}()
    for e in races
        s = race_season[ri[e]]
        lo[s] = min(get(lo, s, typemax(Int)), rnd[e]); hi[s] = max(get(hi, s, 0), rnd[e])
    end
    rpos = [(s = race_season[r]; hi[s] > lo[s] ? (rnd[e] - lo[s]) / (hi[s] - lo[s]) : 0.5) for (r, e) in enumerate(races)]
    mach = [mi[m] for m in keep.machine_key]
    psum, pn = zeros(length(machs)), zeros(length(machs))
    for (m, r) in zip(mach, race)
        psum[m] += rpos[r]; pn[m] += 1
    end
    posc = [rpos[r] - psum[m] / pn[m] for (m, r) in zip(mach, race)]
    fbar = zeros(length(races))
    for (r, f) in zip(race, keep.frac)
        fbar[r] += f
    end
    fbar ./= race_n
    # stint age centred per driver and per car-season (tyre-management slopes, #66):
    # uncentred, a driver's slope would also shift its level (mean stint ≈ 12 laps)
    # and trade off against its effect, as an uncentred age did for career slopes
    s10 = keep.stint ./ 10
    sd_, nd_ = zeros(length(comps)), zeros(length(comps)); sm_, nm_ = zeros(length(machs)), zeros(length(machs))
    for (k, m, s) in zip(comp, mach, s10)
        sd_[k] += s; nd_[k] += 1; sm_[m] += s; nm_[m] += 1
    end
    stint_cd = s10 .- (sd_ ./ max.(nd_, 1))[comp]
    stint_cm = s10 .- (sm_ ./ max.(nm_, 1))[mach]
    # lap-1 rows for the drivers, cars and races that have clean laps
    filter!(r -> haskey(ci, r.competitor_id) && haskey(mi, r.machine_key) && haskey(ri, r.event_id), start)
    s_y = zeros(nrow(start))
    for g in groupby(start, :event_id)
        g.time_ms .= 100 .* log.(g.time_ms ./ median(g.time_ms))      # reused as the outcome
    end
    s_y = Float64.(start.time_ms)
    s_race = [ri[e] for e in start.event_id]
    s_race_n = [count(==(r), s_race) for r in eachindex(races)]
    # age bins (population age curve, #12): the driver's season age in whole years
    sage_ks = Dict(k => ssum[k] / sn[k] for k in keys(ssum))           # (driver, season) => season age
    lapbin = [isnan(a) ? -1 : floor(Int, a) for a in sage]
    # ages pooled into groups of neighbouring ages with at least `age_min_drivers` drivers each (#124): an age only one
    # or two drivers reach is those drivers' effect, not the population's (full124e: ages 40–45, mostly Alonso alone)
    agrp = age_groups(lapbin, comp, age_min_drivers)
    agemap(y) = y < 0 ? -1 : get(agrp, y, isempty(agrp) ? y : agrp[argmin(a -> abs(a - y), collect(keys(agrp)))])
    lapbin = [agemap(y) for y in lapbin]
    age_years = sort(unique(filter(>=(0), lapbin)))
    abi = Dict(y => i for (i, y) in enumerate(age_years))
    abin = [y < 0 ? 0 : abi[y] for y in lapbin]
    age_rows = [Float64(count(==(i), abin)) for i in eachindex(age_years)]
    s_abin = [
        begin
            a = get(sage_ks, (ci[c], seasons[race_season[ri[e]]]), NaN)
            isnan(a) ? 0 : get(abi, agemap(floor(Int, a)), 0)
        end for (c, e) in zip(start.competitor_id, start.event_id)
    ]
    # circuit covariates (#14), one row per race
    if circuits === nothing
        race_x_raw, race_x_names = zeros(length(races), 0), Symbol[]
    else
        ct = Dict(r.event_id => r for r in eachrow(circuits))
        missing_races = filter(e -> !haskey(ct, e), races)
        isempty(missing_races) || throw(ArgumentError("races missing from the circuit table: $(join(missing_races, ", "))"))
        medms = zeros(length(races))
        for g in groupby(keep, :event_id)
            medms[ri[first(g.event_id)]] = median(g.time_ms)
        end
        speed = [ct[e].length_km / (medms[i] / 3.6e6) for (i, e) in enumerate(races)]
        if hasproperty(circuits, :circuit_id)               # per layout: mean over its races
            lay = [(ct[e].circuit_id, ct[e].length_km) for e in races]
            lm = Dict(l => mean(speed[lay .== Ref(l)]) for l in unique(lay))
            speed = [lm[l] for l in lay]
        end
        race_x_raw = hcat(
            speed,
            [Float64(ct[e].street) for e in races], [Float64(ct[e].temp_c) for e in races]
        )
        race_x_names = [:speed, :street, :temp]
    end
    race_track, race_track_names = circuits === nothing || !hasproperty(circuits, :condition) ? (zeros(length(races), 0), Symbol[]) :
        (
            hcat(
                [ct[e].W / 2 for e in races], [Float64(ct[e].condition == "mixed") for e in races],
                [Float64(ct[e].condition == "wet") for e in races]
            ), [:tight, :mixed, :wet],
        )
    race_x = copy(race_x_raw)
    for k in axes(race_x, 2)
        sdk = std(race_x[:, k])
        race_x[:, k] .= sdk > 0 ? (race_x[:, k] .- mean(race_x[:, k])) ./ sdk : 0.0
    end
    eralab = [s in REFUEL_SEASONS ? :refuel : :norefuel for s in keep.season]
    eras = [e for e in (:refuel, :norefuel) if e in eralab]
    era = [findfirst(==(e), eras) for e in eralab]
    # the other laps (#128): for the drivers, cars and races with clean laps, on the same scale
    filter!(r -> haskey(ci, r.competitor_id) && haskey(mi, r.machine_key) && haskey(ri, r.event_id), other)
    # red-flag suspensions (#170): a lap over `suspension` × the race's median clean lap holds the stoppage (or a
    # garage repair), whose length says nothing of the car or driver; left out per lap, as the cars carry the
    # suspension in different laps (a group can hold both), and before the groups, so an emptied group goes
    if isfinite(suspension)
        susp = [r.time_ms > suspension * medclean[r.event_id] for r in eachrow(other)]
        excl[:suspension] = count(susp)
        other = other[.!susp, :]
    end
    glabels = unique(other.group)
    gi = Dict(l => i for (i, l) in enumerate(glabels))
    gtype = zeros(Int, length(glabels))
    for r in eachrow(other)
        gtype[gi[r.group]] = r.type
    end
    return LapData(
        keep.y, comp, mach,
        race, keep.frac, keep.frac .- fbar[race], Float64.(keep.stint), agec, posc, keep.lead, stint_cd, stint_cm,
        era, eras, s_y, [ci[c] for c in start.competitor_id], [mi[m] for m in start.machine_key], s_race,
        (start.grid .- 1) ./ 10, s_race_n, mach_season, race_season, seasons, comps, machs, races, race_n, keep, excl,
        abin, s_abin, age_years, age_rows, race_x, race_x_raw, race_x_names, race_track, race_track_names,
        [100 * log(r.time_ms / medclean[r.event_id]) for r in eachrow(other)],
        [ci[c] for c in other.competitor_id], [mi[m] for m in other.machine_key], [ri[e] for e in other.event_id],
        other.type, [gi[g] for g in other.group], gtype, glabels, comp_age
    )
end

"""
    IncidentRows(d::LapData; starts = true, other = true)

The driver-races of the joint model's incident term (#128): every (driver, race) with a lap in `d`
(lap 1, clean laps or other laps), with each segment's laps as indices into them (`gc`, `go`, `gs`),
each group's driver and race (`comp`, `race`), and each race's length in laps (`laps`: its last lap
number), which converts an incident's size in % of race time into the laps' units.
"""
struct IncidentRows
    gc::Vector{Int}
    go::Vector{Int}
    gs::Vector{Int}
    comp::Vector{Int}
    race::Vector{Int}
    n::Vector{Int}          # laps per group, all segments
    laps::Vector{Float64}   # per race
end
function IncidentRows(d::LapData; starts::Bool = true, other::Bool = true)
    key = Dict{Tuple{Int, Int}, Int}()
    comp, race = Int[], Int[]
    gid(c, r) = get!(key, (c, r)) do
        push!(comp, c); push!(race, r); length(comp)
    end
    gs = starts ? [gid(d.s_comp[j], d.s_race[j]) for j in eachindex(d.s_y)] : Int[]
    gc = [gid(d.comp[j], d.race[j]) for j in eachindex(d.y)]
    go = other ? [gid(d.x_comp[k], d.x_race[k]) for k in eachindex(d.x_y)] : Int[]
    n = zeros(Int, length(comp))
    for k in Iterators.flatten((gc, go, gs))
        n[k] += 1
    end
    laps = zeros(length(d.races))
    for r in eachrow(d.rows)
        i = findfirst(==(r.event_id), d.races); laps[i] = max(laps[i], r.lap)
    end
    return IncidentRows(gc, go, gs, comp, race, n, laps)
end

"""
    lap_loglik(γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ρ, λ2, ηt, φ, sh, κ, cv, wv, rwk, ctx, cond,
               d::LapData)

Log-likelihood of the laps in `d` under pace + loss noise (`paceloss_logpdf`),
with incident probability `πr[race]` shifted on the logit scale by the driver's
offset `πd[driver]` (#108; zeros without incident proneness) and mean loss
`λr[race]` (#108: per race with the track terms, else the same for every race),
with a share `ρ` of incidents being big losses of mean `λ2` (#108, as the race
model's #16: `pacebig_logpdf`; ρ = 0 is the single-loss form), and per-lap mean

    μ = γ[race] + δ[race]·(frac - mean frac of the race) + h - (mean h of the race),
    h = a[driver] + sl[driver]·agec + b[machine] + dv[machine]·posc + η[1]·lead
        + β[2e-1]·s + β[2e]·s² + td[driver]·s_d + tm[machine]·s_m
        + fage[age bin] + Σ_k cx[machine, k]·x[race, k],   s = stint/10, e = the lap's era

(stint age in tens of laps, which keeps β's two terms on similar scales; `sl`
are the drivers' career slopes in % per decade of age and `dv` the cars'
in-season development trends in % per season; η the lead-lap effect in %; `td`
and `tm` the drivers' and cars' deviations from the shared tyre slope, in % per
10 laps of stint age, on s_d and s_m: s centred on the driver's and on the
car-season's mean; `fage` the population age curve per age bin, 0 for laps of
unknown age; `cx` the car-seasons' slopes on the race's circuit covariates
`d.race_x`, stored column by column (covariate k of machine m at
(k - 1)·n_machines + m); see `lap_effects`). As in
the race-time model, centring within each race makes γ the race's mean lap, so
the intercepts are not correlated with the slopes and effects: with ~1,000 laps
per race the uncentred form had near-degenerate directions that kept NUTS at
its maximum tree depth. Has a fused reverse rule: per-lap derivatives from
ForwardDiff duals, scattered into the parameter vectors.

#113 terms, switched on by `ctx` (`LapContext`): `ηt`, the traffic bins' effects
(h += ηt[bin] for each of the lap's `ctx.tbin` bins); `φ`, each car-season's slope on
the field pace (h += φ[machine]·fp); and `sh`, the shortfall offsets, laid out as
[driver logit π; car-season logit π; driver log λ; car-season log λ]. With them the
lap's incident probability and loss mean are
    logit q = logit πr[race] (+ πd[driver] without big losses) + sh_π[driver] + sh_π[machine],
    log λ_lap = log λr[race] + sh_λ[driver] + sh_λ[machine],
(with `ctx.fpace` also + κ[1]·fp on logit q and + κ[2]·fp on log λ_lap: the field
pace moves the shortfall too, so slow laps of a wet spell are conditions as well as
losses), and μ is the lap's mean pace rather than its clean-lap location: the pace noise is
centred on μ - q_b·λ_b, the edge the shortfall is measured from, with q_b and λ_b the
lap's q and λ_lap without the field-pace term. Mean pace is what the laps pin down; the
edge is split from it only by the shape of the distribution, a ridge the sampler would
otherwise have to follow (#113). The field pace's part is left out of the edge: in wet
races (λ ≈ 6 %, fp up to ±9 %) it moved the edge by tens of % of lap time per unit κ,
and the 2011–2026 fit diverged on nearly every iteration. Off, these are unused.

#116 terms, switched on by `cond` (`LapConditions`): `cv`, the shared condition effects
(laid out as `cond_names`): h += the compound's offset against SOFT and its stint slope
(·s), the track-temperature slope (·tt) and the rain effect; with `short` also wet tyres
and rain on the shortfall, logit q += κ_wet_π·wet + κ_rain_π·rain and log λ_lap +=
κ_wet_λ·wet + κ_rain_λ·rain, left out of the edge as the field pace's part is: the
offsets move the limit, the κ terms the losses beyond it. `wv` (with `cond.wetdev`), the
car-seasons' then the drivers' deviations on wet-tyre laps: h += (wv[machine] + wv[n_machines
+ driver])·wet. Off, these are unused.
"""
function lap_loglik(
        γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ρ, λ2, ηt, φ, sh, κ, cv, wv,
        rwk::RaceWalk, ctx, cond, d::LapData
    )
    h, hbar = lap_h(a, b, β, sl, dv, η, td, tm, fage, cx, xr, ηt, φ, cv, wv, rwk, ctx, cond, d)
    nc, nm = length(d.competitors), length(d.machines)
    s = 0.0
    for j in eachindex(d.y)
        r = d.race[j]
        μ = γ[r] + δ[r] * d.fracc[j] + h[j] - hbar[r]
        if ctx.short        # driver and car-season shortfall offsets; μ the mean pace (#113)
            c, m = d.comp[j], d.mach[j]
            f = ctx.fpace ? ctx.fp[j] : 0.0
            xb = logit(πr[r]) + (iszero(ρ) ? πd[c] : zero(eltype(πd))) + sh[c] + sh[nc + m]
            λb = λr[r] * exp(sh[nc + nm + c] + sh[2nc + nm + m])
            cq, cλ = cond.on ? cond_short(cv, cond, j) : (0.0, 0.0)   # wet tyres and rain on the shortfall (#116)
            q, λl = logistic(xb + κ[κ_row(κ, 1, r)] * f + cq), λb * exp(κ[κ_row(κ, 2, r)] * f + cλ)
            e = μ - logistic(xb) * λb       # the edge from the base shortfall: the field pace only shapes the losses
            s += iszero(ρ) ? paceloss_logpdf(d.y[j] - e, σ, q, λl) :
                pacebig_logpdf(d.y[j] - e, σ, q, λl, logistic(logit(ρ) + πd[c]), λ2)
        elseif iszero(ρ)    # single loss: the driver's offset is on the incident probability
            s += paceloss_logpdf(d.y[j] - μ, σ, row_π(πr, r, πd, d.comp[j]), λr[r])
        else                # with big losses it is on the big-loss share (#108)
            s += pacebig_logpdf(d.y[j] - μ, σ, πr[r], λr[r], logistic(logit(ρ) + πd[d.comp[j]]), λ2)
        end
    end
    return s
end

# The circuit term of machine m at race r: Σ_k cx[(k - 1)·n_machines + m]·x[r, k]
@inline function circuit_term(cx, x, m, r, nm)
    v = zero(eltype(cx))
    for k in axes(x, 2)
        v += cx[(k - 1) * nm + m] * x[r, k]
    end
    return v
end

# Per-lap h = driver + career slope + car + car development + lead lap + tyre terms
# + age curve + circuit slopes (+ traffic bins and field-pace slopes, #113), and its mean per race.
function lap_h(a, b, β, sl, dv, η, td, tm, fage, cx, xr, ηt, φ, cv, wv, rwk::RaceWalk, ctx, cond, d::LapData)
    T = promote_type(
        eltype(a), eltype(b), eltype(β), eltype(sl), eltype(dv), eltype(η), eltype(td), eltype(tm),
        eltype(fage), eltype(cx), eltype(xr), eltype(ηt), eltype(φ), eltype(cv), eltype(wv)
    )
    h = Vector{T}(undef, length(d.y))
    ncv = cond.on ? (ctx.short ? last(COND_KAPPA) : COND_RAIN) : 0   # = length(cond_names(ctx.short)), without allocating
    rdm = cond.on ? race_age_means(cond, d) : Float64[]             # `racedegc`: each race's mean age, else zeros
    args = (a, b, β, sl, dv, η, td, tm, fage, cx, xr, ηt, φ, cv, wv, rwk, ctx, cond, d, ncv, rdm)
    rs = lap_chunks(length(d.y))
    if length(rs) == 1
        hbar = zeros(T, length(d.races))
        _lap_h_rows!(h, hbar, first(rs), args...)
    else                    # within-chain threads (#168): each chunk its own race sums
        hbs = [zeros(T, length(d.races)) for _ in rs]
        Threads.@threads :static for ci in eachindex(rs)
            _lap_h_rows!(h, hbs[ci], rs[ci], args...)
        end
        hbar = reduce(+, hbs)
    end
    hbar ./= d.race_n
    return h, hbar
end

function _lap_h_rows!(
        h, hbar, js, a, b, β, sl, dv, η, td, tm, fage, cx, xr, ηt, φ, cv, wv, rwk::RaceWalk, ctx, cond,
        d::LapData, ncv, rdm
    )
    T = eltype(h)
    rw = !isempty(rwk.lap)
    nm, nc = length(d.machines), length(d.competitors)
    for j in js
        st = lap_age(cond, d, j) / 10          # the true tyre age with `tyreage` (#124), else the stint age
        h[j] = a[d.comp[j]] + sl[d.comp[j]] * d.agec[j] + b[d.mach[j]] + dv[d.mach[j]] * d.posc[j] +
            η[1] * d.lead[j] + β[2d.era[j] - 1] * st + β[2d.era[j]] * st^2 +
            td[d.comp[j]] * lap_age_cd(cond, d, j) + tm[d.mach[j]] * lap_age_cm(cond, d, j) +
            (d.abin[j] > 0 ? fage[d.abin[j]] : zero(T)) + circuit_term(cx, d.race_x, d.mach[j], d.race[j], nm) +
            (rw ? xr[rwk.lap[j]] : zero(T))        # the car's works at this race (race-level chassis walk)
        if ctx.traffic
            for g in axes(ctx.tbin, 2)
                k = ctx.tbin[j, g]
                k > 0 && (h[j] += ηt[k])
            end
        end
        ctx.fpace && (h[j] += φ[d.mach[j]] * ctx.fp[j])
        if cond.on          # compound offsets and stint slopes, track temperature, rain (#116)
            k = cond.comp[j]
            k > 1 && (h[j] += cv[COND_OFFSET[k - 1]] + cv[COND_SLOPE[k - 1]] * st)
            cond.racedeg && (h[j] += cv[ncv + d.race[j]] * (st - rdm[d.race[j]]))   # `racedeg` (#124): the race's own stint slope
            h[j] += cv[COND_TT] * cond.tt[j] + cv[COND_RAIN] * cond.rain[j]
            cond.wetdev && (
                h[j] += (
                    wv[d.mach[j]] + wv[nm + d.comp[j]] +
                        (length(wv) > nm + nc ? wv[nm + nc + d.race[j]] : zero(eltype(wv)))
                ) * cond.wet[j]
            )
        end
        hbar[d.race[j]] += h[j]
    end
    return nothing
end

"""
    lap_chunks(N) -> Vector{UnitRange{Int}}

The rows 1:N split for within-chain threads (#168): one range per thread, or one range
(the serial path, bit-identical to the unthreaded code) with one thread, with
`LAP_THREADS[] = 1`, or for fewer than `LAP_THREAD_MIN` rows. With more threads the
gradient sums are taken per chunk and added, so they agree with one thread to rounding.
"""
function lap_chunks(N::Int)
    nt = LAP_THREADS[] > 0 ? min(LAP_THREADS[], Threads.nthreads()) : Threads.nthreads()
    (nt <= 1 || N < LAP_THREAD_MIN[]) && return [1:N]
    b = round.(Int, range(0, N; length = nt + 1))
    return [(b[k] + 1):b[k + 1] for k in 1:nt]
end
"Threads per lap-likelihood loop: 0 for all of Julia's threads (`--threads`), 1 for the serial path (#168)."
const LAP_THREADS = Ref(0)
"Fewest rows worth splitting across threads (#168)."
const LAP_THREAD_MIN = Ref(2000)

# The clean laps' per-lap mean gradients gμ (and the race intercepts' gγ) taken back to the terms
# of h (drivers, cars, slopes, tyres, conditions, …), added into the arrays of `G`. h enters every
# lap of its race through the race mean: dμ_k/dh_j = [k = j] - 1/n_race. Shared by `lap_loglik`'s
# rule and `lap_f01`'s (#128).
function _lap_h_pullback!(G, gμ, gγ, rw::Bool, rwk::RaceWalk, ctx, cond, d::LapData, ncvg, rdmg)
    rs = lap_chunks(length(d.y))
    if length(rs) == 1
        _lap_h_pullback_rows!(G, first(rs), gμ, gγ, rw, rwk, ctx, cond, d, ncvg, rdmg)
    else                    # within-chain threads (#168): each chunk its own gradient arrays, then added
        Gs = [map(zero, G) for _ in rs]
        Threads.@threads :static for ci in eachindex(rs)
            _lap_h_pullback_rows!(Gs[ci], rs[ci], gμ, gγ, rw, rwk, ctx, cond, d, ncvg, rdmg)
        end
        for Gc in Gs, (x, y) in zip(G, Gc)
            x .+= y
        end
    end
    return G
end

function _lap_h_pullback_rows!(G, js, gμ, gγ, rw::Bool, rwk::RaceWalk, ctx, cond, d::LapData, ncvg, rdmg)
    nm, nc = length(d.machines), length(d.competitors)
    for j in js
        gh = gμ[j] - gγ[d.race[j]] / d.race_n[d.race[j]]
        st = lap_age(cond, d, j) / 10
        G.ga[d.comp[j]] += gh; G.gb[d.mach[j]] += gh
        G.gsl[d.comp[j]] += gh * d.agec[j]
        G.gdv[d.mach[j]] += gh * d.posc[j]
        G.gβ[2d.era[j] - 1] += gh * st; G.gβ[2d.era[j]] += gh * st^2
        G.gη[1] += gh * d.lead[j]
        G.gtd[d.comp[j]] += gh * lap_age_cd(cond, d, j); G.gtm[d.mach[j]] += gh * lap_age_cm(cond, d, j)
        d.abin[j] > 0 && (G.gfage[d.abin[j]] += gh)
        for k in axes(d.race_x, 2)
            G.gcx[(k - 1) * nm + d.mach[j]] += gh * d.race_x[d.race[j], k]
        end
        rw && (G.gxr[rwk.lap[j]] += gh)
        if ctx.traffic
            for g in axes(ctx.tbin, 2)
                k = ctx.tbin[j, g]
                k > 0 && (G.gηt[k] += gh)
            end
        end
        ctx.fpace && (G.gφ[d.mach[j]] += gh * ctx.fp[j])
        if cond.on
            k = cond.comp[j]
            k > 1 && (G.gcv[COND_OFFSET[k - 1]] += gh; G.gcv[COND_SLOPE[k - 1]] += gh * st)
            cond.racedeg && (G.gcv[ncvg + d.race[j]] += gh * (st - rdmg[d.race[j]]))   # `racedeg`
            G.gcv[COND_TT] += gh * cond.tt[j]; G.gcv[COND_RAIN] += gh * cond.rain[j]
            if cond.wetdev
                gw = gh * cond.wet[j]
                G.gwv[d.mach[j]] += gw; G.gwv[nm + d.comp[j]] += gw
                length(G.gwv) > nm + nc && (G.gwv[nm + nc + d.race[j]] += gw)   # `wetrace` offsets
            end
        end
    end
    return nothing
end

# Where `κ` holds race r's field-pace slope on the shortfall's logit π (k = 1) or log λ (k = 2): one pair for all races,
# or each race its own (`racekappa`), the π slopes first
@inline κ_row(κ, k, r) = length(κ) == 2 ? k : (k - 1) * (length(κ) ÷ 2) + r

# logistic(x) kept inside (0, 1): from x ≈ 37 it rounds to 1 and ∂ℓ/∂q is 0/0 (every trajectory through such a race
# failed in the first `racekappa` trial, #210). The value keeps its exact log weights (log q, log(1 - q)).
@inline open_logistic(x) = clamp(logistic(x), floatmin(Float64), prevfloat(1.0))

# One clean lap's shortfall-branch derivatives scattered into the gradients: pμ, pπ and pλ are
# ∂ℓ/∂μ, ∂ℓ/∂q and ∂ℓ/∂λ_lap at the lap's q, λ_lap and the base q_b, λ_b (see `lap_loglik`)
@inline function _short_scatter!(g, j, r, c, m, nc, nm, pμ, pπ, pλ, q, λl, qb, λb, f, big, cshort, πr, λr, ctx, cond, d)
    # e = μ - q_b·λ_b: the base shortfall also moves the location, the field pace's part doesn't
    wqm, wλm = pπ * q * (1 - q), pλ * λl     # through the mixture: ∂ℓ/∂(logit q), ∂ℓ/∂(log λ_lap)
    wq = wqm - pμ * λb * qb * (1 - qb)       # ∂ℓ/∂(base logit q)
    wλ = wλm - pμ * qb * λb                  # ∂ℓ/∂(base log λ)
    g.gπr[r] += wq / (πr[r] * (1 - πr[r]))
    big || (g.gπd[c] += wq)
    g.gsh[c] += wq; g.gsh[nc + m] += wq
    g.gsh[nc + nm + c] += wλ; g.gsh[2nc + nm + m] += wλ
    ctx.fpace && (g.gκ[κ_row(g.gκ, 1, r)] += wqm * f; g.gκ[κ_row(g.gκ, 2, r)] += wλm * f)
    if cshort
        w, rn = cond.wet[j], cond.rain[j]
        g.gcv[COND_KAPPA[1]] += wqm * w; g.gcv[COND_KAPPA[2]] += wλm * w
        g.gcv[COND_KAPPA[3]] += wqm * rn; g.gcv[COND_KAPPA[4]] += wλm * rn
    end
    g.gμ[j] = pμ
    g.gγ[r] += pμ; g.gδ[r] += pμ * d.fracc[j]
    g.gλr[r] += wλ / λr[r]
    return nothing
end

# The clean laps' main pass over the rows `js` (see `_lap_vg`), accumulating into `g` (the gradient
# arrays, as `_short_scatter!` takes them) and `S` (∂σ, ∂ρ, ∂λ2, the log density); per-lap outputs
# (gμ, and with the incident term V1, P, Qm) are written at their own rows, so chunks can run on
# their own threads (#168)
function _lap_pass!(
        g, S, js, h, hbar, γ, δ, σ, πr, λr, πd, ρ, λ2, sh, κ, cv, I, V1, P, Qm, Lr, lqr, noπd, ρd, lρd, lρ,
        big, cshort, ctx, cond, d::LapData
    )
    inc = I !== nothing
    nc, nm = length(d.competitors), length(d.machines)
    gπr, gπd, gμ, gγ, gδ, gλr = g.gπr, g.gπd, g.gμ, g.gγ, g.gδ, g.gλr
    # a driver's laps in a race are consecutive, so their π is computed once (afresh in each chunk)
    rc_last, q, lq = (0, 0), 0.0, (0.0, 0.0)
    λl, xb, λb, κπ, κλ = 0.0, 0.0, 0.0, 0.0, 0.0
    for j in js
        r, y, c = d.race[j], d.y[j], d.comp[j]
        μ = γ[r] + δ[r] * d.fracc[j] + h[j] - hbar[r]
        if ctx.short        # driver and car-season shortfall offsets, μ the mean pace (#113; see lap_loglik)
            m = d.mach[j]
            if (r, c) != rc_last                    # a driver's laps in a race: consecutive, one machine
                xb = Lr[r] + (big ? 0.0 : πd[c]) + sh[c] + sh[nc + m]
                λb = λr[r] * exp(sh[nc + nm + c] + sh[2nc + nm + m])
                ctx.fpace && ((κπ, κλ) = (κ[κ_row(κ, 1, r)], κ[κ_row(κ, 2, r)]))
                rc_last = (r, c)
            end
            f = ctx.fpace ? ctx.fp[j] : 0.0         # the field pace on the shortfall, per lap
            cq, cλ = cshort ? cond_short(cv, cond, j) : (0.0, 0.0)   # wet tyres and rain on the shortfall (#116)
            x = xb + κπ * f + cq
            q = open_logistic(x)
            lq = (-log1pexp(x), x - log1pexp(x))
            λl = λb * exp(κλ * f + cλ)
            qb = logistic(xb)
            e = μ - qb * λb                         # the edge from the base shortfall (see lap_loglik)
            if big
                ρl, lρl = noπd ? (ρ, lρ) : (ρd[c], lρd[c])
                v, pμ, pσ, pπ, pλ, pρ, pλ2 = pacebig_row_vg(y, 0.0, 0.0, false, e, σ, q, λl, ρl, λ2, lq, lρl)
                S[3] += pλ2
                if noπd
                    S[2] += pρ
                else
                    w = pρ * ρl * (1 - ρl)
                    S[2] += w / (ρ * (1 - ρ)); gπd[c] += w
                end
            elseif inc                              # log f₀ and the incident's log f₁, one EMG of the lap's loss for both
                r0, r1 = paceloss_inc_row_vg(y, e, σ, q, λl, I.λI1[r], I.λI2[r], I.ρI, lq)
                v, pμ, pσ, pπ, pλ = r0
            else
                v, pμ, pσ, pπ, pλ = paceloss_row_vg(y, e, σ, q, λl, lq)
            end
            S[4] += v
            if inc                                  # scattered after the pass
                v1, p1μ, p1σ, p1q, p1λ, p1I1, p1I2, p1ρ = r1
                V1[j] = v1 - v
                P[1, j] = pμ; P[2, j] = pσ; P[3, j] = pπ; P[4, j] = pλ
                P[5, j] = p1μ; P[6, j] = p1σ; P[7, j] = p1q; P[8, j] = p1λ
                P[9, j] = p1I1; P[10, j] = p1I2; P[11, j] = p1ρ
                Qm[1, j] = q; Qm[2, j] = λl; Qm[3, j] = qb; Qm[4, j] = λb
                continue
            end
            _short_scatter!(g, j, r, c, m, nc, nm, pμ, pπ, pλ, q, λl, qb, λb, f, big, cshort, πr, λr, ctx, cond, d)
            S[1] += pσ
            continue
        end
        if noπd || big
            q, lq = πr[r], lqr[r]
        elseif (r, c) != rc_last
            x = Lr[r] + πd[c]
            q = open_logistic(x)
            lq = (-log1pexp(x), x - log1pexp(x))
            rc_last = (r, c)
        end
        if big
            ρl, lρl = noπd ? (ρ, lρ) : (ρd[c], lρd[c])
            v, pμ, pσ, pπ, pλ, pρ, pλ2 = pacebig_row_vg(y, 0.0, 0.0, false, μ, σ, q, λr[r], ρl, λ2, lq, lρl)
            S[3] += pλ2
            if noπd
                S[2] += pρ
            else
                w = pρ * ρl * (1 - ρl)               # ∂ℓ/∂(logit of the lap's big-loss share)
                S[2] += w / (ρ * (1 - ρ)); gπd[c] += w
            end
            gπr[r] += pπ
        else
            v, pμ, pσ, pπ, pλ = paceloss_row_vg(y, μ, σ, q, λr[r], lq)
            w = pπ * q * (1 - q)                     # ∂ℓ/∂(logit of the lap's π)
            gπr[r] += w / (πr[r] * (1 - πr[r])); gπd[c] += w
        end
        S[4] += v
        gμ[j] = pμ
        gγ[r] += pμ; gδ[r] += pμ * d.fracc[j]
        S[1] += pσ; gλr[r] += pλ
    end
    return nothing
end

# The incident term's scatter over the rows `js` (see `_lap_vg`): each lap's f₀ and f₁ partials
# weighted by its posterior incident share, into `g`, gλI1, gλI2 and S (∂σ, ∂ρI)
function _inc_scatter!(g, gλI1, gλI2, S, js, V1, P, Qm, R, lπ, lD, πr, λr, cshort, ctx, cond, d::LapData)
    nc, nm = length(d.competitors), length(d.machines)
    for j in js
        r, c, m, k = d.race[j], d.comp[j], d.mach[j], R.gc[j]
        w1 = exp(lπ[k] + V1[j] - log(R.n[k]) - lD[k])
        w0 = 1 - w1
        pμ = w0 * P[1, j] + w1 * P[5, j]
        S[1] += w0 * P[2, j] + w1 * P[6, j]
        pπ = w0 * P[3, j] + w1 * P[7, j]
        pλ = w0 * P[4, j] + w1 * P[8, j]
        gλI1[r] += w1 * P[9, j]; gλI2[r] += w1 * P[10, j]; S[2] += w1 * P[11, j]
        f = ctx.fpace ? ctx.fp[j] : 0.0
        _short_scatter!(
            g, j, r, c, m, nc, nm, pμ, pπ, pλ, Qm[1, j], Qm[2, j], Qm[3, j], Qm[4, j], f, false, cshort,
            πr, λr, ctx, cond, d
        )
    end
    return nothing
end

# `lap_loglik`'s value and gradients, and with an incident term `I` (`lap_loglik_inc`, #128) the
# clean laps' share of it: each lap's log f₁ is taken in the same pass as its log f₀, and its
# gradients are scattered after the pass, weighted by the lap's posterior incident share.
function _lap_vg(
        γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ρ, λ2, ηt, φ, sh, κ, cv, wv, I,
        rwk::RaceWalk, ctx, cond, d::LapData
    )
    inc = I !== nothing
    h, hbar = lap_h(a, b, β, sl, dv, η, td, tm, fage, cx, xr, ηt, φ, cv, wv, rwk, ctx, cond, d)
    gcv, gwv = zeros(length(cv)), zeros(length(wv))
    cshort = cond.on && ctx.short && length(cv) >= last(COND_KAPPA)
    ncvg = cond.on ? (ctx.short ? last(COND_KAPPA) : COND_RAIN) : 0   # `racedeg`'s block starts after the shared terms
    rdmg = cond.on ? race_age_means(cond, d) : Float64[]
    gxr, rw = zeros(length(xr)), !isempty(rwk.lap)
    gηt, gφ, gsh, gκ = zeros(length(ηt)), zeros(length(φ)), zeros(length(sh)), zeros(length(κ))
    nc = length(d.competitors)
    N = length(d.y)
    gμ = zeros(N)
    gγ, gδ, ga, gb, gβ = zeros(length(γ)), zeros(length(δ)), zeros(length(a)), zeros(length(b)), zeros(length(β))
    gsl, gdv = zeros(length(sl)), zeros(length(dv))
    gη, gtd, gtm = zeros(length(η)), zeros(length(td)), zeros(length(tm))
    gfage, gcx = zeros(length(fage)), zeros(length(cx))
    nm = length(d.machines)
    big = !iszero(ρ)
    lρ = big ? (log1p(-ρ), log(ρ)) : (0.0, 0.0)
    gπr, gλr, gπd = zeros(length(πr)), zeros(length(λr)), zeros(length(πd))
    gsc = (; gπr, gπd, gsh, gκ, gcv, gμ, gγ, gδ, gλr)
    if inc
        (ctx.short && !big) || throw(ArgumentError("the incident term is for the lap model with the shortfall and no big losses"))
        # log f₁ - log f₀; per lap (a column each): ∂ log f₀ (μ, σ, q, λ) and ∂ log f₁ (μ, σ, q, λ, λI1, λI2, ρI);
        # q, λ_lap, q_b, λ_b
        V1, P, Qm = zeros(N), zeros(11, N), zeros(4, N)
    end
    # per race: logit π and the log mixture weights, so a lap without a driver offset
    # costs no extra exp or log
    Lr = [log(p / (1 - p)) for p in πr]
    lqr = [(log1p(-p), log(p)) for p in πr]
    noπd = all(iszero, πd)
    # with big losses the drivers' offsets are on the big-loss share (#108), once per driver
    ρd = big && !noπd ? [logistic(logit(ρ) + o) for o in πd] : Float64[]
    lρd = big && !noπd ? [(log1p(-p), log(p)) for p in ρd] : Tuple{Float64, Float64}[]
    V1o, Po, Qmo = inc ? (V1, P, Qm) : (Float64[], zeros(0, 0), zeros(0, 0))
    pargs = (
        h, hbar, γ, δ, σ, πr, λr, πd, ρ, λ2, sh, κ, cv, I, V1o, Po, Qmo, Lr, lqr, noπd, ρd, lρd, lρ, big, cshort,
        ctx, cond, d,
    )
    S = zeros(4)
    rs = lap_chunks(N)
    if length(rs) == 1
        _lap_pass!(gsc, S, first(rs), pargs...)
    else                    # within-chain threads (#168): each chunk its own sums (gμ and the per-lap arrays are by row)
        gs = [map(x -> x === gμ ? gμ : zero(x), gsc) for _ in rs]
        Ss = [zeros(4) for _ in rs]
        Threads.@threads :static for ci in eachindex(rs)
            _lap_pass!(gs[ci], Ss[ci], rs[ci], pargs...)
        end
        for (gc, Sc) in zip(gs, Ss)
            for (x, y) in zip(gsc, gc)
                x === y || (x .+= y)
            end
            S .+= Sc
        end
    end
    gσ, gρ, gλ2, val = S
    gI = nothing
    if inc
        # the driver-races: log D_g = log((1 - π_g) + π_g·M_g), M_g the mean of f₁/f₀ over the group's
        # laps (exp(so_g) the other segments' sum); each lap's weight ω = π_g·(f₁/f₀)/(n_g·D_g)
        R = I.rows
        ng = length(R.comp)
        mx = [x for x in I.so]
        for j in 1:N
            k = R.gc[j]; V1[j] > mx[k] && (mx[k] = V1[j])
        end
        sm = [isfinite(I.so[k]) ? exp(I.so[k] - mx[k]) : 0.0 for k in 1:ng]
        for j in 1:N
            k = R.gc[j]; sm[k] += exp(V1[j] - mx[k])
        end
        lme = [mx[k] + log(sm[k]) - log(R.n[k]) for k in 1:ng]
        lπ = [log(p) for p in I.πg]
        lD = [logaddexp(log1p(-I.πg[k]), lπ[k] + lme[k]) for k in 1:ng]
        val += sum(lD)
        gso = [isfinite(I.so[k]) ? exp(lπ[k] + I.so[k] - log(R.n[k]) - lD[k]) : 0.0 for k in 1:ng]
        gπg = [expm1(lme[k]) * exp(-lD[k]) for k in 1:ng]
        gλI1, gλI2 = zeros(length(I.λI1)), zeros(length(I.λI2))
        S2 = [gσ, 0.0]                      # ∂σ (continuing the main pass's sum, as the serial code did), ∂ρI
        iargs = (V1, P, Qm, R, lπ, lD, πr, λr, cshort, ctx, cond, d)
        if length(rs) == 1
            _inc_scatter!(gsc, gλI1, gλI2, S2, first(rs), iargs...)
        else
            gs = [map(x -> x === gμ ? gμ : zero(x), gsc) for _ in rs]
            g1s, g2s, S2s = [zero(gλI1) for _ in rs], [zero(gλI2) for _ in rs], [zeros(2) for _ in rs]
            Threads.@threads :static for ci in eachindex(rs)
                _inc_scatter!(gs[ci], g1s[ci], g2s[ci], S2s[ci], rs[ci], iargs...)
            end
            for ci in eachindex(rs)
                for (x, y) in zip(gsc, gs[ci])
                    x === y || (x .+= y)
                end
                gλI1 .+= g1s[ci]; gλI2 .+= g2s[ci]; S2 .+= S2s[ci]
            end
        end
        gσ, gρI = S2
        gI = (gλI1, gλI2, gρI, gso, gπg)
    end
    G = (; ga, gb, gsl, gdv, gβ, gη, gtd, gtm, gfage, gcx, gxr, gηt, gφ, gcv, gwv)
    _lap_h_pullback!(G, gμ, gγ, rw, rwk, ctx, cond, d, ncvg, rdmg)
    return val, (
            gγ, gδ, ga, gb, gβ, gsl, gdv, gη, gtd, gtm, gfage, gcx, gxr, gσ, gπr, gλr, gπd, gρ, gλ2, gηt, gφ, gsh, gκ,
            gcv, gwv,
        ), gI
end

function ChainRulesCore.rrule(
        ::typeof(lap_loglik), γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ρ,
        λ2, ηt, φ, sh, κ, cv, wv, rwk::RaceWalk, ctx, cond, d::LapData
    )
    val, g, _ = _lap_vg(
        γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ρ, λ2, ηt, φ, sh, κ, cv, wv, nothing,
        rwk, ctx, cond, d
    )
    # the closure captures the gradients as one tuple, bound once: capturing scalar sums that the
    # loop reassigned boxed them, and the loop's updates were dynamic, ~40% of a gradient (#102)
    pullback(Δ) = (NoTangent(), map(x -> Δ .* x, g)..., NoTangent(), NoTangent(), NoTangent(), NoTangent())
    return val, pullback
end

"""
    lap_loglik_inc(γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ηt, φ, sh, κ, cv, wv,
                   λI1, λI2, ρI, so, πg, rows::IncidentRows, rwk, ctx, cond, d) -> Real

The clean laps' log-likelihood with the race model's incident process (#128): `lap_loglik`
(with the shortfall and no big losses) plus, for each driver-race g of `rows`,
log((1 - π_g) + π_g·M_g), M_g the mean of f₁/f₀ over the driver-race's laps — so its density
is (1 - π_g)·∏ f₀ + π_g·mean_l (f₁(l)·∏_{k≠l} f₀(k)): at most one incident per driver-race,
on any of its laps. f₁ is f₀ with an incident's loss added (`paceinc_row_vg`), of mean `λI1[race]`
(routine) or `λI2[race]` (big, share `ρI`), in % of the clean lap. `so[g]` is the log of the
summed f₁/f₀ over the driver-race's starts and other laps (−Inf for none: see `segment_inc`).
One pass over the laps: each lap's f₁ is taken with its f₀.
"""
function lap_loglik_inc(
        γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ηt, φ, sh, κ, cv, wv,
        λI1, λI2, ρI, so, πg, rows::IncidentRows, rwk::RaceWalk, ctx, cond, d::LapData
    )
    # generic (any number type: ForwardDiff checks, plain evaluation); the rule has the fused pass
    ctx.short || throw(ArgumentError("the incident term is for the lap model with the shortfall"))
    h, hbar = lap_h(a, b, β, sl, dv, η, td, tm, fage, cx, xr, ηt, φ, cv, wv, rwk, ctx, cond, d)
    nc, nm = length(d.competitors), length(d.machines)
    T = promote_type(
        eltype(γ), eltype(δ), eltype(h), typeof(σ), eltype(πr), eltype(λr), eltype(πd), eltype(sh), eltype(κ),
        eltype(cv), eltype(λI1), eltype(λI2), typeof(ρI), eltype(so), eltype(πg)
    )
    s0, Δ = zero(T), Vector{T}(undef, length(d.y))
    for j in eachindex(d.y)
        r, c, m = d.race[j], d.comp[j], d.mach[j]
        μ = γ[r] + δ[r] * d.fracc[j] + h[j] - hbar[r]
        f = ctx.fpace ? ctx.fp[j] : 0.0
        xb = logit(πr[r]) + πd[c] + sh[c] + sh[nc + m]
        λb = λr[r] * exp(sh[nc + nm + c] + sh[2nc + nm + m])
        cq, cλ = cond.on ? cond_short(cv, cond, j) : (0.0, 0.0)
        q, λl = logistic(xb + κ[κ_row(κ, 1, r)] * f + cq), λb * exp(κ[κ_row(κ, 2, r)] * f + cλ)
        x = d.y[j] - (μ - logistic(xb) * λb)
        v0 = paceloss_logpdf(x, σ, q, λl)
        s0 += v0
        Δ[j] = paceinc_logpdf(x, σ, q, λl, λI1[r], λI2[r], ρI) - v0
    end
    lse = group_logsumexp(Δ, rows.gc, so)
    return s0 + sum(logaddexp(log1p(-πg[k]), log(πg[k]) + lse[k] - log(rows.n[k])) for k in eachindex(rows.comp))
end

# For each group g, log(exp(prev[g]) + Σ_{k: grp[k] = g} exp(v[k])), −Inf for none (generic)
function group_logsumexp(v, grp::Vector{Int}, prev)
    T = promote_type(eltype(v), eltype(prev))
    mx = T[p for p in prev]
    for (x, g) in zip(v, grp)
        x > mx[g] && (mx[g] = x)
    end
    sm = T[isfinite(prev[g]) ? exp(prev[g] - mx[g]) : zero(T) for g in eachindex(prev)]
    for (x, g) in zip(v, grp)
        sm[g] += exp(x - mx[g])
    end
    return T[sm[g] > 0 ? mx[g] + log(sm[g]) : T(-Inf) for g in eachindex(prev)]
end
function ChainRulesCore.rrule(
        ::typeof(lap_loglik_inc), γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd,
        ηt, φ, sh, κ, cv, wv, λI1, λI2, ρI, so, πg, rows::IncidentRows, rwk::RaceWalk, ctx, cond,
        d::LapData
    )
    val, g, gI = _lap_vg(
        γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, 0.0, 0.0, ηt, φ, sh, κ, cv, wv,
        (; λI1, λI2, ρI, so, πg, rows), rwk, ctx, cond, d
    )
    gl = (g[1:17]..., g[20:25]..., gI...)        # without ρ and λ2
    pullback(Δ) = (NoTangent(), map(x -> Δ .* x, gl)..., NoTangent(), NoTangent(), NoTangent(), NoTangent(), NoTangent())
    return val, pullback
end
# β (tyres), sl (career slopes), dv (car development), η (lead laps), td, tm
# (tyre management), fage (age curve) and cx (circuit slopes) are tracked when
# sampled and constant zero vectors when the model leaves them out
# (`lap_effects(d; tyres, slopes, dev, lead, tyre_mgmt, age, circuits)`)
const _TA_OR_CONST = (ReverseDiff.TrackedArray, Vector{Float64})
for Tβ in _TA_OR_CONST, Tsl in _TA_OR_CONST, Tdv in _TA_OR_CONST, Tη in _TA_OR_CONST, Tt in _TA_OR_CONST,
        Tf in _TA_OR_CONST, Tc in _TA_OR_CONST, Td in _TA_OR_CONST
    @eval ReverseDiff.@grad_from_chainrules lap_loglik(
        γ::ReverseDiff.TrackedArray, δ::ReverseDiff.TrackedArray,
        a::ReverseDiff.TrackedArray, b::ReverseDiff.TrackedArray,
        β::$Tβ, sl::$Tsl, dv::$Tdv, η::$Tη, td::$Tt, tm::$Tt,
        fage::$Tf, cx::$Tc, xr::ReverseDiff.TrackedArray,
        σ::ReverseDiff.TrackedReal,
        πr::ReverseDiff.TrackedArray, λr::ReverseDiff.TrackedArray,
        πd::$Td, ρ::ReverseDiff.TrackedReal, λ2::ReverseDiff.TrackedReal,
        ηt::ReverseDiff.TrackedArray, φ::ReverseDiff.TrackedArray,
        sh::ReverseDiff.TrackedArray, κ::ReverseDiff.TrackedArray,
        cv::ReverseDiff.TrackedArray, wv::ReverseDiff.TrackedArray,
        rwk::RaceWalk, ctx, cond, d::LapData
    )
end
for Tβ in _TA_OR_CONST, Tsl in _TA_OR_CONST, Tdv in _TA_OR_CONST, Tη in _TA_OR_CONST, Tt in _TA_OR_CONST,
        Tf in _TA_OR_CONST, Tc in _TA_OR_CONST, Td in _TA_OR_CONST
    @eval ReverseDiff.@grad_from_chainrules lap_loglik_inc(
        γ::ReverseDiff.TrackedArray, δ::ReverseDiff.TrackedArray,
        a::ReverseDiff.TrackedArray, b::ReverseDiff.TrackedArray,
        β::$Tβ, sl::$Tsl, dv::$Tdv, η::$Tη, td::$Tt, tm::$Tt,
        fage::$Tf, cx::$Tc, xr::ReverseDiff.TrackedArray,
        σ::ReverseDiff.TrackedReal,
        πr::ReverseDiff.TrackedArray, λr::ReverseDiff.TrackedArray,
        πd::$Td, ηt::ReverseDiff.TrackedArray, φ::ReverseDiff.TrackedArray,
        sh::ReverseDiff.TrackedArray, κ::ReverseDiff.TrackedArray,
        cv::ReverseDiff.TrackedArray, wv::ReverseDiff.TrackedArray,
        λI1::ReverseDiff.TrackedArray, λI2::ReverseDiff.TrackedArray,
        ρI::ReverseDiff.TrackedReal, so::ReverseDiff.TrackedArray,
        πg::ReverseDiff.TrackedArray, rows::IncidentRows,
        rwk::RaceWalk, ctx, cond, d::LapData
    )
end

"""
    start_loglik(γ1, a, b, sd, sc, g, fage, cx, σ, π, λ, πd, d::LapData)

Log-likelihood of the lap-1 times in `d` (#66) under pace + loss noise, with
per-start mean

    μ = γ1[race] + h - (mean h of the race's starts),
    h = a[driver] + b[machine] + sd[driver] + sc[machine] + g[1]·r + g[2]·r²
        + fage[age bin] + Σ_k cx[machine, k]·x[race, k],   r = (grid slot - 1)/10

`a` and `b` are the drivers' and cars' pace effects shared with the clean laps,
as are the age curve `fage` and circuit slopes `cx` (see `lap_loglik`);
`sd` and `sc` their start effects (lap 1 against their pace), and `g` the cost of
starting further back. Centred within race as `lap_loglik`, with a fused
reverse rule.
"""
function start_loglik(γ1, a, b, sd, sc, g, fage, cx, xr, σ, π, λ, πd, rwk::RaceWalk, d::LapData)
    h, hbar = start_h(a, b, sd, sc, g, fage, cx, xr, rwk, d)
    s = 0.0
    for j in eachindex(d.s_y)
        r = d.s_race[j]
        q = logistic(logit(π) + πd[d.s_comp[j]])          # the driver's lap-1 incident offset (#108)
        s += paceloss_logpdf(d.s_y[j] - (γ1[r] + h[j] - hbar[r]), σ, q, λ)
    end
    return s
end

function start_h(a, b, sd, sc, g, fage, cx, xr, rwk::RaceWalk, d::LapData)
    T = promote_type(eltype(a), eltype(b), eltype(sd), eltype(sc), eltype(g), eltype(fage), eltype(cx), eltype(xr))
    rw = !isempty(rwk.start)
    h = Vector{T}(undef, length(d.s_y))
    hbar = zeros(T, length(d.races))
    nm = length(d.machines)
    for j in eachindex(d.s_y)
        gr = d.s_grid[j]
        h[j] = a[d.s_comp[j]] + b[d.s_mach[j]] + sd[d.s_comp[j]] + sc[d.s_mach[j]] + g[1] * gr + g[2] * gr^2 +
            (d.s_abin[j] > 0 ? fage[d.s_abin[j]] : zero(T)) + circuit_term(cx, d.race_x, d.s_mach[j], d.s_race[j], nm) +
            (rw ? xr[rwk.start[j]] : zero(T))
        hbar[d.s_race[j]] += h[j]
    end
    for r in eachindex(hbar)
        d.s_race_n[r] > 0 && (hbar[r] /= d.s_race_n[r])
    end
    return h, hbar
end

function ChainRulesCore.rrule(
        ::typeof(start_loglik), γ1, a, b, sd, sc, g, fage, cx, xr, σ, π, λ, πd, rwk::RaceWalk,
        d::LapData
    )
    h, hbar = start_h(a, b, sd, sc, g, fage, cx, xr, rwk, d)
    gxr, rw = zeros(length(xr)), !isempty(rwk.start)
    N = length(d.s_y)
    gμ = zeros(N)
    gγ, ga, gb, gsd, gsc, gg = zeros(length(γ1)), zeros(length(a)), zeros(length(b)), zeros(length(sd)),
        zeros(length(sc)), zeros(2)
    gfage, gcx = zeros(length(fage)), zeros(length(cx))
    nm = length(d.machines)
    gσ, gπ, gλ, val = 0.0, 0.0, 0.0, 0.0
    gπd = zeros(length(πd))
    L = log(π / (1 - π))
    for j in 1:N
        r, y, c = d.s_race[j], d.s_y[j], d.s_comp[j]
        μ = γ1[r] + h[j] - hbar[r]
        x = L + πd[c]                                  # the driver's lap-1 incident offset (#108)
        q = logistic(x)
        v, pμ, pσ, pπ, pλ = paceloss_row_vg(y, μ, σ, q, λ, (-log1pexp(x), x - log1pexp(x)))
        val += v
        gμ[j] = pμ; gγ[r] += pμ
        gσ += pσ; gλ += pλ
        w = pπ * q * (1 - q)                           # ∂ℓ/∂(logit of the start's π)
        gπ += w / (π * (1 - π)); gπd[c] += w
    end
    _start_h_pullback!((; ga, gb, gsd, gsc, gg, gfage, gcx, gxr), gμ, gγ, rw, rwk, d)
    gs = (gσ, gπ, gλ)          # bound once, so the closure does not box the loop's sums (see lap_loglik)
    pullback(Δ) = (
        NoTangent(), Δ .* gγ, Δ .* ga, Δ .* gb, Δ .* gsd, Δ .* gsc, Δ .* gg, Δ .* gfage, Δ .* gcx, Δ .* gxr,
        Δ * gs[1], Δ * gs[2], Δ * gs[3], Δ .* gπd, NoTangent(), NoTangent(),
    )
    return val, pullback
end
for Tf in _TA_OR_CONST, Tc in _TA_OR_CONST, Td in _TA_OR_CONST
    @eval ReverseDiff.@grad_from_chainrules start_loglik(
        γ1::ReverseDiff.TrackedArray, a::ReverseDiff.TrackedArray,
        b::ReverseDiff.TrackedArray, sd::ReverseDiff.TrackedArray,
        sc::ReverseDiff.TrackedArray, g::ReverseDiff.TrackedArray,
        fage::$Tf, cx::$Tc, xr::ReverseDiff.TrackedArray,
        σ::ReverseDiff.TrackedReal, π::ReverseDiff.TrackedReal,
        λ::ReverseDiff.TrackedReal, πd::$Td, rwk::RaceWalk, d::LapData
    )
end

# The starts' per-start mean gradients gμ (and the race intercepts' gγ, their sums per race) taken
# back to the terms of h, added into the arrays of `G`; shared by `start_loglik`'s rule and
# `start_mu`'s (#128)
function _start_h_pullback!(G, gμ, gγ, rw::Bool, rwk::RaceWalk, d::LapData)
    nm = length(d.machines)
    for j in eachindex(d.s_y)
        gh = gμ[j] - gγ[d.s_race[j]] / d.s_race_n[d.s_race[j]]
        gr = d.s_grid[j]
        G.ga[d.s_comp[j]] += gh; G.gb[d.s_mach[j]] += gh
        G.gsd[d.s_comp[j]] += gh; G.gsc[d.s_mach[j]] += gh
        G.gg[1] += gh * gr; G.gg[2] += gh * gr^2
        d.s_abin[j] > 0 && (G.gfage[d.s_abin[j]] += gh)
        for k in axes(d.race_x, 2)
            G.gcx[(k - 1) * nm + d.s_mach[j]] += gh * d.race_x[d.s_race[j], k]
        end
        rw && (G.gxr[rwk.start[j]] += gh)
    end
    return G
end

"""
    start_mu(γ1, a, b, sd, sc, g, fage, cx, xr, rwk, d) -> Vector

Each start's mean, γ1[race] + h - (mean h of the race's starts), as in `start_loglik`; for the
joint model's incident term, whose starts' likelihood is taken with their f₁ (`segment_inc`, #128).
"""
function start_mu(γ1, a, b, sd, sc, g, fage, cx, xr, rwk::RaceWalk, d::LapData)
    h, hbar = start_h(a, b, sd, sc, g, fage, cx, xr, rwk, d)
    return [γ1[d.s_race[j]] + h[j] - hbar[d.s_race[j]] for j in eachindex(d.s_y)]
end
function ChainRulesCore.rrule(::typeof(start_mu), γ1, a, b, sd, sc, g, fage, cx, xr, rwk::RaceWalk, d::LapData)
    μ = start_mu(γ1, a, b, sd, sc, g, fage, cx, xr, rwk, d)
    function pullback(Δ)
        gμ = collect(Float64, ChainRulesCore.unthunk(Δ))
        gγ = zeros(length(γ1))
        for j in eachindex(d.s_y)
            gγ[d.s_race[j]] += gμ[j]
        end
        G = (;
            ga = zeros(length(a)), gb = zeros(length(b)), gsd = zeros(length(sd)), gsc = zeros(length(sc)), gg = zeros(2),
            gfage = zeros(length(fage)), gcx = zeros(length(cx)), gxr = zeros(length(xr)),
        )
        _start_h_pullback!(G, gμ, gγ, !isempty(rwk.start), rwk, d)
        return (NoTangent(), gγ, G.ga, G.gb, G.gsd, G.gsc, G.gg, G.gfage, G.gcx, G.gxr, NoTangent(), NoTangent())
    end
    return μ, pullback
end
for Tf in _TA_OR_CONST, Tc in _TA_OR_CONST
    @eval ReverseDiff.@grad_from_chainrules start_mu(
        γ1::ReverseDiff.TrackedArray, a::ReverseDiff.TrackedArray,
        b::ReverseDiff.TrackedArray, sd::ReverseDiff.TrackedArray,
        sc::ReverseDiff.TrackedArray, g::ReverseDiff.TrackedArray,
        fage::$Tf, cx::$Tc, xr::ReverseDiff.TrackedArray, rwk::RaceWalk,
        d::LapData
    )
end

"""
    segment_inc(x, σ, q, λ, λI1, λI2, ρI, prev, grp, ng) -> Vector

One segment of laps (the starts, or the other laps) in the joint model's incident term (#128),
in one pass: row k's residual `x[k]` (lap minus mean) under pace + loss noise of scale `σ[k]`,
loss share `q[k]` and mean `λ[k]` (log f₀), and with an incident of mean `λI1[k]` (routine) or
`λI2[k]` (big, share `ρI`) added (log f₁). Returns `[s; Σ_k log f₀]` with, for each driver-race
g in 1:ng, s_g = log(exp(prev_g) + Σ_{k: grp[k] = g} f₁/f₀): `prev` carries an earlier segment's
sums (−Inf for none), and the last segment's s is `lap_loglik_inc`'s `so`.
"""
function segment_inc(x, σ, q, λ, λI1, λI2, ρI, prev, grp::Vector{Int}, ng::Int)
    # generic (any number type); the rule has the fused pass
    length(prev) == ng || throw(DimensionMismatch("prev has $(length(prev)) driver-races, not $ng"))
    v0 = paceloss_logpdf.(x, σ, q, λ)
    return vcat(group_logsumexp(paceinc_logpdf.(x, σ, q, λ, λI1, λI2, ρI) .- v0, grp, prev), sum(v0))
end

function _segment_inc(x, σ, q, λ, λI1, λI2, ρI, prev, grp::Vector{Int}, ng::Int)
    n = length(x)
    V, P = zeros(n), zeros(11, n)               # log f₁ - log f₀; per row ∂ log f₀ (x, σ, q, λ), ∂ log f₁ (x, σ, q, λ, λI1, λI2, ρI)
    s0 = 0.0
    for k in 1:n
        r0, r1 = paceloss_inc_row_vg(x[k], 0.0, σ[k], q[k], λ[k], λI1[k], λI2[k], ρI)
        v0, p0μ, p0σ, p0q, p0λ = r0
        v1, p1μ, p1σ, p1q, p1λ, p1I1, p1I2, p1ρ = r1
        s0 += v0
        V[k] = v1 - v0
        P[1, k] = -p0μ; P[2, k] = p0σ; P[3, k] = p0q; P[4, k] = p0λ          # ∂/∂x = -∂/∂μ
        P[5, k] = -p1μ; P[6, k] = p1σ; P[7, k] = p1q; P[8, k] = p1λ
        P[9, k] = p1I1; P[10, k] = p1I2; P[11, k] = p1ρ
    end
    mx = [float(p) for p in prev]
    for k in 1:n
        V[k] > mx[grp[k]] && (mx[grp[k]] = V[k])
    end
    sm = [isfinite(prev[g]) ? exp(prev[g] - mx[g]) : 0.0 for g in 1:ng]
    for k in 1:n
        sm[grp[k]] += exp(V[k] - mx[grp[k]])
    end
    out = [sm[g] > 0 ? mx[g] + log(sm[g]) : -Inf for g in 1:ng]
    return vcat(out, s0), V, P
end
function ChainRulesCore.rrule(::typeof(segment_inc), x, σ, q, λ, λI1, λI2, ρI, prev, grp::Vector{Int}, ng::Int)
    out, V, P = _segment_inc(x, σ, q, λ, λI1, λI2, ρI, prev, grp, ng)
    n = length(x)
    function pullback(Δ)
        Δv = ChainRulesCore.unthunk(Δ)
        gx, gσ, gq, gλ, gI1, gI2 = zeros(n), zeros(n), zeros(n), zeros(n), zeros(n), zeros(n)
        gρ = 0.0
        for k in 1:n
            g = grp[k]
            w1 = Δv[g] * exp(V[k] - out[g])         # ∂s_g/∂ log f₁ = f₁/f₀ over the group's sum
            w0 = Δv[ng + 1] - w1
            gx[k] = w0 * P[1, k] + w1 * P[5, k]
            gσ[k] = w0 * P[2, k] + w1 * P[6, k]
            gq[k] = w0 * P[3, k] + w1 * P[7, k]
            gλ[k] = w0 * P[4, k] + w1 * P[8, k]
            gI1[k] = w1 * P[9, k]; gI2[k] = w1 * P[10, k]; gρ += w1 * P[11, k]
        end
        gp = [isfinite(prev[g]) ? Δv[g] * exp(prev[g] - out[g]) : 0.0 for g in 1:ng]
        return NoTangent(), gx, gσ, gq, gλ, gI1, gI2, gρ, gp, NoTangent(), NoTangent()
    end
    return out, pullback
end
for Tp in _TA_OR_CONST
    @eval ReverseDiff.@grad_from_chainrules segment_inc(
        x::ReverseDiff.TrackedArray, σ::ReverseDiff.TrackedArray,
        q::ReverseDiff.TrackedArray, λ::ReverseDiff.TrackedArray,
        λI1::ReverseDiff.TrackedArray, λI2::ReverseDiff.TrackedArray,
        ρI::ReverseDiff.TrackedReal, prev::$Tp, grp::Vector{Int}, ng::Int
    )
end

"""
    lap_effects(d::LapData; tyres = true, slopes = false, dev = false, lead = false, tyre_mgmt = false, starts = false,
                age = false, circuits = false)

Lap time (% of the race's median clean lap) = race intercept + race slope·frac
+ driver + car-season + tyre(stint age) + pace noise + incident loss.

- Driver effects `a_comp ~ N(0, σ_comp)` and car-season effects
  `b_mach ~ N(0, σ_mach)`, centred (see the model body); in the likelihood the
  drivers sum to zero and the cars sum to zero within each season (with race
  intercepts only within-season car differences are identified), as in `gap_effects`.
- Race intercepts γ ~ N(μ_γ, 2), with μ_γ learned: each race's mean lap (the
  other terms are centred within the race, see `lap_loglik`). Race slopes
  δ ~ N(μ_δ, τ_δ): the change in lap time from the start to the end of a race
  (fuel burn, track evolution), partially pooled.
- Tyres: β[1]·s + β[2]·s² with s = stint age / 10 laps, in %, one curve per era
  present (`d.eras`: refuelling 1994–2009, or not; β has 2 entries per era).
  With refuelling, fuel burn within a stint follows stint age too, so the
  curve is a within-stint pace change (tyres and fuel), kept out of the driver
  and car effects (#66). With
  `tyres = false` there are no tyre terms (β = 0): a check of whether they move
  the effects at all.
- Career slopes (`slopes = true`, #15 in the race model): a linear trend per
  driver over their age, sl[driver]·agec with agec the lap's age minus the
  driver's mean age in decades, so it is orthogonal to the driver's constant
  effect. Over a long span of seasons a driver's pace isn't constant (Kubica's
  comeback, a young driver's improvement), and a constant effect then misplaces
  them. The slopes are centred across drivers (a common slope is not identified:
  the age–period–cohort problem, see `CareerRows`), sl = τ_slope·(u - mean u),
  u ~ N(0, 1), τ_slope ~ half-N(0, 0.5) in % per decade. Ages are per season
  (see `prepare_laps`), so the slopes fit only between-season change.
- In-season car development (`dev = true`, #14 in the race model): a linear
  trend per car-season over the season, dv[machine]·posc with posc the race's
  position in its season (0 first round, 1 last) minus the car's mean position.
  A trend shared by the whole field is absorbed by the race intercepts, so the
  trends are centred within season: dv = τ_dev·(u - season mean u), u ~ N(0, 1),
  τ_dev ~ half-N(0, 1) in % per season. Without it, within-season car changes
  are attributed to the drivers (their slopes, #12).
- Lead laps (`lead = true`, #66): η·lead, a shared effect of leading the race
  on that lap (in %). It can't separate clean air from pace management, which
  coincide; with the driver and car effects in the model it is the within-driver
  difference between leading and not. η ~ N(0, 1).
- Tyre management (`tyre_mgmt = true`, #66): driver and car-season deviations
  from the shared tyre slope, td[driver]·s_d + tm[machine]·s_m, with the stint
  age s centred on the driver's (s_d) and the car-season's (s_m) mean, so a slope
  doesn't also move the level (as agec for the career slopes). Centred across
  drivers and within season, so they don't absorb the shared slope β[1]: td = τ_td·(u - mean u),
  tm = τ_tm·(u - season mean u), u ~ N(0, 1), τ ~ half-N(0, 0.5) in % per 10
  laps. Without compound data they mix tyre management with compound choice.
- Starts (`starts = true`, #66): lap 1 as its own term (`start_loglik`), with
  its own race intercepts γ1 ~ N(0, 2), the drivers' and cars' pace effects
  plus start effects sd (drivers, centred) and sc (car-seasons, centred within
  season), sd = τ_sd·(u - mean u), sc = τ_sc·(u - season mean u), τ ~ half-N(0, 1),
  a grid-slot curve g[1]·r + g[2]·r² (r = (slot - 1)/10, g ~ N(0, 2)), and its own
  pace + loss noise (σ1, a_π1, a_λ1). Pit-lane starts are left out.
- Population age curve (`age = true`, #12; `AgeCurveBasis` as in the race
  model): a shared curve over the drivers' season ages in one-year bins,
  fage = proj·walk·(τ_age·e_age), e_age ~ N(0, 1), τ_age ~ half-N(0, 0.2) in %; with `age_order = 2` the
  walk is second-order (random steps of the slope, per year), so ages few drivers reach follow the trend, with
  τ_age ~ half-N(0, `AGE_RW2_SD`) (smooth: year-to-year jumps go to the driver effects)
  per year of age. Only its shape is identified: the constant goes into the
  driver effects and the linear part into the race intercepts and career slopes
  (age–period–cohort), so it is projected onto curves with neither. With it, the
  career slopes only explain how a driver's trajectory differs from the common
  one, which keeps a team's improvement from passing for both its drivers'
  steep slopes (McLaren 2023–25, #12). Laps of unknown age get no curve.
- Circuit slopes (`circuits = true`, #14; needs `prepare_laps(…; circuits)`):
  each car-season's slope on each of the race's standardised circuit covariates
  (average lap speed, street score, race temperature), Σ_k cx[machine, k]·x[race, k].
  The race intercepts take what is shared by the whole field, so the slopes are
  centred within season like the development trends: cx[:, k] = τ_cx[k]·(u - season
  mean u), u ~ N(0, 1), τ_cx ~ half-N(0, 0.5) in % per standard deviation of the
  covariate. A covariate that doesn't matter shrinks τ_cx[k] to zero.
- Noise: pace + loss (`paceloss_logpdf`) with one σ, incident probability π
  and mean loss λ: traffic, mistakes and damage are losses, as in the race model.
- Maximum pace and consistency (#113, switched on by `ctx`, a `LapContext`):
  `traffic`, shared effects of the traffic bins, η_tr ~ N(0, 1) in % (with `ctx.tcirc`, #125, the two closest
  dirty-air bins also vary by circuit: τ_tc·(u - mean u), τ_tc ~ half-N(0, `TRAFFIC_CIRC_SD`)); `fpace`, each
  car-season's slope on the field pace, φ = β_fp + τ_fp·(u - season mean u),
  β_fp ~ N(1, 0.5), τ_fp ~ half-N(0, 0.5), and with `short` the field pace on the
  shortfall's logit π and log λ too, κ_fp ~ N(0, 1) (so a wet spell's slow laps aren't
  only losses, #113); `short`, driver and car-season offsets
  on the shortfall's logit π and log λ (four blocks, each τ_sh[k]·(u - mean u),
  τ_sh ~ half-N(0, 0.5)), with the driver and car effects then on the mean pace and
  the clean-lap edge below it by the expected shortfall (see `lap_loglik`).
- Conditions (#116, switched on by `cond`, a `LapConditions`; 2021 on): shared effects
  cv = sd·z_cond, z_cond ~ N(0, 1), with fixed prior sds (`cond_sd`): the compound offsets
  against SOFT (sd 2 % for MEDIUM and HARD, 5 % for INTERMEDIATE and WET), compound stint
  slopes on top of the shared stint curve (sd 1 % per 10 laps), track temperature (lap minus
  race mean; sd 1 % per 10 °C) and rain (sd 2 %); with `short` also wet tyres and rain on
  the shortfall's logit π and log λ (sd 1). With `cond.racedeg` (`racedeg`, #124) each race
  also has its own stint slope around the shared tyre curve, τ_rd·(u - mean u)·s on every lap,
  τ_rd ~ half-N(0, `RACEDEG_SD`): degradation varies more between races (circuit, temperature,
  the nominated window) than between a race's compounds, whose average slopes are about equal
  (2021–2026); the drivers' and car-seasons' tyre-management slopes are deviations around it.
  With `cond.rdcentred` (`racedegc`) the slope multiplies the tyre age minus the race's mean, so it
  tilts the race's pace without moving its level, which the race intercept and the cars' race-walk
  states otherwise had to offset (`full124d`: those mixed poorly). With `cond.wetdev`, car-season and driver
  deviations on wet-tyre laps, wv = τ_wet[k]·(u - group mean u), τ_wet ~ half-N(0, 1) (car-
  seasons centred within season, drivers overall): the car's and driver's limit in the wet
  against the dry (#116 steps 1 and 2, without the works pooling). With `cond.wetpool` the
  car-seasons' are pooled instead (#116 step 1; independent ones mixed badly, τ_wet[car] ESS 3–40,
  driven by cars with ~30 wet laps): a wet walk per works over its seasons on the chassis
  walk's states (`wet_car_walk`), first season N(0, σ0_wet), steps N(0, τ_wws·√gap), centred
  within season, σ0_wet ~ half-N(0, 1), τ_wws ~ half-N(0, 0.5); drivers τ_wetd·(u - mean u).
  Pooling didn't identify them either (probe 2: τ_wws ≈ 2.5 % per season): the large ones are
  car-seasons with a few dozen wet laps in mixed races, where a car's wet laps fall at its own
  stage of the rain, which the lap terms don't see. With `cond.wetcar = false` (`wetdrv`) only
  the drivers' deviations τ_wetd·(u - mean u) are in. With `cond.wetmin > 0` (`wetshr`, #116
  option 2), only the car-seasons in `cond.wetcars` (≥ `WETSHR_MIN` wet-tyre laps) get one,
  τ_wetc·(u - season mean u) with τ_wetc ~ half-N(0, `WETSHR_SD`), and the others 0; drivers as
  with `wetdrv`. A profile of probe 1's likelihood showed why the few-lap ones failed: towards
  a faster wet limit the likelihood falls slowly (the losses absorb it; nothing absorbs laps
  faster than the limit), and with ~30 wet laps it is nearly flat there.
- `raceloss` (#210): each race's own share and size of the laps' losses, logit π_r ~ N(the shared mean, τ_rl[1]) and
  log λ_r ~ N(…, τ_rl[2]), τ_rl ~ half-N(0, 1); the shared mean is a_π and a_λ with the `track` terms.
- `racekappa` (#210): each race's own slopes of the shortfall on the field pace, κπ_r ~ N(κ_fp[1], τ_κr[1]) and
  κλ_r ~ N(κ_fp[2], τ_κr[2]), τ_κr ~ half-N(0, (2, 0.5)).
- `onesize` (#210): the incident term has one size, no share of big ones (a_ρi, δ_λi). With two, the routine size could
  slide to losses of ~1 s in most driver-races, and the big one took the incidents.
"""
@model function lap_effects(
        d::LapData, mach_counts::Vector{Int}, age_basis, tyres::Bool, slopes::Bool, dev::Bool,
        lead::Bool, tyre_mgmt::Bool, starts::Bool, age::Bool, circuits::Bool, track::Bool = false,
        dinc::Bool = false, cw = nothing, works::Bool = false, big::Bool = false,
        rw = nothing, sdrv::Bool = true, dinc1::Bool = false, ctx = LapContext(),
        cond = LapConditions(), wcw = nothing, drv = nothing, xl = nothing, sl_ext = nothing,
        fage_ext = nothing, inc = nothing, dinc_ext = nothing, dr = nothing, raceloss::Bool = false,
        racekappa::Bool = false, onesize::Bool = false
    )
    # `drv`: driver effects given from outside (the joint race + lap model, #128), in place
    # of the sampled a_comp and its spread σ_comp
    drv === nothing && (σ_comp ~ truncated(Normal(0, 2); lower = 0))
    rw === nothing && (σ_mach ~ truncated(Normal(0, 2); lower = 0))   # no car-season residual with the race walk
    σ ~ truncated(Normal(0, 1); lower = 0)
    # centred effects (as `_cdrv`, #28): each driver and car has thousands of laps,
    # so the non-centred form a = σ·z would tie σ to every z (a funnel)
    if drv === nothing
        a_comp ~ IsoNormalVec(0.0, σ_comp, length(d.competitors))
    else
        length(drv) == length(d.competitors) || throw(DimensionMismatch("drv has $(length(drv)) drivers, the laps $(length(d.competitors))"))
        a_comp = drv
    end
    rw === nothing && (b_mach ~ IsoNormalVec(0.0, σ_mach, length(d.machines)))
    μ_γ ~ Normal(0, 2)
    γ ~ IsoNormalVec(μ_γ, 2.0, length(d.races))
    μ_δ ~ Normal(0, 2)
    τ_δ ~ truncated(Normal(0, 2); lower = 0)
    δ ~ IsoNormalVec(μ_δ, τ_δ, length(d.races))
    if tyres
        β ~ StdNormalVec(2length(d.eras))
    else
        β = zeros(2length(d.eras))
    end
    if slopes && sl_ext !== nothing
        sl = sl_ext             # given from outside (the joint model's shared career slopes, #128)
    elseif slopes
        τ_slope ~ truncated(Normal(0, 0.5); lower = 0)
        u_slope ~ StdNormalVec(length(d.competitors))
        sl = career_slopes(τ_slope, u_slope)
    else
        sl = zeros(length(d.competitors))
    end
    if dev
        τ_dev ~ truncated(Normal(0, 1); lower = 0)
        u_dev ~ StdNormalVec(length(d.machines))
        dv = τ_dev .* center_by(u_dev, d.mach_season, mach_counts)
    else
        dv = zeros(length(d.machines))
    end
    if lead
        η ~ StdNormalVec(1)
    else
        η = zeros(1)
    end
    if tyre_mgmt
        τ_td ~ truncated(Normal(0, 0.5); lower = 0)
        u_td ~ StdNormalVec(length(d.competitors))
        τ_tm ~ truncated(Normal(0, 0.5); lower = 0)
        u_tm ~ StdNormalVec(length(d.machines))
        td = career_slopes(τ_td, u_td)                         # τ·(u - mean u)
        tm = τ_tm .* center_by(u_tm, d.mach_season, mach_counts)
    else
        td, tm = zeros(length(d.competitors)), zeros(length(d.machines))
    end
    if starts
        γ1 ~ IsoNormalVec(0.0, 2.0, length(d.races))
        if sdrv             # per-driver start effects (off in #108: barely identified)
            τ_sd ~ truncated(Normal(0, 1); lower = 0)
            u_sd ~ StdNormalVec(length(d.competitors))
        end
        τ_sc ~ truncated(Normal(0, 1); lower = 0)
        u_sc ~ StdNormalVec(length(d.machines))
        g1 ~ IsoNormalVec(0.0, 2.0, 2)
        σ1 ~ truncated(Normal(0, 2); lower = 0)
        a_π1 ~ Normal(-1.5, 1)
        a_λ1 ~ Normal(0, 1)
    end
    if age && fage_ext !== nothing
        fage = fage_ext         # given from outside (the joint model's shared age curve, #128), per d.age_years
    elseif age
        # the second-order walk's scale is the slope's change per year: half-N(0, AGE_RW2_SD) keeps the curve smooth
        rw2 = size(age_basis.walk, 2) == length(d.age_years) - 2
        τ_age ~ truncated(Normal(0, rw2 ? AGE_RW2_SD : 0.2); lower = 0)
        e_age ~ StdNormalVec(size(age_basis.walk, 2))   # n - 1 steps, or n - 2 with the second-order walk (`agerw2`)
        fage = age_curve(τ_age, e_age, age_basis)
    else
        fage = zeros(length(d.age_years))
    end
    nm, nk = length(d.machines), size(d.race_x, 2)
    if circuits
        τ_cx ~ filldist(truncated(Normal(0, 0.5); lower = 0), nk)
        u_cx ~ StdNormalVec(nm * nk)
        # centred within season, covariate by covariate, in one call (each covariate's
        # seasons as their own groups); slicing would put every element on the tape
        ns = length(mach_counts)
        cx = τ_cx[repeat(1:nk; inner = nm)] .*
            center_by(u_cx, reduce(vcat, [d.mach_season .+ (k - 1) * ns for k in 1:nk]), repeat(mach_counts, nk))
    else
        cx = zeros(nm * nk)
    end
    a_π ~ Normal(-1.5, 1)
    a_λ ~ Normal(0, 1)
    nr = length(d.races)
    if track                # walls, mixed and wet races on logit π and log λ (#108, as #81)
        nt = size(d.race_track, 2)
        β_track_π ~ StdNormalVec(nt)
        β_track_λ ~ StdNormalVec(nt)
        mπ, mλ = a_π .+ d.race_track * β_track_π, a_λ .+ d.race_track * β_track_λ
    else                    # the same for every race (a vector, so the likelihood has one form)
        mπ, mλ = a_π .+ zeros(nr), a_λ .+ zeros(nr)
    end
    if raceloss             # each race's own loss share and size, around those (#210): at Monaco nearly every lap is held
        # up, and one effect for all part-wet races had two solutions. Sampled themselves (hundreds of laps tell each).
        τ_rl ~ filldist(truncated(Normal(0, 1); lower = 0), 2)      # their spreads: logit share, log size
        lπ_r ~ FlatVec(nr)
        lλ_r ~ FlatVec(nr)
        Turing.@addlogprob! (; logprior = race_loss_logpdf(lπ_r .- mπ, τ_rl[1]) + race_loss_logpdf(lλ_r .- mλ, τ_rl[2]))
        πr, λr = logistic.(lπ_r), exp.(lλ_r)
    else
        πr, λr = logistic.(mπ), exp.(mλ)
    end
    if dinc                 # per-driver incident proneness, centred (#108, as #101): on the big-loss share
        # with big losses, else on logit π (see lap_loglik)
        τ_dinc ~ truncated(Normal(0, 0.5); lower = 0)
        u_dinc ~ StdNormalVec(length(d.competitors))
        πd = τ_dinc .* (u_dinc .- mean(u_dinc))
    else
        πd = zeros(length(d.competitors))
    end
    a = sum_to_zero(a_comp)
    if rw === nothing
        b = center_by(b_mach, d.mach_season, mach_counts)
        xr = 0 .* a_π .+ zeros(1)            # no race walk: a tracked placeholder, unused
        rwk = RaceWalk()
    else                    # race-level chassis walk (#108)
        rwk = rw.rwk
        # chassis step per race, %; with `dr` a slow drift, its one-off part apart (#210)
        τ_cr ~ truncated(Normal(0, dr === nothing ? 0.5 : 0.2); lower = 0)
        τ_co ~ truncated(Normal(0, 1); lower = 0)             # chassis step across an off-season
        σ0_ch ~ truncated(Normal(0, 2); lower = 0)            # spread of a works' first race
        # The states are sampled directly, with the walk as their prior (as the race model's
        # `_wst`, #102): in the step form each race's well-observed state was a sum of all
        # the steps before it, which held probe 108c at maximum tree depth.
        if rw.W === nothing
            xs_cr ~ FlatVec(length(rwk.prev))
            xs = xs_cr
        else                # `rwrel`: x̃ = x + W·a sampled, the car's drivers' mean added (the driver/car ridge, #116)
            xt_cr ~ FlatVec(length(rwk.prev))
            xs = rw.Ws === nothing ? xt_cr .- rw.W * a : xt_cr .- rw.W * a .- rw.Ws * sl
        end
        δ_own ~ truncated(Normal(0, 1); lower = 0)            # larger off-season steps: ownership, regulations
        δ_reg ~ truncated(Normal(0, 1); lower = 0)
        # (as a prior term: a plain number would count towards the log likelihood, and so LOO)
        sd_cr = race_walk_sd(τ_cr, τ_co, σ0_ch, δ_own, δ_reg, rwk)
        xr = center_by(xs, rwk.race, rwk.counts)
        # with `dr` the walk is conditioned on zero race means, and so taken at the centred states
        Turing.@addlogprob! (; logprior = dr === nothing ? walk_states_logpdf(xs, sd_cr, rwk.prev) : walk_centred_logpdf(xr, sd_cr, rwk))
        # Each race's mean state is absorbed by its intercept, so only the walk prior sets it: a
        # 326-race random walk, too ill-conditioned for a diagonal metric (probe 108d, depth 10).
        # Pinned softly near zero (sd RACE_MEAN_PIN per state); the likelihood doesn't see it.
        # With `dr` the walk doesn't see it either: the pin is then all it has, at the states' own scale.
        Turing.@addlogprob! (; logprior = -sum(abs2, xs .- xr) / (2 * (dr === nothing ? RACE_MEAN_PIN : RACE_MEAN_PIN_DR)^2))
        # No engine walk: beside a works' chassis walk, which takes each season's change, only
        # customer engines told it apart, and its scales went to zero (probe 108f, all chains).
        b = 0 .* a_π .+ zeros(length(d.machines))             # no car-season part: a tracked placeholder
    end
    if cw !== nothing       # chassis and engine walks (#108, as #95): b_mach is then each car-season's residual
        τ_ch ~ truncated(Normal(0, 1); lower = 0)             # step sd per year, %
        σ0_ch ~ truncated(Normal(0, 2); lower = 0)            # spread of a works' first season
        z_ch ~ StdNormalVec(length(cw.chassis.prev))
        τ_en ~ truncated(Normal(0, 1); lower = 0)
        σ0_en ~ truncated(Normal(0, 2); lower = 0)
        z_en ~ StdNormalVec(length(cw.engine.prev))
        δ_own ~ truncated(Normal(0, 1); lower = 0)            # larger steps: ownership, regulations
        δ_reg ~ truncated(Normal(0, 1); lower = 0)            # one for chassis and engine rules (#97)
        xc, xe = car_walk_states((; τ_ch, σ0_ch, z_ch, τ_en, σ0_en, z_en, δ_own, δ_reg), cw)
        b = b .+ walk_offsets(xc, cw.row_ch, xe, cw.row_en)
        if works            # the engine builder's own team (#100)
            β_works ~ Normal(0, 1)
            b = b .+ β_works .* cw.row_works
        end
    end
    if big                  # big incident losses (#108, as the race model's #16)
        a_ρ ~ Normal(log(0.05 / 0.95), 1)                       # share of incidents that are big, ~5%
        δ_λ2 ~ truncated(Normal(log(10), 1); lower = 0)         # λ2 = λ_baseline·e^δ > λ_baseline
        ρ, λ2 = logistic(a_ρ), exp(a_λ + δ_λ2)
    else                    # tracked zeros, so the likelihood has one form (ρ = 0: single loss)
        ρ, λ2 = 0 * a_π, 1 + 0 * a_π
    end
    # #113 terms (see lap_loglik); tracked placeholders when off, so the likelihood has one form
    nc = length(d.competitors)
    if ctx.traffic          # traffic bins, shared, in %
        η_tr ~ StdNormalVec(length(ctx.tnames))
        ηt = η_tr
        if !isempty(ctx.tcirc)      # by circuit (#125): appended, and picked by the last column of tbin
            τ_tc ~ filldist(truncated(Normal(0, TRAFFIC_CIRC_SD); lower = 0), TRAFFIC_CIRC_BINS)
            u_tc ~ StdNormalVec(TRAFFIC_CIRC_BINS * length(ctx.tcirc))
            ηt = wet_join(ηt, traffic_circuit_devs(τ_tc, u_tc, length(ctx.tcirc)))
        end
    else
        ηt = 0 .* a_π .+ zeros(1)
    end
    if ctx.fpace            # car-season slopes on the field pace: the field moves 1:1, cars about it
        β_fp ~ Normal(1, 0.5)
        τ_fp ~ truncated(Normal(0, 0.5); lower = 0)
        u_fp ~ StdNormalVec(nm)
        φ = β_fp .+ τ_fp .* center_by(u_fp, d.mach_season, mach_counts)
        κ_fp ~ StdNormalVec(2)  # the field pace on the shortfall's logit π and log λ (used with `short`)
        if racekappa        # each race its own, around those (#210): wet spells disagree on them, so one pair had two solutions
            τ_κr ~ arraydist([truncated(Normal(0, s); lower = 0) for s in (2.0, 0.5)])   # their spreads: on logit π, on log λ
            κπ_r ~ FlatVec(length(d.races))
            κλ_r ~ FlatVec(length(d.races))
            Turing.@addlogprob! (;
                logprior = race_loss_logpdf(κπ_r .- κ_fp[1], τ_κr[1]) + race_loss_logpdf(κλ_r .- κ_fp[2], τ_κr[2]),
            )
            κ = vcat(κπ_r, κλ_r)
        else
            κ = κ_fp
        end
    else
        φ = 0 .* a_π .+ zeros(1)
        κ = 0 .* a_π .+ zeros(2)
    end
    if ctx.short            # shortfall offsets on logit π and log λ, drivers and car-seasons, centred
        # one vector in four blocks (drivers' π, cars' π, drivers' λ, cars' λ), each centred
        # and with its own scale, in one call (vcat of tracked arrays is ambiguous)
        τ_sh ~ filldist(truncated(Normal(0, 0.5); lower = 0), 4)
        u_sh ~ StdNormalVec(2nc + 2nm)
        bsh = short_blocks(nc, nm)
        sh = τ_sh[bsh] .* center_by(u_sh, bsh, [nc, nm, nc, nm])
    else
        sh = 0 .* a_π .+ zeros(1)
    end
    if cond.on              # shared condition effects (#116): z scaled by fixed prior sds, see cond_names
        z_cond ~ StdNormalVec(length(cond_names(ctx.short)))
        cv = cond_sd(ctx.short) .* z_cond
        if cond.racedeg     # `racedeg` (#124): each race's stint slope around the shared curve, centred over races
            τ_rd ~ truncated(Normal(0, RACEDEG_SD); lower = 0)
            u_rd ~ StdNormalVec(length(d.races))
            cv = wet_join(cv, τ_rd .* (u_rd .- mean(u_rd)))
        end
    else
        cv = 0 .* a_π .+ zeros(1)
    end
    if cond.on && cond.wetdev && cond.wetpool   # the car-seasons' pooled through a wet walk per works (#116 step 1)
        σ0_wet ~ truncated(Normal(0, 1); lower = 0)          # spread of a works' first season, %
        τ_wws ~ truncated(Normal(0, 0.5); lower = 0)         # a works' step from season to season, %
        z_wet ~ StdNormalVec(length(wcw.chassis.prev))
        τ_wetd ~ truncated(Normal(0, 1); lower = 0)          # drivers, centred
        u_wetd ~ StdNormalVec(nc)
        wv = wet_join(wet_car_walk(σ0_wet, τ_wws, z_wet, wcw), τ_wetd .* (u_wetd .- mean(u_wetd)))
    elseif cond.on && cond.wetdev && !cond.wetcar   # drivers' deviations only (`wetdrv`)
        τ_wetd ~ truncated(Normal(0, 1); lower = 0)
        u_wetd ~ StdNormalVec(nc)
        wv = wet_join(0 .* τ_wetd .+ zeros(nm), τ_wetd .* (u_wetd .- mean(u_wetd)))
    elseif cond.on && cond.wetdev && cond.wetmin > 0   # car-seasons with enough wet laps only, spread shrunk (`wetshr`)
        τ_wetc ~ truncated(Normal(0, WETSHR_SD); lower = 0)
        u_wetc ~ StdNormalVec(length(cond.wetcars))
        τ_wetd ~ truncated(Normal(0, 1); lower = 0)
        u_wetd ~ StdNormalVec(nc)
        gw, cw_n = wet_car_groups(d, cond)
        wv = wet_join(wet_scatter(τ_wetc .* center_by(u_wetc, gw, cw_n), cond.wetcars, nm), τ_wetd .* (u_wetd .- mean(u_wetd)))
        if !isempty(cond.wetraces)  # `wetrace`: each wet race's own wet-lap offset, centred over those races (#116)
            τ_wr ~ truncated(Normal(0, 2); lower = 0)
            u_wr ~ StdNormalVec(length(cond.wetraces))
            wv = wet_join(wv, wet_scatter(τ_wr .* (u_wr .- mean(u_wr)), cond.wetraces, length(d.races)))
        end
    elseif cond.on && cond.wetdev   # car-season and driver deviations on wet-tyre laps, centred (#116)
        τ_wet ~ filldist(truncated(Normal(0, 1); lower = 0), 2)
        u_wet ~ StdNormalVec(nm + nc)
        wv = τ_wet[wet_blocks(d)] .* center_by(u_wet, wet_groups(d), wet_counts(d))
    else
        wv = 0 .* a_π .+ zeros(1)
    end
    if dr !== nothing       # one pace per driver and race, sampled itself; the laps see only it (#210, driverraces.jl)
        τ_dr ~ truncated(Normal(0, 0.5); lower = 0)           # a driver's good and bad days, %
        τ_cw ~ truncated(Normal(0, 0.5); lower = 0)           # a car's one-off race form, % (integrated out)
        t_dr ~ FlatVec(length(dr.comp))
        m_dr = driver_race_means(a, sl, fage, cx, xr, dr, d.race_x)
        Turing.@addlogprob! (; logprior = driver_race_logpdf(t_dr .- m_dr, τ_dr, τ_cw, dr))
        xr, rwk = t_dr, dr.cells
        a, sl, fage, cx = 0 .* a_π .+ zeros(nc), zeros(nc), zeros(length(d.age_years)), zeros(nm * nk)
    end
    if inc === nothing      # with the incident term the laps' likelihood is taken last, segment by segment
        @addlogprob! lap_loglik(
            γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ρ, λ2, ηt, φ, sh, κ, cv, wv,
            rwk, ctx, cond, d
        )
    end
    if starts
        sd = sdrv ? career_slopes(τ_sd, u_sd) : 0 .* a_π .+ zeros(length(d.competitors))   # τ·(u - mean u)
        sc = τ_sc .* center_by(u_sc, d.mach_season, mach_counts)
        if dinc1            # lap-1 incident proneness, separate from the green-flag one (#108; off: barely identified)
            τ_dinc1 ~ truncated(Normal(0, 0.5); lower = 0)
            u_dinc1 ~ StdNormalVec(length(d.competitors))
            πd1 = τ_dinc1 .* (u_dinc1 .- mean(u_dinc1))
        else
            πd1 = zeros(length(d.competitors))
        end
        if inc === nothing
            @addlogprob! start_loglik(γ1, a, b, sd, sc, g1, fage, cx, xr, σ1, logistic(a_π1), exp(a_λ1), πd1, rwk, d)
        end
    end
    # last, so the other terms keep their place in the sampler's vector (warm starts, `lap_layout`)
    if xl !== nothing       # every other lap (`alllaps`, the joint model's lap part, #128)
        nt = length(xl.types)
        μ_x ~ IsoNormalVec(0.0, 20.0, nt)                         # each lap type's mean shift, % of the clean lap
        τ_x ~ HalfNormalVec(xl.τ_sd, nt)                          # spread of its groups' shifts
        if xl.centred       # the group shifts themselves, ν_g ~ N(μ_x[t], τ_x[t]) (#172)
            ν_x ~ FlatVec(length(d.group_type))
            Turing.@addlogprob! (;
                logprior = -sum(abs2.((ν_x .- μ_x[xl.gt]) ./ τ_x[xl.gt])) / 2 - sum(xl.ngt .* log.(τ_x)) -
                    length(ν_x) * log(2π) / 2,
            )
            νx = ν_x
        else
            u_x ~ StdNormalVec(length(d.group_type))
            νx = μ_x[xl.gt] .+ τ_x[xl.gt] .* u_x
        end
        # each type's lap noise, as the clean laps' pace + loss: a Gaussian scale and an exponential loss
        # (probability, mean size); in this form an incident's size convolves exactly (#128)
        σ_x ~ HalfNormalVec(5.0, nt)
        a_qx ~ filldist(Normal(-1.5, 1.5), nt)                    # logit of a lap's loss probability
        a_lx ~ filldist(Normal(log(5.0), 1.5), nt)                # log of the mean loss, % of the clean lap
        inc === nothing && @addlogprob!(other_lap_loglik(γ, a, b, xr, νx, σ_x, a_qx, a_lx, xl, d))
    end
    # the race model's incident process (the joint model's lap part, #128): at most one incident per
    # driver-race, on any of its laps, with the lap part's own baseline and sizes; the drivers'
    # offsets are sampled here, or given (`dinc_ext`: the joint model's, shared with the race part)
    if inc !== nothing
        a_πi ~ Normal(-1.5, 1)                                  # logit of a driver-race's incident probability
        a_λi ~ Normal(log(2.0), 1)                              # log mean routine size, % of race time
        if onesize          # equal sizes, so their shares don't matter; 1/2 keeps both log weights finite
            δ_λi, ρI = 0.0, 0 * a_λi + 0.5     # still a function of a_λi: the gradient rules want every share tracked
        else
            a_ρi ~ Normal(log(0.05 / 0.95), 1)                  # share of incidents that are big, ~5%
            δ_λi ~ truncated(Normal(log(10), 1); lower = 0)     # big size = routine·e^δ
            ρI = logistic(a_ρi)
        end
        if dinc_ext === nothing
            τ_inc ~ truncated(Normal(0, 0.5); lower = 0)
            u_inc ~ StdNormalVec(nc)
            oi = τ_inc .* (u_inc .- mean(u_inc))
        else
            length(dinc_ext) == nc || throw(DimensionMismatch("dinc_ext has $(length(dinc_ext)) drivers, the laps $nc"))
            oi = dinc_ext
        end
        # sizes in the laps' units (% of the race's clean lap): % of race time × the race's laps
        λI1 = exp(a_λi) .* inc.laps
        λI2 = exp(a_λi + δ_λi) .* inc.laps
        ng = length(inc.comp)
        so = 0 .* a_πi .+ fill(-Inf, ng)                        # each driver-race's Σ f₁/f₀ over the segments so far
        if starts
            ns = length(d.s_y)
            μs = start_mu(γ1, a, b, sd, sc, g1, fage, cx, xr, rwk, d)
            seg = segment_inc(
                d.s_y .- μs, σ1 .+ zeros(ns), logistic.(a_π1 .+ πd1[d.s_comp]), exp(a_λ1) .+ zeros(ns),
                λI1[d.s_race], λI2[d.s_race], ρI, so, inc.gs, ng
            )
            @addlogprob! seg[ng + 1]
            so = seg[1:ng]
        end
        if xl !== nothing
            seg = segment_inc(
                d.x_y .- other_lap_mu(γ, a, b, xr, νx, xl, d), σ_x[xl.xt], logistic.(a_qx[xl.xt]),
                exp.(a_lx[xl.xt]), λI1[d.x_race], λI2[d.x_race], ρI, so, inc.go, ng
            )
            @addlogprob! seg[ng + 1]
            so = seg[1:ng]
        end
        @addlogprob! lap_loglik_inc(
            γ, δ, a, b, β, sl, dv, η, td, tm, fage, cx, xr, σ, πr, λr, πd, ηt, φ, sh, κ, cv, wv,
            λI1, λI2, ρI, so, logistic.(a_πi .+ oi[inc.comp]), inc, rwk, ctx, cond, d
        )
    end
end

"""
    CarWalks(d::LapData, cars = car_table())

Chassis and engine walk states for the lap model's car-seasons (#108): one row
per machine level of `d`, with its car-season's most common F1DB chassis and
engine (the lap model has no per-row pace scale, so the walks enter as
car-season offsets).
"""
function CarWalks(d::LapData, cars = car_table())
    seas = [d.seasons[s] for s in d.mach_season]
    rows = DataFrame(
        season = seas, round = fill(-1, length(seas)), competitor_id = fill("", length(seas)),
        machine_id = [replace(m, Regex("_$(y)\$") => "") for (m, y) in zip(d.machines, seas)]
    )
    return CarWalks(rows, first(d.seasons), last(d.seasons), cars)
end


function RaceWalk(d::LapData, cars = car_table())
    cw = CarWalks(d, cars)
    works = [first(rsplit(cw.chassis.names[cw.row_ch[m]], " "; limit = 2)) for m in eachindex(d.machines)]
    keys = sort(
        unique(
            vcat(
                [(works[m], r) for (m, r) in zip(d.mach, d.race)],
                [(works[m], r) for (m, r) in zip(d.s_mach, d.s_race)]
            )
        )
    )
    idx = Dict(k => i for (i, k) in enumerate(keys))
    own = Set{Tuple{String, Int}}((String(r.works_id), Int(r.season)) for r in eachrow(cars.ownership))
    regs = cars.regulations.season[cars.regulations.chassis .== 1]
    season(r) = d.seasons[d.race_season[r]]
    n = length(keys)
    prev, fst, bnd, ow, rg = zeros(Int, n), falses(n), zeros(n), zeros(n), zeros(n)
    for (i, (w, r)) in enumerate(keys)
        if i > 1 && keys[i - 1][1] == w
            prev[i] = i - 1
            y0, y = season(keys[i - 1][2]), season(r)
            if y != y0
                bnd[i] = 1.0
                ow[i] = (w, y) in own ? 1.0 : 0.0
                rg[i] = any(x -> y0 < x <= y, regs) ? 1.0 : 0.0
            end
        else
            fst[i] = true
        end
    end
    race = [r for (_, r) in keys]
    return RaceWalk(
        prev, fst, bnd, ow, rg, race, [count(==(r), race) for r in eachindex(d.races)],
        ["$(w) $(d.races[r])" for (w, r) in keys],
        [idx[(works[m], r)] for (m, r) in zip(d.mach, d.race)],
        [idx[(works[m], r)] for (m, r) in zip(d.s_mach, d.s_race)]
    )
end

# Step sd of each race-level chassis state: a works' first race σ0; within a season
# τ_cr per race; across an off-season τ_co·exp(δ_own·own + δ_reg·reg)
const RACE_MEAN_PIN = 0.02
const RACE_MEAN_PIN_DR = 0.1     # where the race means are free of everything else (`walk_centred_logpdf`)

# Log density of walk states x whose state k is N(x[prev[k]], sd[k]) (N(0, sd[k]) at a walk's start).
walk_states_logpdf(x, sd, prev::Vector{Int}) = sum(normlogpdf.(walk_diffs(x, prev) ./ sd)) - sum(log.(sd))

function race_walk_sd(τ_cr, τ_co, σ0, δ_own, δ_reg, rw::RaceWalk)
    f = Float64.(rw.first)
    return f .* σ0 .+ (1 .- f) .* (rw.boundary .* τ_co .* exp.(δ_own .* rw.own .+ δ_reg .* rw.reg) .+ (1 .- rw.boundary) .* τ_cr)
end

lap_mach_counts(d::LapData) = [count(==(k), d.mach_season) for k in eachindex(d.seasons)]
function lap_effects(
        d::LapData; tyres::Bool = true, slopes::Bool = false, dev::Bool = false, lead::Bool = false,
        tyre_mgmt::Bool = false, starts::Bool = false, age::Bool = false, circuits::Bool = false,
        track::Bool = false, dinc::Bool = false, walk::Bool = false, works::Bool = false,
        big::Bool = false, rwalk::Bool = false, sdrv::Bool = true, dinc1::Bool = false,
        cars = walk || rwalk ? car_table() : nothing, ctx = LapContext(), cond = LapConditions(),
        rwrel::Bool = false, rwrels::Bool = false, age_order::Int = 1, drv = nothing, alllaps::Bool = false,
        incident::Bool = false, dinc_ext = nothing, xcentred::Bool = false, xτ_sd::Real = 5.0, driverrace::Bool = false,
        raceloss::Bool = false, racekappa::Bool = false, onesize::Bool = false
    )
    onesize && !incident && throw(ArgumentError("onesize is the incident term's: it needs incident"))
    racekappa && !ctx.fpace && throw(ArgumentError("racekappa needs the field pace (ctx.fpace)"))
    driverrace && !(rwalk && circuits) && throw(ArgumentError("driverrace (one pace per driver and race) needs the race walk and circuits (rwalk, circuits)"))
    rwrel && !rwalk && throw(ArgumentError("rwrel reparametrises the race walk: it needs rwalk"))
    rwrels && !(rwrel && slopes) && throw(ArgumentError("rwrels adds the career slopes to rwrel: it needs rwrel and slopes"))
    (ctx.traffic || ctx.fpace) && size(ctx.tbin, 1) != length(d.y) &&
        throw(ArgumentError("ctx was not built from these laps (LapContext(d, laps; …))"))
    cond.on && length(cond.comp) != length(d.y) &&
        throw(ArgumentError("cond was not built from these laps (LapConditions(d, …))"))
    age && length(d.age_years) < 3 && throw(ArgumentError("the age curve needs ages spanning at least 3 years"))
    circuits && size(d.race_x, 2) == 0 && throw(ArgumentError("circuits = true needs prepare_laps(…; circuits)"))
    track && size(d.race_track, 2) == 0 && throw(ArgumentError("track = true needs prepare_laps(…; circuits)"))
    works && !walk && throw(ArgumentError("works needs the chassis and engine walks (walk = true)"))
    rwalk && (walk || dev) && throw(ArgumentError("rwalk replaces the season walks and the development trends (walk, dev)"))
    dinc1 && !(dinc && starts) && throw(ArgumentError("dinc1 needs dinc and starts"))
    incident && !(ctx.short && !big && !dinc) &&
        throw(ArgumentError("incident (the race model's incident process, #128) needs the shortfall (ctx.short) and replaces big and dinc"))
    dinc_ext !== nothing && !incident && throw(ArgumentError("dinc_ext gives the incident term's driver offsets: it needs incident"))
    pool = cond.on && cond.wetdev && cond.wetpool
    pool && cars === nothing && (cars = car_table())
    basis = age ? AgeCurveBasis(d.age_years, d.age_rows; order = age_order) : nothing
    dr = driverrace ? DriverRaces(d, RaceWalk(d, cars)) : nothing
    return lap_effects(
        d, lap_mach_counts(d), basis, tyres, slopes, dev, lead, tyre_mgmt, starts, age, circuits, track, dinc,
        walk ? CarWalks(d, cars) : nothing, works, big,
        rwalk ? (
                rwk = RaceWalk(d, cars); (;
                    rwk, cw = CarWalks(d, cars), W = rwrel ? walk_driver_shares(d, rwk) : nothing,
                    Ws = rwrels ? walk_driver_shares(d, rwk; age = true) : nothing,
                )
            ) :
            nothing, sdrv, dinc1, ctx, cond,
        pool ? CarWalks(d, cars) : nothing, drv,
        alllaps ? OtherLaps(d, dr !== nothing ? dr.cells : rwalk ? RaceWalk(d, cars) : nothing; centred = xcentred, τ_sd = xτ_sd, bydriver = dr !== nothing) : nothing,
        nothing, nothing,
        incident ? IncidentRows(d; starts, other = alllaps) : nothing, dinc_ext, dr, raceloss, racekappa, onesize
    )
end

"Log density of the races' deviations in loss share or size (`raceloss`, #210): iid N(0, τ)."
race_loss_logpdf(e, τ) = -sum(abs2, e) / (2 * τ^2) - length(e) * (log(τ) + log(2π) / 2)

"""
    OtherLaps(d::LapData, rwk)

What the other laps' likelihood (`other_lap_loglik`, `alllaps`, #128) needs beyond `d`:
- `types`: the lap types present (indices into `LAP_TYPES`);
- `gt`, `xt`: each group's and each lap's index among them;
- `state`: each lap's race-walk state, from a clean lap of the same car in the same race (0
  without the race walk);
- `Wa`, `Wb`, `Wx`: each race's clean-lap shares of its drivers, cars and walk states, for
  the race's mean driver and car term;
- `centred` (#172): the group shifts are sampled as such (`ν_x`), not as `u_x` with ν = μ_x + τ_x·u_x.
  A group's 10–30 laps pin its shift far tighter than the spread τ_x, where the non-centred form ties
  every u to τ (in the #128 fit, τ_x[neutral] moved and took 290 u's along with shifts that hadn't);
- `τ_sd`: the prior scale of the spreads τ_x (half-normal), in % of the clean lap; `ngt`: groups per type;
- `pace` (#210): 1 on laps that show the driver's and car's pace, 0 on neutralised ones. With `bydriver` (one pace per
  driver and race, `DriverRaces`), `state` and `Wx` are of driver-races, and the neutralised types have pace 0: their
  slope on clean-lap pace is −1.4, −2.6 and +3.2 in the data, against 1.0–1.1 for in-laps, out-laps and restarts.
"""
struct OtherLaps
    types::Vector{Int}
    gt::Vector{Int}
    xt::Vector{Int}
    state::Vector{Int}
    Wa::Matrix{Float64}
    Wb::Matrix{Float64}
    Wx::Matrix{Float64}
    centred::Bool
    τ_sd::Float64
    ngt::Vector{Int}
    pace::Vector{Float64}
end
const NO_PACE_TYPES = (:neutral, :inlap_neutral, :outlap_neutral)
function OtherLaps(d::LapData, rwk; centred::Bool = false, τ_sd::Real = 5.0, bydriver::Bool = false)
    isempty(d.x_y) && throw(ArgumentError("alllaps needs prepare_laps(…; alllaps = true)"))
    types = sort(unique(d.group_type))
    ti = Dict(t => i for (i, t) in enumerate(types))
    nr, N = length(d.races), length(d.y)
    Wa, Wb = zeros(nr, length(d.competitors)), zeros(nr, length(d.machines))
    for j in 1:N
        Wa[d.race[j], d.comp[j]] += 1 / d.race_n[d.race[j]]
        Wb[d.race[j], d.mach[j]] += 1 / d.race_n[d.race[j]]
    end
    if rwk === nothing
        state, Wx = zeros(Int, length(d.x_y)), zeros(nr, 0)
    else
        st = Dict{Tuple{Int, Int}, Int}()
        Wx = zeros(nr, length(rwk.prev))
        for j in 1:N
            st[(d.race[j], bydriver ? d.comp[j] : d.mach[j])] = rwk.lap[j]
            Wx[d.race[j], rwk.lap[j]] += 1 / d.race_n[d.race[j]]
        end
        if bydriver         # a driver with no clean lap in a race has a driver-race of their own too
            for j in eachindex(d.s_y)
                get!(st, (d.s_race[j], d.s_comp[j]), rwk.start[j])
            end
        end
        id = bydriver ? d.x_comp : d.x_mach
        miss = [k for k in eachindex(d.x_y) if !haskey(st, (d.x_race[k], id[k]))]
        isempty(miss) || throw(ArgumentError("$(length(miss)) other laps of a $(bydriver ? "driver" : "car") with no clean lap in that race"))
        state = [st[(d.x_race[k], id[k])] for k in eachindex(d.x_y)]
    end
    gt = [ti[t] for t in d.group_type]
    return OtherLaps(
        types, gt, [ti[t] for t in d.x_type], state, Wa, Wb, Wx, centred, Float64(τ_sd),
        [count(==(t), gt) for t in eachindex(types)],
        [bydriver && LAP_TYPES[t] in NO_PACE_TYPES ? 0.0 : 1.0 for t in d.x_type]
    )
end

"""
    other_laps_init(d::LapData, xl::OtherLaps) -> NamedTuple

Starting values for the other laps' terms (`alllaps`, #128), from the laps themselves:
each type's mean shift and its groups' spread, each group's own mean (as `ν_x`, or as `u_x`
relative to its type), and each type's spread of laps around their group's mean.
"""
function other_laps_init(d::LapData, xl::OtherLaps)
    ng, nt = length(d.group_type), length(xl.types)
    gm = [mean(d.x_y[d.x_group .== g]) for g in 1:ng]
    μ_x = [mean(gm[xl.gt .== t]) for t in 1:nt]
    τ_x = [count(==(t), xl.gt) > 1 ? max(std(gm[xl.gt .== t]), 0.5) : 1.0 for t in 1:nt]
    resid = d.x_y .- gm[d.x_group]
    # the Gaussian scale from the middle of each type's residuals (MAD), the loss from what lies above
    σ_x = [
        count(==(t), xl.xt) > 1 ? max(1.4826 * median(abs.(resid[xl.xt .== t] .- median(resid[xl.xt .== t]))), 0.5) : 1.0
            for t in 1:nt
    ]
    a_qx = fill(-1.5, nt)
    a_lx = [
        let r = resid[xl.xt .== t], hi = r[r .> 2σ_x[t]]
            log(isempty(hi) ? 5.0 : max(mean(hi), 1.0))
        end for t in 1:nt
    ]
    shifts = xl.centred ? (; ν_x = gm) : (; u_x = (gm .- μ_x[xl.gt]) ./ τ_x[xl.gt])
    return (; μ_x, τ_x, shifts..., σ_x, a_qx, a_lx)
end

"""
    other_lap_loglik(γ, a, b, xr, ν, σ_x, a_qx, a_lx, xl::OtherLaps, d::LapData)

Log likelihood of the other laps (`alllaps`, #128): lap k of driver c, car m, race r and group g,

    y_k = μ_k + ε + L,  ε ~ N(0, σ_t),  L ~ q_t·Exp(λ_t),
    μ_k = γ_r + ν_g + a_c + b_m + x_s - (the race's clean-lap mean of a + b + x),

with q_t = logistic(a_qx[t]), λ_t = exp(a_lx[t]) (the clean laps' pace + loss form, so an incident's size
convolves exactly), ν_g the group's shift (pooled by lap type t: ν_g ~ N(μ_x[t], τ_x[t]), see `other_shifts`) and x_s the car's race-walk
state at that race. The drivers' and cars' effects are on every lap, as the race model's are on the
whole race time; the race-mean term puts them on the clean laps' centring (each clean lap's terms
enter relative to its race's mean), and the group shifts take the rest.
"""
function other_lap_loglik(γ, a, b, xr, ν, σ_x, a_qx, a_lx, xl::OtherLaps, d::LapData)
    μ = other_lap_mu(γ, a, b, xr, ν, xl, d)
    return sum(paceloss_logpdf.(d.x_y .- μ, σ_x[xl.xt], logistic.(a_qx[xl.xt]), exp.(a_lx[xl.xt])))
end

"The other laps' means μ_k (see `other_lap_loglik`), from the group shifts ν."
function other_lap_mu(γ, a, b, xr, ν, xl::OtherLaps, d::LapData)
    rw = size(xl.Wx, 2) > 0
    hb = xl.Wa * a .+ xl.Wb * b .+ (rw ? xl.Wx * xr : zeros(size(xl.Wa, 1)))
    car = rw ? b[d.x_mach] .+ xr[xl.state] : b[d.x_mach]
    return γ[d.x_race] .+ ν[d.x_group] .+ xl.pace .* (a[d.x_comp] .+ car .- hb[d.x_race])
end
# a fused rule: as tracked arrays, the race means' dense products and the per-lap gathers were
# ~20% of the joint lap part's gradient (#128)
function ChainRulesCore.rrule(::typeof(other_lap_mu), γ, a, b, xr, ν, xl::OtherLaps, d::LapData)
    μ = other_lap_mu(γ, a, b, xr, ν, xl, d)
    rw = size(xl.Wx, 2) > 0
    function pullback(Δ)
        Δv = ChainRulesCore.unthunk(Δ)
        gγ, ga, gb, gxr = zeros(length(γ)), zeros(length(a)), zeros(length(b)), zeros(length(xr))
        gν = zeros(length(ν))
        ghb = zeros(length(γ))
        for k in eachindex(d.x_y)
            w, g, r = Δv[k], d.x_group[k], d.x_race[k]
            gγ[r] += w
            gν[g] += w
            w *= xl.pace[k]
            ghb[r] -= w
            ga[d.x_comp[k]] += w; gb[d.x_mach[k]] += w
            rw && (gxr[xl.state[k]] += w)
        end
        ga .+= xl.Wa' * ghb; gb .+= xl.Wb' * ghb
        rw && (gxr .+= xl.Wx' * ghb)
        return NoTangent(), gγ, ga, gb, gxr, gν, NoTangent(), NoTangent()
    end
    return μ, pullback
end
ReverseDiff.@grad_from_chainrules other_lap_mu(
    γ::ReverseDiff.TrackedArray, a::ReverseDiff.TrackedArray,
    b::ReverseDiff.TrackedArray, xr::ReverseDiff.TrackedArray,
    ν::ReverseDiff.TrackedArray, xl::OtherLaps, d::LapData
)

"""
    fit_laps(d::LapData; n_samples=1000, n_chains=1, checkpoint=nothing, seed=1, ...)

Sample `lap_effects`, starting near the prior centre with race intercepts and
slopes from a per-race least-squares line (jittered per chain). Options as in
`fit_paceloss`, including `checkpoint` (resumable blocks, one chain), and
`tyres`, `slopes`, `dev`, `lead`, `tyre_mgmt`, `starts`, `age` and `circuits` as in `lap_effects`. With
`warm_start = lap_warm_start(...)` (checkpointed fits), NUTS starts from that
metric and step size (`lap_warm_sampler`) and adapts for `n_adapts` iterations.
`δ` is NUTS's target acceptance rate (default 0.8). Lowering it a little enlarges
the adapted step size; on large fits that can keep every chain at the same tree
depth when some would otherwise adapt just past a doubling (#62).
"""
function fit_laps(
        d::LapData; n_samples::Int = 1000, n_chains::Int = 1, ensemble = MCMCSerial(),
        sampler = gap_sampler(), rng = Random.default_rng(), progress::Bool = true,
        progress_log::Union{Nothing, IO} = nothing, log_every::Int = 100,
        checkpoint::Union{Nothing, AbstractString} = nothing, seed::Int = 1,
        warm_start = nothing, n_adapts::Int = 500, tyres::Bool = true, slopes::Bool = false,
        dev::Bool = false, lead::Bool = false, tyre_mgmt::Bool = false, starts::Bool = false,
        age::Bool = false, circuits::Bool = false, track::Bool = false, dinc::Bool = false,
        walk::Bool = false, works::Bool = false, big::Bool = false, rwalk::Bool = false, sdrv::Bool = true,
        dinc1::Bool = false, cars = walk || rwalk ? car_table() : nothing, ctx = LapContext(),
        cond = LapConditions(), rwrel::Bool = false, rwrels::Bool = false, age_order::Int = 1, δ::Real = 0.8,
        alllaps::Bool = false, kwargs...
    )
    checkpoint === nothing || n_chains == 1 || throw(ArgumentError("checkpointed fits run one chain per call"))
    warm_start === nothing || checkpoint !== nothing ||
        throw(ArgumentError("warm_start is implemented for checkpointed fits"))
    model = lap_effects(
        d; tyres, slopes, dev, lead, tyre_mgmt, starts, age, circuits, track, dinc, walk, works, big, rwalk,
        sdrv, dinc1, cars, ctx, cond, rwrel, rwrels, age_order, alllaps
    )
    cw = model.args.cw
    rwm = model.args.rw
    wcw = model.args.wcw
    # per-race line through the laps, as starting values
    γ0, δ0 = zeros(length(d.races)), zeros(length(d.races))
    for r in eachindex(d.races)
        sel = d.race .== r
        f, y = d.fracc[sel], d.y[sel]
        δ0[r] = var(f) > 0 ? cov(f, y) / var(f) : 0.0
        γ0[r] = mean(y)
    end
    # stint terms and pace noise from the residuals of those lines (a large dataset
    # concentrates the posterior: generic starting values put NUTS's initial step
    # size at ~1e-4 and every iteration at maximum tree depth)
    res0 = d.y .- γ0[d.race] .- δ0[d.race] .* d.fracc
    sv = d.stint ./ 10
    X = tyres ? reduce(hcat, [hcat(sv .* (d.era .== e), sv .^ 2 .* (d.era .== e)) for e in eachindex(d.eras)]) :
        zeros(length(sv), 0)
    β0 = tyres ? (X' * X) \ (X' * res0) : Float64[]
    e0 = res0 .- X * β0
    σ0 = 1.4826 * median(abs.(e0 .- median(e0)))
    init_all() = merge(
        (;
            σ_comp = 0.3 + 0.4 * rand(rng), σ_mach = 0.3 + 0.4 * rand(rng),
            σ = σ0 * (0.9 + 0.2 * rand(rng)),
            a_comp = 0.05 .* randn(rng, length(d.competitors)),
            b_mach = 0.05 .* randn(rng, length(d.machines)),
            μ_γ = mean(γ0), γ = γ0 .+ 0.05 .* randn(rng, length(γ0)),
            μ_δ = mean(δ0), τ_δ = std(δ0) * (0.9 + 0.2 * rand(rng)),
            δ = δ0 .+ 0.05 .* randn(rng, length(δ0)),
            a_π = -1.5 + 0.1 * randn(rng), a_λ = 0.1 * randn(rng),
        ),
        tyres ? (; β = β0 .+ 0.01 .* randn(rng, length(β0))) : (;),
        slopes ? (;
                τ_slope = 0.1 + 0.1 * rand(rng),
                u_slope = 0.1 .* randn(rng, length(d.competitors)),
            ) : (;),
        dev ? (; τ_dev = 0.1 + 0.1 * rand(rng), u_dev = 0.1 .* randn(rng, length(d.machines))) : (;),
        lead ? (; η = 0.01 .* randn(rng, 1)) : (;),
        tyre_mgmt ? (;
                τ_td = 0.05 + 0.05 * rand(rng), u_td = 0.1 .* randn(rng, length(d.competitors)),
                τ_tm = 0.05 + 0.05 * rand(rng), u_tm = 0.1 .* randn(rng, length(d.machines)),
            ) : (;),
        starts ? (;
                γ1 = 0.05 .* randn(rng, length(d.races)), τ_sd = 0.1 + 0.1 * rand(rng),
                u_sd = 0.1 .* randn(rng, length(d.competitors)), τ_sc = 0.1 + 0.1 * rand(rng),
                u_sc = 0.1 .* randn(rng, length(d.machines)), g1 = 0.1 .* randn(rng, 2),
                σ1 = (isempty(d.s_y) ? 1.0 : 1.4826 * median(abs.(d.s_y .- median(d.s_y)))) * (0.9 + 0.2 * rand(rng)),
                a_π1 = -1.5 + 0.1 * randn(rng), a_λ1 = 0.1 * randn(rng),
            ) : (;),
        age ? (; τ_age = 0.02 + 0.02 * rand(rng), e_age = 0.1 .* randn(rng, length(d.age_years) - age_order)) : (;),
        circuits ? (;
                τ_cx = 0.05 .+ 0.05 .* rand(rng, size(d.race_x, 2)),
                u_cx = 0.1 .* randn(rng, length(d.machines) * size(d.race_x, 2)),
            ) : (;),
        track ? (;
                β_track_π = 0.1 .* randn(rng, size(d.race_track, 2)),
                β_track_λ = 0.1 .* randn(rng, size(d.race_track, 2)),
            ) : (;),
        dinc ? (; τ_dinc = 0.05 + 0.05 * rand(rng), u_dinc = 0.1 .* randn(rng, length(d.competitors))) : (;),
        walk ? (;
                τ_ch = 0.1 + 0.1 * rand(rng), σ0_ch = 0.3 + 0.4 * rand(rng),
                z_ch = 0.1 .* randn(rng, length(cw.chassis.prev)),
                τ_en = 0.05 + 0.05 * rand(rng), σ0_en = 0.1 + 0.2 * rand(rng),
                z_en = 0.1 .* randn(rng, length(cw.engine.prev)),
                δ_own = 0.1 + 0.1 * rand(rng), δ_reg = 0.1 + 0.1 * rand(rng),
            ) : (;),
        works ? (; β_works = 0.1 * randn(rng)) : (;),
        big ? (; a_ρ = log(0.05 / 0.95) + 0.1 * randn(rng), δ_λ2 = log(10) + 0.1 * randn(rng)) : (;),
        dinc1 ? (;
                τ_dinc1 = 0.05 + 0.05 * rand(rng),
                u_dinc1 = 0.1 .* randn(rng, length(d.competitors)),
            ) : (;),
        rwalk ? (;
                τ_cr = 0.05 + 0.05 * rand(rng), τ_co = 0.2 + 0.2 * rand(rng),
                σ0_ch = 0.3 + 0.4 * rand(rng), δ_own = 0.1 + 0.1 * rand(rng), δ_reg = 0.1 + 0.1 * rand(rng),
                NamedTuple{(rwrel ? :xt_cr : :xs_cr,)}((0.1 .* randn(rng, length(rwm.rwk.prev)),))...,
            ) : (;),
        ctx.traffic ? (; η_tr = 0.05 .* randn(rng, length(ctx.tnames))) : (;),
        isempty(ctx.tcirc) ? (;) : (;
                τ_tc = 0.1 .+ 0.1 .* rand(rng, TRAFFIC_CIRC_BINS),
                u_tc = 0.1 .* randn(rng, TRAFFIC_CIRC_BINS * length(ctx.tcirc)),
            ),
        ctx.fpace ? (;
                β_fp = 1 + 0.05 * randn(rng), τ_fp = 0.05 + 0.05 * rand(rng),
                u_fp = 0.1 .* randn(rng, length(d.machines)), κ_fp = 0.05 .* randn(rng, 2),
            ) : (;),
        ctx.short ? (;
                τ_sh = 0.05 .+ 0.05 .* rand(rng, 4),
                u_sh = 0.1 .* randn(rng, 2length(d.competitors) + 2length(d.machines)),
            ) : (;),
        cond.on ? (; z_cond = 0.01 .* randn(rng, length(cond_names(ctx.short)))) : (;),
        cond.on && cond.racedeg ? (; τ_rd = 0.1 + 0.1 * rand(rng), u_rd = 0.1 .* randn(rng, length(d.races))) : (;),
        cond.on && cond.wetdev && cond.wetpool ?
            (;
                σ0_wet = 0.2 + 0.2 * rand(rng), τ_wws = 0.1 + 0.1 * rand(rng),
                z_wet = 0.1 .* randn(rng, length(wcw.chassis.prev)), τ_wetd = 0.2 + 0.2 * rand(rng),
                u_wetd = 0.1 .* randn(rng, length(d.competitors)),
            ) :
            cond.on && cond.wetdev && !cond.wetcar ?
            (; τ_wetd = 0.2 + 0.2 * rand(rng), u_wetd = 0.1 .* randn(rng, length(d.competitors))) :
            cond.on && cond.wetdev && cond.wetmin > 0 ?
            merge(
                (;
                    τ_wetc = 0.1 + 0.1 * rand(rng), u_wetc = 0.1 .* randn(rng, length(cond.wetcars)),
                    τ_wetd = 0.2 + 0.2 * rand(rng), u_wetd = 0.1 .* randn(rng, length(d.competitors)),
                ),
                isempty(cond.wetraces) ? (;) :
                (; τ_wr = 0.5 + 0.5 * rand(rng), u_wr = 0.1 .* randn(rng, length(cond.wetraces)))
            ) :
            cond.on && cond.wetdev ? (;
                τ_wet = 0.1 .+ 0.1 .* rand(rng, 2),
                u_wet = 0.1 .* randn(rng, length(d.machines) + length(d.competitors)),
            ) : (;)
    )
    # leave out what the model doesn't sample (no residual with the race walk, no driver start effects)
    drop = (rwalk ? (:σ_mach, :b_mach) : ())..., (sdrv ? () : (:τ_sd, :u_sd))...
    init() = InitFromParams(
        merge(
            NamedTuple(k => v for (k, v) in pairs(init_all()) if k ∉ drop),
            alllaps ? other_laps_init(d, model.args.xl) : (;)
        )
    )
    external = warm_start === nothing ? nothing : lap_warm_sampler(warm_start.Minv, warm_start.ϵ; δ)
    checkpoint === nothing ||
        return run_nuts_checkpointed(
        model, init(), checkpoint; n_samples, n_adapts, seed, progress_log, log_every,
        external, δ, kwargs...
    )
    return run_nuts(
        model, [init() for _ in 1:n_chains]; n_samples, n_chains, ensemble, sampler, rng,
        progress, progress_log, log_every, kwargs...
    )
end

# Warm start (#12): the 1996–2019 fit spends most of its warm-up at maximum tree
# depth before the first mass-matrix window (~80 s per iteration on 470k laps).
# Starting from the step size and diagonal metric adapted on a smaller fit
# (2011–2019) skips that phase.

const START_PARAMS = (:γ1, :τ_sd, :u_sd, :τ_sc, :u_sc, :g1, :σ1, :a_π1, :a_λ1)
const OTHER_PARAMS = (:μ_x, :τ_x, :u_x, :ν_x, :σ_x, :a_qx, :a_lx)    # the other laps (`alllaps`, #128; ν_x: `xcentred`, #172)
const INC_PARAMS = (:a_πi, :a_λi, :a_ρi, :δ_λi)                 # the incident term (`incident`, #128)
const INC_DRV_PARAMS = (:τ_inc, :u_inc)                         # its driver offsets, unless given
OTHER_TYPES(d::LapData) = sort(unique(d.group_type))
const AGE_PARAMS = (:τ_age, :e_age)
# Prior scale of the second-order age walk's τ_age (#124): on 2021–2026's ages the basis's largest singular value is
# ~34, so a curve's per-age amplitude is ~τ·34/√27 ≈ 6.5τ, and 0.05 allows ~0.3 %. With half-N(0, 0.2) the data pulled
# τ to ~0.27 (amplitude ~1.7 %) to fit the first-order curve's year-to-year jumps of ~0.4 %, which look like driver
# composition, and the posterior was too stiff to sample (full124f).
const AGE_RW2_SD = 0.05
const CIRCUIT_PARAMS = (:τ_cx, :u_cx)
const TRACK_PARAMS = (:β_track_π, :β_track_λ)
const DINC_PARAMS = (:τ_dinc, :u_dinc)
const WALK_PARAMS = (:τ_ch, :σ0_ch, :z_ch, :τ_en, :σ0_en, :z_en, :δ_own, :δ_reg)
const FPACE_PARAMS = (:β_fp, :τ_fp, :u_fp, :κ_fp)
const SHORT_PARAMS = (:τ_sh, :u_sh)
const COND_PARAMS = (:z_cond,)
const RACEDEG_PARAMS = (:τ_rd, :u_rd)   # each race's stint slope (`racedeg`, #124)
const RACEDEG_SD = 1.0                  # prior scale of their spread over races, % per 10 laps
const WETDEV_PARAMS = (:τ_wet, :u_wet)
const WETPOOL_PARAMS = (:σ0_wet, :τ_wws, :z_wet)     # the pooled car part (`wetwalk`)
const WETDRV_PARAMS = (:τ_wetd, :u_wetd)             # drivers, with `wetwalk`, `wetdrv` or `wetshr`
const WETSHR_PARAMS = (:τ_wetc, :u_wetc)             # car-seasons with enough wet laps (`wetshr`)
const WETRACE_PARAMS = (:τ_wr, :u_wr)                # each wet race's wet-lap offset (`wetrace`)
# block of each shortfall offset (#113): drivers' logit π, car-seasons' logit π, drivers' log λ, car-seasons' log λ
short_blocks(nc, nm) = vcat(fill(1, nc), fill(2, nm), fill(3, nc), fill(4, nm))

"Parameter layout of `lap_effects` in the sampler's (unconstrained) vector: name => (length, level labels or nothing)."
lap_layout(
    d::LapData; tyres::Bool = true, slopes::Bool = false, dev::Bool = false, lead::Bool = false,
    tyre_mgmt::Bool = false, starts::Bool = false, age::Bool = false, circuits::Bool = false,
    track::Bool = false, dinc::Bool = false, walk::Bool = false, works::Bool = false, big::Bool = false,
    rwalk::Bool = false, sdrv::Bool = true, dinc1::Bool = false,
    cw = walk || rwalk ? CarWalks(d) : nothing, rwk = rwalk ? RaceWalk(d) : nothing, ctx = LapContext(),
    cond = LapConditions(), wcw = cond.on && cond.wetdev && cond.wetpool ? CarWalks(d) : nothing, rwrel::Bool = false,
    rwrels::Bool = false, age_order::Int = 1, alllaps::Bool = false, incident::Bool = false, dinc_ext = nothing,
    xcentred::Bool = false
) =
    filter(
    p -> (alllaps || first(p) ∉ OTHER_PARAMS) && first(p) !== (xcentred ? :u_x : :ν_x) && (incident || first(p) ∉ INC_PARAMS) &&
        (incident && dinc_ext === nothing || first(p) ∉ INC_DRV_PARAMS) && (tyres || first(p) !== :β) && (slopes || first(p) ∉ (:τ_slope, :u_slope)) &&
        (dev || first(p) ∉ (:τ_dev, :u_dev)) && (lead || first(p) !== :η) &&
        (tyre_mgmt || first(p) ∉ (:τ_td, :u_td, :τ_tm, :u_tm)) &&
        (starts || first(p) ∉ START_PARAMS) && (age || first(p) ∉ AGE_PARAMS) &&
        (circuits || first(p) ∉ CIRCUIT_PARAMS) && (track || first(p) ∉ TRACK_PARAMS) &&
        (dinc || first(p) ∉ DINC_PARAMS) && (works || first(p) !== :β_works) &&
        (walk || first(p) ∉ (:τ_ch, :z_ch)) && (rwalk || first(p) ∉ (:τ_cr, :τ_co, :xs_cr, :xt_cr)) &&
        (rwrel || first(p) !== :xt_cr) && (!rwrel || first(p) !== :xs_cr) &&
        (walk || rwalk || first(p) ∉ WALK_PARAMS) && (!rwalk || first(p) ∉ (:σ_mach, :b_mach, :τ_en, :σ0_en, :z_en)) &&
        (sdrv || first(p) ∉ (:τ_sd, :u_sd)) &&
        (dinc1 || first(p) ∉ (:τ_dinc1, :u_dinc1)) && (big || first(p) ∉ (:a_ρ, :δ_λ2)) &&
        (ctx.traffic || first(p) !== :η_tr) && (!isempty(ctx.tcirc) || first(p) ∉ (:τ_tc, :u_tc)) &&
        (ctx.fpace || first(p) ∉ FPACE_PARAMS) &&
        (ctx.short || first(p) ∉ SHORT_PARAMS) && (cond.on || first(p) ∉ COND_PARAMS) &&
        (cond.on && cond.wetdev && cond.wetcar && !cond.wetpool && cond.wetmin == 0 || first(p) ∉ WETDEV_PARAMS) &&
        (cond.on && cond.racedeg || first(p) ∉ RACEDEG_PARAMS) &&
        (cond.on && cond.wetdev && cond.wetpool || first(p) ∉ WETPOOL_PARAMS) &&
        (cond.on && cond.wetdev && cond.wetmin > 0 || first(p) ∉ WETSHR_PARAMS) &&
        (cond.on && cond.wetdev && !isempty(cond.wetraces) || first(p) ∉ WETRACE_PARAMS) &&
        (cond.on && cond.wetdev && (cond.wetpool || !cond.wetcar || cond.wetmin > 0) || first(p) ∉ WETDRV_PARAMS),
    [
        :σ_comp => (1, nothing), :σ_mach => (1, nothing), :σ => (1, nothing),
        :a_comp => (length(d.competitors), d.competitors), :b_mach => (length(d.machines), d.machines),
        :μ_γ => (1, nothing), :γ => (length(d.races), d.races), :μ_δ => (1, nothing),
        :τ_δ => (1, nothing), :δ => (length(d.races), d.races),
        :β => (2length(d.eras), [string(e, "_", t) for e in d.eras for t in ("s", "s2")]),
        :τ_slope => (1, nothing), :u_slope => (length(d.competitors), d.competitors),
        :τ_dev => (1, nothing), :u_dev => (length(d.machines), d.machines),
        :η => (1, nothing),
        :τ_td => (1, nothing), :u_td => (length(d.competitors), d.competitors),
        :τ_tm => (1, nothing), :u_tm => (length(d.machines), d.machines),
        :γ1 => (length(d.races), d.races),
        :τ_sd => (1, nothing), :u_sd => (length(d.competitors), d.competitors),
        :τ_sc => (1, nothing), :u_sc => (length(d.machines), d.machines),
        :g1 => (2, nothing), :σ1 => (1, nothing), :a_π1 => (1, nothing), :a_λ1 => (1, nothing),
        # age-curve steps are labelled by the bin they lead to, circuit slopes by
        # covariate and car-season, so warm starts map them across fits
        :τ_age => (1, nothing), :e_age => (
            max(length(d.age_years) - age_order, 0),
            age_order == 1 ? string.(d.age_years[2:end]) : ["mode $k" for k in 1:max(length(d.age_years) - 2, 0)],
        ),
        :τ_cx => (size(d.race_x, 2), string.(d.race_x_names)),
        :u_cx => (
            length(d.machines) * size(d.race_x, 2),
            [string(k, "|", m) for k in d.race_x_names for m in d.machines],
        ),
        :a_π => (1, nothing), :a_λ => (1, nothing),
        :β_track_π => (size(d.race_track, 2), string.(d.race_track_names)),
        :β_track_λ => (size(d.race_track, 2), string.(d.race_track_names)),
        :τ_dinc => (1, nothing), :u_dinc => (length(d.competitors), d.competitors),
        # walk states are labelled "works season", so warm starts map them across fits
        :τ_cr => (1, nothing), :τ_co => (1, nothing),
        :τ_ch => (1, nothing), :σ0_ch => (1, nothing),
        :xs_cr => rwk === nothing ? (0, nothing) : (length(rwk.prev), rwk.names),
        :xt_cr => rwk === nothing ? (0, nothing) : (length(rwk.prev), rwk.names),
        :z_ch => cw === nothing ? (0, nothing) : (length(cw.chassis.prev), cw.chassis.names),
        :τ_en => (1, nothing), :σ0_en => (1, nothing),
        :z_en => cw === nothing ? (0, nothing) : (length(cw.engine.prev), cw.engine.names),
        :δ_own => (1, nothing), :δ_reg => (1, nothing), :β_works => (1, nothing),
        :a_ρ => (1, nothing), :δ_λ2 => (1, nothing),
        # #113 terms, sampled after the big losses and before the lap-1 incident offsets
        :η_tr => (length(ctx.tnames), ctx.tnames),
        :τ_tc => (TRAFFIC_CIRC_BINS, nothing),
        :u_tc => (
            TRAFFIC_CIRC_BINS * length(ctx.tcirc),
            [string(b, "|", c) for b in first(ctx.tnames, isempty(ctx.tcirc) ? 0 : TRAFFIC_CIRC_BINS) for c in ctx.tcirc],
        ),
        :β_fp => (1, nothing), :τ_fp => (1, nothing), :u_fp => (length(d.machines), d.machines),
        :κ_fp => (2, ["π", "λ"]),
        :τ_sh => (4, ["π_drv", "π_car", "λ_drv", "λ_car"]),
        :u_sh => (
            2length(d.competitors) + 2length(d.machines),
            vcat("π|" .* d.competitors, "π|" .* d.machines, "λ|" .* d.competitors, "λ|" .* d.machines),
        ),
        # #116 terms, sampled after the #113 ones
        :z_cond => (length(cond_names(ctx.short)), cond_names(ctx.short)),
        :τ_rd => (1, nothing), :u_rd => (length(d.races), d.races),   # `racedeg` (#124), sampled after z_cond
        :τ_wet => (2, ["car", "drv"]),
        :u_wet => (length(d.machines) + length(d.competitors), vcat(d.machines, d.competitors)),
        :σ0_wet => (1, nothing), :τ_wws => (1, nothing),
        :z_wet => wcw === nothing ? (0, nothing) : (length(wcw.chassis.prev), wcw.chassis.names),
        :τ_wetc => (1, nothing), :u_wetc => (length(cond.wetcars), d.machines[cond.wetcars]),
        :τ_wetd => (1, nothing), :u_wetd => (length(d.competitors), d.competitors),
        :τ_wr => (1, nothing), :u_wr => (length(cond.wetraces), d.races[cond.wetraces]),
        :τ_dinc1 => (1, nothing), :u_dinc1 => (length(d.competitors), d.competitors),
        # the other laps (`alllaps`, #128), last in the model
        :μ_x => (length(OTHER_TYPES(d)), [string(LAP_TYPES[t]) for t in OTHER_TYPES(d)]),
        :τ_x => (length(OTHER_TYPES(d)), [string(LAP_TYPES[t]) for t in OTHER_TYPES(d)]),
        :u_x => (length(d.group_type), d.group_label),
        :ν_x => (length(d.group_type), d.group_label),
        :σ_x => (length(OTHER_TYPES(d)), [string(LAP_TYPES[t]) for t in OTHER_TYPES(d)]),
        :a_qx => (length(OTHER_TYPES(d)), [string(LAP_TYPES[t]) for t in OTHER_TYPES(d)]),
        :a_lx => (length(OTHER_TYPES(d)), [string(LAP_TYPES[t]) for t in OTHER_TYPES(d)]),
        :a_πi => (1, nothing), :a_λi => (1, nothing), :a_ρi => (1, nothing), :δ_λi => (1, nothing),
        :τ_inc => (1, nothing), :u_inc => (length(d.competitors), d.competitors),
    ]
)

# Inverse-metric entries for blocks a warm start's old fit doesn't have (career
# slopes or car development added to a fit without them), on the sampler's scale
# (log τ; standardised u). Kept small: a variance set too large forces a small
# global step size (the first slopes fit warmed up at ~197 s per iteration with
# u_slope at 0.5, #12), while one too small only slows that direction until
# adaptation corrects it.
const LAP_WARM_DEFAULT = Dict(
    :τ_slope => 0.01, :u_slope => 0.01, :τ_dev => 0.01, :u_dev => 0.01, :β => 1.0e-4,
    :η => 1.0e-4, :τ_td => 0.01, :u_td => 0.01, :τ_tm => 0.01, :u_tm => 0.01,
    :γ1 => 0.01, :τ_sd => 0.01, :u_sd => 0.01, :τ_sc => 0.01, :u_sc => 0.01, :g1 => 1.0e-3,
    :σ1 => 1.0e-3, :a_π1 => 0.01, :a_λ1 => 0.01, :τ_age => 0.01, :e_age => 0.01,
    :τ_cx => 0.01, :u_cx => 0.01, :β_track_π => 0.01, :β_track_λ => 0.01,
    :τ_dinc => 0.01, :u_dinc => 0.01, :τ_ch => 0.01, :σ0_ch => 0.01, :z_ch => 0.01,
    :τ_en => 0.01, :σ0_en => 0.01, :z_en => 0.01, :δ_own => 0.01, :δ_reg => 0.01,
    :β_works => 1.0e-3, :τ_dinc1 => 0.01, :u_dinc1 => 0.01, :a_ρ => 0.01, :δ_λ2 => 0.01,
    :τ_cr => 0.01, :τ_co => 0.01, :xs_cr => 0.01, :xt_cr => 0.01, :η_tr => 1.0e-4, :τ_tc => 0.01, :u_tc => 0.01, :β_fp => 1.0e-4,
    :τ_fp => 0.01, :u_fp => 0.01, :κ_fp => 1.0e-3, :τ_sh => 0.01, :u_sh => 0.01,
    :z_cond => 1.0e-3, :τ_wet => 0.01, :u_wet => 0.01,
    :σ0_wet => 0.01, :τ_wws => 0.01, :z_wet => 0.01, :τ_wetd => 0.01, :u_wetd => 0.01,
    :τ_wetc => 0.01, :u_wetc => 0.01,
    :τ_wr => 0.01, :u_wr => 0.01, :τ_rd => 0.01, :u_rd => 0.01
)

"""
    lap_warm_start(state, d_old::LapData, d_new::LapData; tyres_old = true, tyres_new = tyres_old,
                   slopes_old = false, slopes_new = slopes_old, dev_old = false, dev_new = dev_old,
                   lead_old = false, lead_new = lead_old, tyre_mgmt_old = false, tyre_mgmt_new = tyre_mgmt_old,
                   starts_old = false, starts_new = starts_old, age_old = false, age_new = age_old,
                   circuits_old = false, circuits_new = circuits_old, track_old = false, track_new = track_old,
                   dinc_old = false, dinc_new = dinc_old, walk_old = false, walk_new = walk_old,
                   works_old = false, works_new = works_old, big_old = false, big_new = big_old, rwalk_old = false,
                   rwalk_new = rwalk_old, sdrv_old = true, sdrv_new = sdrv_old, dinc1_old = false,
                   dinc1_new = dinc1_old, ctx_old = LapContext(), ctx_new = ctx_old, missing_old = (),
                   cond_old = LapConditions(), cond_new = cond_old) -> (; Minv, ϵ)

Diagonal inverse metric and step size for a fit to `d_new`, from the adapted
NUTS `state` of a fit to `d_old` (`only(Turing.loadstate(chain))`, or its
`lap_adapted` summary). Levels
(drivers, car-seasons, races) present in both keep their adapted variance; new
levels get their group's median. Scalars are scaled by the ratio of lap
counts (posterior variance ∝ 1/data). Adaptation still runs on the new fit;
this only gives it a good start. `tyres_*` and `slopes_*` say whether each fit
has the tyre terms and career slopes (`lap_effects`); a block the old fit
doesn't have starts from `LAP_WARM_DEFAULT`; `missing_old` names blocks its flags would
give it but it predates (e.g. `(:κ_fp,)` for a #113 fit from before that term).
"""
function lap_warm_start(
        state, d_old::LapData, d_new::LapData; tyres_old::Bool = true, tyres_new::Bool = tyres_old,
        slopes_old::Bool = false, slopes_new::Bool = slopes_old,
        dev_old::Bool = false, dev_new::Bool = dev_old, lead_old::Bool = false,
        lead_new::Bool = lead_old, tyre_mgmt_old::Bool = false, tyre_mgmt_new::Bool = tyre_mgmt_old,
        starts_old::Bool = false, starts_new::Bool = starts_old, age_old::Bool = false,
        age_new::Bool = age_old, circuits_old::Bool = false, circuits_new::Bool = circuits_old,
        track_old::Bool = false, track_new::Bool = track_old, dinc_old::Bool = false,
        dinc_new::Bool = dinc_old, walk_old::Bool = false, walk_new::Bool = walk_old,
        works_old::Bool = false, works_new::Bool = works_old, big_old::Bool = false,
        big_new::Bool = big_old, rwalk_old::Bool = false, rwalk_new::Bool = rwalk_old,
        sdrv_old::Bool = true, sdrv_new::Bool = sdrv_old, dinc1_old::Bool = false,
        dinc1_new::Bool = dinc1_old, ctx_old = LapContext(), ctx_new = ctx_old, missing_old = (),
        cond_old = LapConditions(), cond_new = cond_old, rwrel_old::Bool = false, rwrel_new::Bool = rwrel_old,
        age_order_old::Int = 1, age_order_new::Int = age_order_old
    )
    ad = lap_adapted(state)
    Mo = ad.Minv
    lo = lap_layout(
        d_old; tyres = tyres_old, slopes = slopes_old, dev = dev_old, lead = lead_old, tyre_mgmt = tyre_mgmt_old,
        starts = starts_old, age = age_old, circuits = circuits_old, track = track_old, dinc = dinc_old,
        walk = walk_old, works = works_old, big = big_old, rwalk = rwalk_old, sdrv = sdrv_old, dinc1 = dinc1_old,
        ctx = ctx_old, cond = cond_old, rwrel = rwrel_old, age_order = age_order_old
    )
    lo = filter(p -> first(p) ∉ missing_old, lo)
    ln = lap_layout(
        d_new; tyres = tyres_new, slopes = slopes_new, dev = dev_new, lead = lead_new, tyre_mgmt = tyre_mgmt_new,
        starts = starts_new, age = age_new, circuits = circuits_new, track = track_new, dinc = dinc_new,
        walk = walk_new, works = works_new, big = big_new, rwalk = rwalk_new, sdrv = sdrv_new, dinc1 = dinc1_new,
        ctx = ctx_new, cond = cond_new, rwrel = rwrel_new, age_order = age_order_new
    )
    sum(first(last(p)) for p in lo) == length(Mo) || throw(DimensionMismatch("state does not match d_old"))
    scale = length(d_old.y) / length(d_new.y)
    old = Dict{Symbol, Tuple{UnitRange{Int}, Any}}()
    io = 0
    for (name, (no, labels_old)) in lo
        old[name] = ((io + 1):(io + no), labels_old)
        io += no
    end
    Mn = Float64[]
    # the race-walk states x and x̃ = x + W·a (`rwrel`) have about the same scale: either warms the other
    for (a, b) in ((:xt_cr, :xs_cr), (:xs_cr, :xt_cr))
        haskey(old, b) && !haskey(old, a) && (old[a] = old[b])
    end
    for (name, (nn, labels_new)) in ln
        if !haskey(old, name)
            append!(Mn, fill(LAP_WARM_DEFAULT[name], nn))
            continue
        end
        rng, labels_old = old[name]
        block = Mo[rng]
        if labels_old === nothing
            append!(Mn, block .* scale)
        else
            pos = Dict(l => k for (k, l) in enumerate(labels_old))
            med = median(block)
            append!(Mn, [haskey(pos, l) ? block[pos[l]] : med for l in labels_new])
        end
    end
    return (; Minv = Mn, ϵ = ad.ϵ * sqrt(scale))
end

"""
    lap_adapted(state) -> (; Minv, ϵ)

The adapted diagonal inverse metric and step size in a sampler state: Turing's
NUTS state, the `TuringState` wrapping an AdvancedHMC sampler (a fit that was
itself warm-started, see `lap_warm_sampler`), or an already extracted
`(; Minv, ϵ)`.
"""
function lap_adapted(st)
    st isa NamedTuple && haskey(st, :Minv) &&
        return (; Minv = st.Minv isa BlockInvMetric ? st.Minv : Vector{Float64}(st.Minv), ϵ = Float64(st.ϵ))
    s = hasproperty(st, :hamiltonian) || hasproperty(st, :metric) ? st : st.state
    hasproperty(s, :hamiltonian) &&
        return (; Minv = _plain_metric(s.hamiltonian.metric), ϵ = Float64(s.kernel.τ.integrator.ϵ))
    return (; Minv = _plain_metric(s.metric), ϵ = Float64(s.κ.τ.integrator.ϵ))     # AdvancedHMC.HMCState
end
# a diagonal metric as its vector; a block metric (`block_nuts`, #154) as a BlockInvMetric
_plain_metric(m::AdvancedHMC.RankUpdateEuclideanMetric) = block_inv_metric(m)
_plain_metric(m) = Vector{Float64}(m.M⁻¹)

"""
    lap_warm_sampler(Minv, ϵ; δ = 0.8)

NUTS (AdvancedHMC, via `externalsampler`, uncompiled ReverseDiff) starting from
diagonal inverse metric `Minv` and step size `ϵ`, with Stan's windowed
adaptation of both (as Turing's `NUTS`).
"""
lap_warm_sampler(Minv::BlockInvMetric, ϵ::Real; δ::Real = 0.8) = block_nuts(Minv, ϵ; δ)
function lap_warm_sampler(Minv::AbstractVector, ϵ::Real; δ::Real = 0.8)
    metric = AdvancedHMC.DiagEuclideanMetric(Vector{Float64}(Minv))
    integrator = AdvancedHMC.Leapfrog(Float64(ϵ))
    κ = AdvancedHMC.HMCKernel(
        AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(
            integrator,
            AdvancedHMC.GeneralisedNoUTurn()
        )
    )
    adaptor = AdvancedHMC.StanHMCAdaptor(AdvancedHMC.MassMatrixAdaptor(metric), AdvancedHMC.StepSizeAdaptor(δ, integrator))
    return externalsampler(AdvancedHMC.HMCSampler(κ, metric, adaptor); adtype = gap_sampler().adtype)
end
