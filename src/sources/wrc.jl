"""
    WRCTiming(; championship="World Rally Championship", series="wrc", ...)

Stage times from the timing API behind wrc.com (hosted by Red Bull). It is
undocumented; the endpoints follow OpenWRC (github.com/jixy2012/OpenWRC) and
rallydatajunkie.com's notes on the WRC live timing API.

Coverage: WRC 2018 onwards and the European Rally Championship 2022 onwards
(`WRCTiming(championship = "European Rally Championship", series = "erc")`).

Each completed special stage is one `stage_id`. `machine_id` is the vehicle model
as typed by the organisers, normalised (`normalise_model`: "i20 Coupé  WRC " →
"I20 COUPE WRC"); `class` is the entry group (Rally1, Rally2, ...). The cleaner
identifiers are `manufacturer` (e.g. "Toyota") and `entrant` (works team or
privateer), so a machine grouping such as manufacturer × class × season can be
built with `prepare_gaps(...; machine_key)`. Stage times
exclude penalties. Only stages with status "Completed" are included; cancelled
and interrupted stages (which get notional times) are skipped.

Besides the schema's columns, rally rows carry (#82): `time_source` (the stage time's source: "Default" for a
driven time; "Assessed", "Rally2" and "Notional" for times the organisers assigned, e.g. a restart penalty),
`stage_km` and `stage_type` ("SpecialStage", "PowerStage", "SuperSpecialStage",
"HeadToHeadSuperSpecialStage"), `leg` (the day, from 1) and `road_order` (the crew's place in that day's start
list, missing if the start list doesn't have it).

`competitor_id` is the person, not the API's driver id: the API issued every driver a new id for 2026, and a few have
several in earlier seasons, so ids are mapped to each person's earliest one (`wrc_person_ids`, #201). A season that
shares almost no drivers with the season before gives a warning: its ids aren't in the table yet.

About 300 requests per season (plus one per rally day for the start lists); responses are cached.
"""
Base.@kwdef struct WRCTiming <: DataSource
    championship::String = "World Rally Championship"
    series::String = "wrc"
    base_url::String = "https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api"
    cache_dir::String = joinpath(default_cache_dir(), "wrc")
    refresh::Bool = false
    limiter::RateLimiter = RateLimiter(0.5)
    person_ids::Dict{String, String} = wrc_person_ids()     # empty: the API's own driver ids
end

wrc_json(src::WRCTiming, path; refresh = src.refresh) =
    cached_json(
    src.base_url * path; cache_dir = src.cache_dir, limiter = src.limiter,
    refresh
)

function fetch_results(src::WRCTiming, seasons::AbstractVector{<:Integer})
    # The season list and calendar change, so always re-fetch them; events that
    # have not finished yet are re-fetched too (see `wrc_event`).
    all_seasons = wrc_json(src, "/seasons.json"; refresh = true)
    out = empty_results()
    for year in seasons
        idx = findfirst(s -> s.name == src.championship && s.year == year, all_seasons)
        idx === nothing && (@warn "no $(src.championship) season $year in WRC timing API"; continue)
        detail = wrc_json(
            src, "/season-detail.json?seasonId=$(all_seasons[idx].seasonId)";
            refresh = true
        )
        for rnd in sort(collect(detail.seasonRounds); by = r -> r.order)
            finish = Date(rnd.event.finishDate[1:10])
            finish > today() && continue  # not started or still running: no final times
            live = finish >= today() - Day(2)  # recently finished: results may be amended
            append!(out, wrc_event(src, year, rnd.order, rnd.eventId; refresh = src.refresh || live); cols = :union)
        end
    end
    warn_new_ids(out)
    return validate_results(out)
end

"""
    wrc_person_ids(path = reference/wrc/driver_ids.csv) -> Dict{String, String}

The timing API's driver ids that belong to a person with an earlier id => that id (#201; built by
`scripts/wrc/build_driver_ids.py`).
"""
function wrc_person_ids(path = joinpath(dirname(@__DIR__), "..", "reference", "wrc", "driver_ids.csv"))
    t = CSV.read(path, DataFrame; types = Dict(:driver_id => String, :person_id => String))
    return Dict(t.driver_id .=> t.person_id)
end

# Warn when fewer than a fifth of a season's drivers raced the season before (a normal season: about half)
function warn_new_ids(df::AbstractDataFrame)
    for y in sort(unique(df.season))
        now, before = (Set(df.competitor_id[df.season .== s]) for s in (y, y - 1))
        (isempty(before) || length(now) < 20) && continue
        n = length(intersect(now, before))
        n < length(now) / 5 && @warn "only $n of $(length(now)) drivers of $y have an id from $(y - 1): new API ids?"
    end
    return nothing
end

function wrc_event(src::WRCTiming, season, round, event_id; refresh = src.refresh)
    api(path) = wrc_json(src, path; refresh)
    ev = api("/events/$event_id.json")
    rally = ev.rallies[something(findfirst(r -> r.isMain, ev.rallies), 1)]
    itin = api("/events/$event_id/itineraries/$(rally.itineraryId).json")
    entries = api("/events/$event_id/rallies/$(rally.rallyId)/entries.json")
    by_entry = Dict(e.entryId => e for e in entries)
    person = src.person_ids

    rows = empty_results()
    rows.time_source = Union{Missing, String}[]
    rows.stage_km = Union{Missing, Float64}[]
    rows.stage_type = Union{Missing, String}[]
    rows.leg = Int[]
    rows.road_order = Union{Missing, Int}[]
    starts = Dict{Int, Dict{Int, Int}}()      # leg order => entryId => place in that day's start list
    for leg in itin.itineraryLegs
        sl = get(leg, :startListId, nothing)
        sl === nothing && continue
        items = api("/events/$event_id/startLists/$sl.json")
        items isa AbstractDict || continue          # a day without a start list: the API answers with an empty body (Rally Sweden 2018, Sunday)
        starts[leg.order] = Dict(i.entryId => i.order for i in get(items, :startListItems, []))
    end
    for leg in itin.itineraryLegs, section in leg.itinerarySections, stage in section.stages
        stage.status == "Completed" || continue
        times = api(
            "/events/$event_id/stages/$(stage.stageId)/stagetimes.json" *
                "?rallyId=$(rally.rallyId)"
        )
        for t in times
            e = get(by_entry, t.entryId, nothing)
            e === nothing && continue
            push!(
                rows, (
                    series = src.series,
                    season,
                    round,
                    event_id = string(event_id),
                    event_name = String(ev.name),
                    event_date = maybedate(get(ev, :startDate, nothing)),
                    stage_id = String(stage.code),
                    competitor_id = get(person, string(e.driverId), string(e.driverId)),
                    competitor_name = String(e.driver.fullName),
                    competitor_birth = missing,
                    codriver_id = maybestring(get(e, :codriverId, nothing)),
                    machine_id = normalise_model(something(maybestring(get(e, :vehicleModel, nothing)), "unknown")),
                    class = e.group === nothing ? missing : String(e.group.name),
                    manufacturer = named(get(e, :manufacturer, nothing)),
                    entrant = named(get(e, :entrant, nothing)),
                    time_ms = t.status == "Completed" ? maybefloat(t.elapsedDurationMs) : missing,
                    suspended_ms = missing,
                    own_time_ms = missing,
                    grid = missing,
                    position = t.status == "Completed" ? maybeint(t.position) : missing,
                    laps = missing,
                    status = String(t.status),
                    classified = t.status == "Completed",
                    time_source = maybestring(get(t, :source, nothing)),
                    stage_km = maybefloat(get(stage, :distance, nothing)),
                    stage_type = maybestring(get(stage, :stageType, nothing)),
                    leg = leg.order,
                    road_order = get(get(starts, leg.order, Dict{Int, Int}()), t.entryId, missing),
                )
            )
        end
    end
    return rows
end

"""
    normalise_model(s)

Canonical form of a free-text vehicle model: accents stripped, upper case, runs
of spaces collapsed, and "RALLY 1" written "RALLY1".
"""
function normalise_model(s::AbstractString)
    t = uppercase(Unicode.normalize(String(s); stripmark = true))
    t = replace(strip(t), r"\s+" => " ")
    return replace(t, r"\bRALLY (\d)\b" => s"RALLY\1")
end

named(x) = x === nothing || get(x, :name, nothing) === nothing ? missing : String(strip(x.name))

# Entry class -> tier, with predecessor class names mapped to their successors:
# WRC cars (to 2021) -> Rally1, R5 (to 2019) -> Rally2. Three events (Japan 2022,
# México and Estonia 2023) give the FIA group RC1/RC2 instead; every such entry's
# event class there is Rally1/Rally2 (#195).
const WRC_TIERS = Dict(
    "Rally1" => "Rally1", "WRC" => "Rally1", "RC1" => "Rally1",
    "Rally2" => "Rally2", "R5" => "Rally2", "RC2" => "Rally2"
)

"Tier of a WRC entry class (`missing` outside the top two tiers; see `wrc_top_tiers`)."
wrc_tier(class) = ismissing(class) ? missing : get(WRC_TIERS, class, missing)

"""
    wrc_top_tiers(results) -> DataFrame

The rows of WRC results in the top two tiers: Rally1 (WRC cars before 2022)
and Rally2 (R5 before 2020). WRC-class cars entered after Rally1 replaced them
(2022 on) are dropped: they are old cars, not a tier of their own. Warns about
an event left with no rows, which means its class names aren't recognised (#195).
"""
function wrc_top_tiers(df::AbstractDataFrame)
    keep = [!ismissing(wrc_tier(r.class)) && !(r.class == "WRC" && r.season >= 2022) for r in eachrow(df)]
    if hasproperty(df, :event_id)
        for id in setdiff(unique(df.event_id), unique(df.event_id[keep]))
            ev = df[df.event_id .== id, :]
            @warn "WRC event $id ($(first(ev.season))) has no rows in the top two tiers" classes = unique(ev.class)
        end
    end
    return df[keep, :]
end

"Machine grouping for WRC fits: manufacturer × tier × season (e.g. \"Toyota Rally1_2024\")."
wrc_machine_key(r) = string(coalesce(r.manufacturer, "unknown"), " ", coalesce(wrc_tier(r.class), "other"), "_", r.season)
