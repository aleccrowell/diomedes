# Rally covariates for the race model on WRC stages (#82): each stage's surface (reference/wrc/), the crews'
# road positions, stage lengths, and each stage's rally. In the WRC data a "race" of `GapData` is one stage.

const WRC_REF_DIR = joinpath(dirname(@__DIR__), "reference", "wrc")

"""
    wrc_surface_table(dir = reference/wrc) -> Dict{Tuple{String,String},Tuple{String,Bool}}

`(event_id, stage code) => (surface, winter)` for every stage of a split rally (`stage_surfaces.csv`), and
`(event_id, "") => (surface, winter)` for each round (`surfaces.csv`; see reference/wrc/README.md).
Surfaces are "gravel", "tarmac" or "snow"; `winter` marks Monte Carlo's snow and ice on tarmac.
"""
function wrc_surface_table(dir::AbstractString = WRC_REF_DIR)
    rd(f) = CSV.read(joinpath(dir, f), DataFrame; stringtype = String, types = Dict(:event_id => String))
    out = Dict{Tuple{String,String},Tuple{String,Bool}}()
    for r in eachrow(rd("surfaces.csv"))
        out[(r.event_id, "")] = (r.surface, r.winter)
    end
    for r in eachrow(rd("stage_surfaces.csv"))
        out[(r.event_id, r.stage)] = (r.surface, false)
    end
    return out
end

# each race (stage) of `g`: its first row in g.rows (event id, stage code, length, …)
function race_first_rows(g::GapData)
    first_row = Dict{String,Int}()
    for (i, k) in enumerate(g.rows.race_key)
        haskey(first_row, k) || (first_row[k] = i)
    end
    return [first_row[k] for k in g.races]
end

"""
    wrc_stage_surfaces(g::GapData; table = wrc_surface_table()) -> (surface::Vector{String}, winter::Vector{Bool})

Each stage's surface and winter flag. A stage of a split rally takes its own row; any other stage its round's.
"""
function wrc_stage_surfaces(g::GapData; table = wrc_surface_table())
    fr = race_first_rows(g)
    surf, wint = String[], Bool[]
    for i in fr
        ev, st = g.rows.event_id[i], g.rows.stage_id[i]
        s, w = haskey(table, (ev, st)) ? table[(ev, st)] : get(table, (ev, ""), ("", false))
        s == "mixed" && throw(ArgumentError("$ev $st: a split rally's stage without its own surface"))
        isempty(s) && throw(ArgumentError("event $ev is not in reference/wrc/surfaces.csv"))
        push!(surf, s); push!(wint, w)
    end
    return surf, wint
end

"""
    wrc_surface_circuits(g::GapData; table = wrc_surface_table()) -> RaceCircuits

The stages' surface covariates in the form of the race model's circuit covariates (#81), so the existing
terms read them: `x` (car-season surface slopes, `circ`) and `track` (surface on the incident probability and
loss size, `track`) are indicators of tarmac, snow and winter (Monte Carlo's snow and ice on tarmac), against
gravel. `x` is standardised across stages, as the circuit covariates are.
"""
function wrc_surface_circuits(g::GapData; table = wrc_surface_table())
    surf, wint = wrc_stage_surfaces(g; table)
    raw = hcat(Float64.(surf .== "tarmac"), Float64.(surf .== "snow"), Float64.(wint))
    sd = std(raw; dims = 1)
    x = (raw .- mean(raw; dims = 1)) ./ ifelse.(sd .> 0, sd, 1.0)
    return RaceCircuits(x, raw, [:tarmac, :snow, :winter], copy(raw), [:tarmac, :snow, :winter])
end
RaceCircuits(::GapData, rc::RaceCircuits) = rc      # already built (WRC surfaces)

"Each stage's length in km (`stage_km` of its rows), for the duration covariate (`km`)."
function wrc_stage_km(g::GapData)
    km = [g.rows.stage_km[i] for i in race_first_rows(g)]
    any(ismissing, km) && throw(ArgumentError("stages without a length (stage_km)"))
    return Float64.(km)
end

"Each stage's rally (index into the sorted event ids) and the number of rallies, for nested intercepts (`rgam`)."
function wrc_stage_rallies(g::GapData)
    evs = [g.rows.event_id[i] for i in race_first_rows(g)]
    ids = sort(unique(evs))
    pos = Dict(e => k for (k, e) in enumerate(ids))
    return [pos[e] for e in evs], length(ids)
end

"""
    DriverSurfRows(g::GapData, rc::RaceCircuits)

Per-row data for drivers' surface slopes (`surf`, #82), rows in GapData order (timed, then lapped): each row's
driver and its stage's surface covariates (`rc.x`) minus their mean over that driver's rows. Centred per
driver, as the car-season slopes are per car-season (`CircuitRows`), so a slope measures how the driver's
pace changes between surfaces, orthogonal to the driver's level.
"""
struct DriverSurfRows
    comp::Vector{Int}
    xd::Matrix{Float64}
end
function DriverSurfRows(g::GapData, rc::RaceCircuits)
    races, comp = vcat(g.t_race, g.c_race), vcat(g.t_comp, g.c_comp)
    X = rc.x[races, :]
    s, n = zeros(length(g.competitors), size(X, 2)), zeros(length(g.competitors))
    for i in eachindex(comp)
        s[comp[i], :] .+= X[i, :]; n[comp[i]] += 1
    end
    return DriverSurfRows(comp, X .- (s ./ max.(n, 1))[comp, :])
end

"Drivers' surface slopes τ_dx[k]·(u - mean u), stacked by covariate (`[(k - 1)·n_drivers + d]`)."
# One tracked indexing and center_by, as circuit_slopes: a `reduce(vcat, …)` of the blocks gave ReverseDiff a
# Vector{TrackedReal}, so the fused rule of driver_surface_offsets didn't match and every row was traced.
function driver_surface_slopes(τ_dx, u_dx, nd::Int)
    K = length(τ_dx)
    blocks = repeat(1:K; inner = nd)
    return τ_dx[blocks] .* center_by(u_dx, blocks, fill(nd, K))
end

"Per-row driver surface term Σ_k dx[k, driver]·xd[row, k] (one pass with a hand-written gradient, `_row_offsets`)."
driver_surface_offsets(dx, dr::DriverSurfRows) = _row_offsets(dx, (; idx = dr.comp, x = dr.xd))

"""
    RoadRows(g::GapData, rc::RaceCircuits)

Per-row road position (`road`, #82), rows in GapData order: z = log(the crew's place in the day's start list),
centred within the stage so the stage intercept keeps its meaning, and each row's surface column (1 gravel,
2 tarmac, 3 snow; Monte Carlo counts as tarmac) for a road-position slope per surface. A row without a
start-list place gets z = 0.
"""
struct RoadRows
    z::Vector{Float64}
    surf::Vector{Int}
end
function RoadRows(g::GapData, rc::RaceCircuits)
    df = g.rows
    order = vcat(findall(==(:timed), df.kind), findall(!=(:timed), df.kind))      # GapData row order
    races = vcat(g.t_race, g.c_race)
    lz = [ismissing(df.road_order[i]) ? NaN : log(Float64(df.road_order[i])) for i in order]
    zc = zeros(length(lz))
    for r in unique(races)
        idx = findall(j -> races[j] == r && !isnan(lz[j]), eachindex(races))
        isempty(idx) && continue
        m = mean(lz[idx])
        zc[idx] .= lz[idx] .- m
    end
    s = [rc.track[r, 1] > 0 ? 2 : rc.track[r, 2] > 0 ? 3 : 1 for r in races]
    return RoadRows(zc, s)
end

"""
    wrc_surface_effects(chain, g::GapData, rc::RaceCircuits) -> DataFrame

Drivers' and car-seasons' surface slopes (`surf`, #82) from a fitted chain: each one's pace on tarmac, on snow,
and in Monte Carlo's winter conditions (on top of tarmac), against its own pace on gravel, in % of stage time
(negative = relatively faster there). Driver slopes are centred across drivers and car slopes within season,
so each is relative to the field. The model samples slopes per standardised covariate; they are divided by
the indicator's sd here, to give the effect of the surface itself. `n_obs` counts the rows on that surface.
"""
function wrc_surface_effects(chain, g::GapData, rc::RaceCircuits)
    sd = vec(std(rc.x_raw; dims = 1))
    nc, nm, K = length(g.competitors), length(g.machines), size(rc.x, 2)
    sc = season_counts(g)
    D = stack([driver_surface_slopes(t, u, nc) for (t, u) in zip(vec(chain[:τ_dx]), vec(chain[:u_dx]))]; dims = 1)
    C = stack([circuit_slopes(t, u, g, sc) for (t, u) in zip(vec(chain[:τ_cx]), vec(chain[:u_cx]))]; dims = 1)
    races, comps, machs = vcat(g.t_race, g.c_race), vcat(g.t_comp, g.c_comp), vcat(g.t_mach, g.c_mach)
    names = Dict(zip(g.rows.competitor_id, g.rows.competitor_name))
    out = DataFrame()
    for k in 1:K
        on = rc.x_raw[races, k] .> 0
        for (kind, M, n, labels, idx) in (("driver", D, nc, g.competitors, comps), ("car", C, nm, g.machines, machs))
            v = M[:, ((k - 1) * n + 1):(k * n)] ./ sd[k]
            cnt = zeros(Int, n)
            for i in idx[on]
                cnt[i] += 1
            end
            append!(out, DataFrame(kind = kind, label = labels,
                                   name = kind == "driver" ? [names[c] for c in labels] : labels,
                                   surface = String(rc.x_names[k]), mean = vec(mean(v; dims = 1)), sd = vec(std(v; dims = 1)),
                                   q05 = [quantile(c, 0.05) for c in eachcol(v)], q95 = [quantile(c, 0.95) for c in eachcol(v)],
                                   n_obs = cnt))
        end
    end
    return out
end

"""
    wrc_road_effects(chain) -> DataFrame

Road position (`road`, #82): the slope per surface in % of stage time per unit log start place, and what it
implies for the 10th car on the road against the 1st (`per_10x`, slope × log 10; negative = later starters
faster, as on gravel the first cars sweep the loose surface).
"""
function wrc_road_effects(chain)
    B = stack(vec(chain[:β_road]); dims = 1)
    return DataFrame(surface = ["gravel", "tarmac", "snow"], mean = vec(mean(B; dims = 1)), sd = vec(std(B; dims = 1)),
                     q05 = [quantile(c, 0.05) for c in eachcol(B)], q95 = [quantile(c, 0.95) for c in eachcol(B)],
                     per_10x = vec(mean(B; dims = 1)) .* log(10))
end
