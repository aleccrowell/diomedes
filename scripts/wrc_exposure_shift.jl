# Why did WRC effects move between two fits? Each driver's and car-season's shift, regressed on what it was
# exposed to (#155): a shift that follows exposure is the new model correcting confounding (an effect that had
# been carrying what its stages shared), not instability.
#
#   julia --project scripts/wrc_exposure_shift.jl <old effects prefix> <new effects prefix> [min_stages=100] [new model]
#
# With the new fit's model name (run from the directory whose output/ holds its chains), drivers also get
# `dinc`: their posterior-mean loss-proneness offset (logit of the loss probability), a new term rather than
# an exposure, which takes up time losses the old fit counted as slow pace.
#
# The prefixes are paths without `_competitor_effects.csv` / `_machine_effects.csv` (tables of
# `gap_fit.jl … combine`). The old fit is taken to be the 2018–2025 WRC fit on every completed time; the new one
# a 2018–2026 fit on driven times without super specials (#82). Exposure, per driver and car-season, over the
# new data's rows unless noted:
# - tarmac, snow, winter: share of stage times on that surface (Monte Carlo counts as tarmac and winter);
# - road: mean log start place, centred within the stage (positive = usually later on the road);
# - y2026: share of stage times in 2026 (in the new fit only);
# - dropped: share of the old fit's stage times that the new data leaves out (assigned times, super specials).
# Only drivers and car-seasons with at least `min_stages` stage times in both fits are used.
using Diomedes, CSV, DataFrames, Statistics, Printf, LinearAlgebra

include("gap_data.jl")
old_prefix, new_prefix = ARGS[1], ARGS[2]
minn = parse(Int, get(ARGS, 3, "100"))

_, g = gap_data("wrc2018-2026")
rc = Diomedes.wrc_surface_circuits(g)
rr = Diomedes.RoadRows(g, rc)
races, comps, machs = vcat(g.t_race, g.c_race), vcat(g.t_comp, g.c_comp), vcat(g.t_mach, g.c_mach)
season = g.race_season[races]
order = vcat(findall(==(:timed), g.rows.kind), findall(!=(:timed), g.rows.kind))
hasplace = .!ismissing.(g.rows.road_order[order])

# the old fit's rows: every completed time in the top two tiers, 2018–2025, flagged if the new data drops them
g_old = prepare_gaps(wrc_top_tiers(fetch_results(WRCTiming(), 2018:2025)); machine_key = wrc_machine_key)
ot = g_old.rows[g_old.rows.kind .== :timed, :]
dropped_row = [
    coalesce(r.time_source, "Default") != "Default" ||
        coalesce(r.stage_type, "") in ("SuperSpecialStage", "HeadToHeadSuperSpecialStage") for r in eachrow(ot)
]

function exposure(ids, idx, old_ids)
    X = zeros(length(ids), 6)
    for (j, _) in enumerate(ids)
        k = idx .== j
        X[j, 1] = mean(rc.track[races[k], 1])                       # tarmac (incl. Monte Carlo)
        X[j, 2] = mean(rc.track[races[k], 2])                       # snow
        X[j, 3] = mean(rc.track[races[k], 3])                       # winter (Monte Carlo)
        kp = k .& hasplace
        X[j, 4] = any(kp) ? mean(rr.z[kp]) : 0.0                    # road position
        X[j, 5] = mean(season[k] .== 2026)                          # 2026
        ko = old_ids .== ids[j]
        X[j, 6] = any(ko) ? mean(dropped_row[ko]) : 0.0             # dropped from the old fit's rows
    end
    return X
end
NAMES = ["tarmac", "snow", "winter", "road", "y2026", "dropped"]
new_model = get(ARGS, 4, "")
dinc = nothing
function mean_incident_offsets(model, nd)      # posterior mean over every 10th draw
    chain = gap_chains("wrc2018-2026", model)
    pn = Diomedes.model_param_names(model_spec(model))
    ni, nch = size(chain[:σ_comp])
    acc, n = zeros(nd), 0
    for c in 1:nch, i in 1:10:ni
        acc .+= Diomedes.driver_incident_offsets(Diomedes.draw(chain, pn, i, c)); n += 1
    end
    return acc ./ n
end
isempty(new_model) || (dinc = mean_incident_offsets(new_model, length(g.competitors)))

function report(kind, old, new, X, ids)
    o = Dict(string(r.label) => r for r in eachrow(old))
    keep = [
        i for (i, id) in enumerate(ids) if haskey(o, id) && o[id].n_obs >= minn &&
            new.n_obs[findfirst(==(id), string.(new.label))] >= minn
    ]
    nl = Dict(string(r.label) => r for r in eachrow(new))
    shift = [nl[ids[i]].mean - o[ids[i]].mean for i in keep]
    sd_new = [nl[ids[i]].sd for i in keep]
    Z = X[keep, :]
    @printf("\n== %s: %d in both fits with ≥ %d stage times\n", kind, length(keep), minn)
    @printf(
        "shift (new − old): sd %.3f, mean |shift| %.3f; mean |shift| / new posterior sd %.2f\n",
        std(shift), mean(abs.(shift .- mean(shift))), mean(abs.(shift .- mean(shift)) ./ sd_new)
    )
    for (k, n) in enumerate(NAMES)
        std(Z[:, k]) > 0 || continue
        @printf("  r(shift, %-8s) %+.2f   (exposure mean %.3f, sd %.3f)\n", n, cor(shift, Z[:, k]), mean(Z[:, k]), std(Z[:, k]))
    end
    use = [k for k in axes(Z, 2) if std(Z[:, k]) > 0]
    S = (Z[:, use] .- mean(Z[:, use]; dims = 1)) ./ std(Z[:, use]; dims = 1)
    A = hcat(ones(length(shift)), S)
    β = A \ shift
    fitted = A * β
    r2 = 1 - sum(abs2, shift .- fitted) / sum(abs2, shift .- mean(shift))
    @printf("  regression on all exposures (per 1 sd): R² %.2f\n", r2)
    for (j, k) in enumerate(use)
        @printf("    %-8s %+.3f\n", NAMES[k], β[j + 1])
    end
    names = Dict(string(r.label) => (hasproperty(old, :name) ? r.name : string(r.label)) for r in eachrow(old))
    println("  largest movers (shift relative to the mean shift; exposure; fitted):")
    for i in sortperm(abs.(shift .- mean(shift)); rev = true)[1:min(12, end)]
        @printf(
            "    %-28s %+.2f  [%s]  fitted %+.2f\n", names[ids[keep[i]]], shift[i] - mean(shift),
            join([@sprintf("%s %.2f", NAMES[k], Z[i, k]) for k in use], ", "), fitted[i] - mean(shift)
        )
    end
    return (; shift, Z, r2)
end

oc = CSV.read(old_prefix * "_competitor_effects.csv", DataFrame; types = Dict(:label => String))
nc = CSV.read(new_prefix * "_competitor_effects.csv", DataFrame; types = Dict(:label => String))
om = CSV.read(old_prefix * "_machine_effects.csv", DataFrame; types = Dict(:label => String))
nm = CSV.read(new_prefix * "_machine_effects.csv", DataFrame; types = Dict(:label => String))
old_comp_ids = g_old.competitors[g_old.t_comp]
old_mach_ids = g_old.machines[g_old.t_mach]
Xd = exposure(string.(g.competitors), comps, string.(old_comp_ids))
report("drivers", oc, nc, Xd, string.(g.competitors))
if dinc !== nothing
    push!(NAMES, "dinc")
    report("drivers, with the new loss-proneness offsets", oc, nc, hcat(Xd, dinc), string.(g.competitors))
    pop!(NAMES)
end
report("car-seasons", om, nm, exposure(string.(g.machines), machs, string.(old_mach_ids)), string.(g.machines))
