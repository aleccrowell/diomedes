# The joint race + lap model (#128): one driver ability shared by the race model
# (`paceloss_effects`) and the lap model (`lap_effects`), with model-specific deviations.
#
#     a_race = a,      a_lap = a + δ_lap   (`dev = :lap`, the default),
#
# - **a:** for every driver in either dataset, a ~ N(0, σ_a) (centred), in race units (% of race
#   time, average-season).
# - **Deviations:** only for drivers in both, δ_lap ~ N(0, τ_l): a driver's shared ability is their
#   race-part effect, and the lap part measures its own departure from it. A driver in one dataset
#   only has that model's effect equal to the shared one.
# - **Why one deviation:** with one for each part (`dev = :both`, a_race = a + δ_race, #128's first
#   fit) a driver in both had three terms for two effects; only δ_race - δ_lap is pinned by the data,
#   so a was a compromise between the race and lap effects weighted by τ_r against τ_l, a prior choice
#   rather than a measurement. Anchoring a to the race part (the long history, as the shared slopes and
#   age curve already are) gives it one meaning.
# - **One scale:** the lap part uses every lap (`prepare_laps(…; alllaps = true)`), with driver
#   and car effects on every lap, as the race model's apply to the whole race time. Both effects
#   are then a share of total time, so no scale factor links them (#128).
# - **No race counted twice:** a finishing gap is the sum of a driver's laps, so the two datasets
#   must not cover the same races. The joint fit uses the race model on the seasons before the
#   lap data (e.g. 1950–2020 against 2021–2026), and the shared ability links drivers across the
#   boundary.
# - **Everything else** in each model stays, so cars, walks and conditions adjust to the pooled
#   drivers. Both submodels are the usual models with their drivers given from outside
#   (`ext.drivers`, `drv`), and their parameters carry the prefixes `race.` and `lap.`.

"""
    JointDrivers(g::GapData, d::LapData)

Every driver in either dataset (`ids`: the race data's, then the lap data's not in it), with
the selection matrices from those to each dataset's drivers (`Sr`, `Sl`), and from the drivers
in both to each dataset's (`Pr`, `Pl`). `both` lists the drivers in both, as indices into `ids`.
"""
struct JointDrivers
    ids::Vector{String}
    race_idx::Vector{Int}       # each race driver's index in ids
    lap_idx::Vector{Int}        # each lap driver's index in ids
    both::Vector{Int}           # indices in ids of the drivers in both
    Sr::Matrix{Float64}         # n_race × n_ids
    Sl::Matrix{Float64}         # n_lap × n_ids
    Pr::Matrix{Float64}         # n_race × n_both
    Pl::Matrix{Float64}         # n_lap × n_both
end
function JointDrivers(g::GapData, d::LapData)
    ids = vcat(g.competitors, filter(c -> c ∉ Set(g.competitors), d.competitors))
    pos = Dict(c => i for (i, c) in enumerate(ids))
    ri, li = [pos[c] for c in g.competitors], [pos[c] for c in d.competitors]
    both = sort(intersect(ri, li))
    sel(idx, n) = (
        S = zeros(length(idx), n); for (r, i) in enumerate(idx)
            S[r, i] = 1.0
        end; S
    )
    Sr, Sl = sel(ri, length(ids)), sel(li, length(ids))
    return JointDrivers(ids, ri, li, both, Sr, Sl, Sr[:, both], Sl[:, both])
end
Base.show(io::IO, jd::JointDrivers) = print(
    io, "JointDrivers($(length(jd.ids)) drivers: $(length(jd.race_idx)) race, ",
    "$(length(jd.lap_idx)) lap, $(length(jd.both)) in both)"
)

"""
    joint_ages(rm, lm, jd::JointDrivers) -> (rm, lm, lapage)

The two submodels with their drivers' ages centred on one reference age per driver, for the
shared career slopes (#128).
- **Reference:** each driver's mean age, weighted by races, over their race results and their
  lap seasons.
- **Why:** each model alone centres on its own data (the race model on the driver's race
  results, the lap model on their laps), and a shared slope with two centres would give the
  level two meanings.
- **`lapage`:** each lap age bin as an index into the race model's age bins, so the lap part
  uses the race part's age curve.

Both models must have the age curve and career slopes on.
"""
function joint_ages(rm, lm, jd::JointDrivers)
    g, d = rm.args.g, lm.args.d
    cr = rm.args.career_rows
    (cr !== nothing && cr.slopes && rm.args.age_basis !== nothing) ||
        throw(ArgumentError("the joint model's race part needs the age curve and career slopes (age, slopes)"))
    (lm.args.slopes && lm.args.age) || throw(ArgumentError("the joint model's lap part needs the age curve and career slopes (age, slopes)"))
    rows = cr.rows
    n = length(jd.ids)
    s, w = zeros(n), zeros(n)
    yrs = [Float64(g.age_years[b]) for b in rows.bin]
    for k in eachindex(rows.comp)            # race results: one per race
        rows.known[k] > 0 || continue
        i = jd.race_idx[rows.comp[k]]
        s[i] += yrs[k]; w[i] += 1
    end
    nraces = zeros(length(d.competitors))    # lap seasons: weighted by the driver's races with laps
    for (c, r) in unique(zip(d.comp, d.race))
        nraces[c] += 1
    end
    for c in eachindex(d.competitors)
        isnan(d.comp_age[c]) && continue
        i = jd.lap_idx[c]
        s[i] += nraces[c] * d.comp_age[c]; w[i] += nraces[c]
    end
    ref = s ./ max.(w, 1)
    agec_r = [rows.known[k] * (yrs[k] - ref[jd.race_idx[rows.comp[k]]]) / 10 for k in eachindex(rows.comp)]
    rm2 = paceloss_effects(
        values(
            merge(
                rm.args, (;
                    career_rows = (;
                        rows = CareerRows(rows.bin, rows.known, rows.comp, agec_r),
                        slopes = cr.slopes,
                    ),
                )
            )
        )...
    )
    # the lap model's agec is (season age - its own centre) / 10: moved to the shared centre where the age is known
    agec_l = [d.abin[j] > 0 ? d.agec[j] + (d.comp_age[d.comp[j]] - ref[jd.lap_idx[d.comp[j]]]) / 10 : 0.0 for j in eachindex(d.y)]
    dl = @set(d.agec = agec_l)
    lm2 = lap_effects(values(merge(lm.args, (; d = dl, dr = lm.args.dr === nothing ? nothing : with_ages(lm.args.dr, dl))))...)
    pos = Dict(y => k for (k, y) in enumerate(g.age_years))
    miss = filter(y -> !haskey(pos, y), d.age_years)
    isempty(miss) || throw(ArgumentError("lap ages outside the race data's age bins: $(join(miss, ", "))"))
    return rm2, lm2, [pos[y] for y in d.age_years]
end

# the submodels with their driver terms given: rebuilt from the stored arguments (a DynamicPPL
# Model can't be updated in place)
race_given(rm, a, fage, sl, oi = nothing) =
    paceloss_effects(
    values(
        merge(
            rm.args, (;
                ext = merge(
                    rm.args.ext, (; drivers = a, fage, slopes = sl),
                    oi === nothing ? (;) : (; dinc_off = oi)
                ),
            )
        )
    )...
)
lap_given(lm, a, sl, fage, oi = nothing) =
    lap_effects(
    values(
        merge(
            lm.args, (; drv = a, sl_ext = sl, fage_ext = fage),
            oi === nothing ? (;) : (; dinc_ext = oi)
        )
    )...
)

# whether the two parts share the drivers' incident offsets: the race part with `dinc`, the lap
# part with the race model's incident process (`lap_effects(…; incident = true)`); one without
# the other would leave the term defined differently in the two parts (#128)
function joint_incident(rm, lm)
    r, l = rm.args.ext.dinc, lm.args.inc !== nothing
    r == l || throw(
        ArgumentError(
            "the joint model shares the incident offsets: the race part needs dinc and the lap part " *
                "incident = true, or neither (race dinc = $r, lap incident = $l)"
        )
    )
    return r
end

"""
    joint_effects(rm, lm, jd::JointDrivers; dev = :lap)

The joint model (see the file header). `rm` is a race model from `paceloss_effects(g; …)` and
`lm` a lap model from `lap_effects(d; …)`, each built as for its own fit, on seasons that
don't overlap, both with the age curve and career slopes on.

Shared:
- **The driver's level**: a driver's race-part effect, with a lap deviation for drivers in both
  (`dev = :lap`; `dev = :both` also gives the race part one, see the file header). Priors:
  σ_a ~ half-N(0, 2s), with s the race data's gap scale (as the race model's σ_comp);
  τ_l (and τ_r) ~ half-N(0, 0.5).
- **The career slope**, one per driver, on a common age centre (`joint_ages`); prior as the race
  model's.
- **The age curve**, on the race data's age bins; prior as the race model's.
- **The drivers' incident offsets** on logit π (race `dinc`, lap `incident`): one per driver,
  τ_inc·(u - mean u) as the race model's; each part keeps its own baseline and sizes.

Their own versions of these terms are replaced by the shared ones.

`dev = :scaled` (#210) also gives the lap part a pace scale: see `joint_scaled_model`.
"""
function joint_effects(rm, lm, jd::JointDrivers; dev::Symbol = :lap)
    dev in (:lap, :both, :scaled) || throw(ArgumentError("dev must be :scaled (a scale and a deviation for the lap part), :lap (a deviation only) or :both"))
    rm2, lm2, lapage = joint_ages(rm, lm, jd)
    if dev === :scaled
        rm.args.pace_scale || throw(ArgumentError("dev = :scaled continues the race part's pace scale: it needs pace_scale"))
        jd.race_idx == 1:length(jd.race_idx) || throw(ArgumentError("the race part's drivers must come first in jd.ids"))
        return joint_scaled_model(rm2, lm2, jd, lapage, joint_incident(rm2, lm2))
    end
    return joint_model(rm2, lm2, jd, lapage, joint_incident(rm2, lm2), dev)
end

@model function joint_model(rm, lm, jd::JointDrivers, lapage::Vector{Int}, incident::Bool = false, dev::Symbol = :lap)
    nb = length(jd.both)
    ps = rm.args.ps
    σ_a ~ truncated(Normal(0, 2ps.s); lower = 0)
    # centred, as the lap model's drivers (#28): non-centred, a = σ·z ties σ to every well-measured z
    # (a funnel), and the joint smoke runs diverged on every iteration (#128). σ_a is pinned by every
    # driver, so the few-result drivers don't funnel it the other way.
    a ~ IsoNormalVec(0.0, σ_a, length(jd.ids))
    if dev === :both        # a deviation in each part (see the file header)
        τ_r ~ truncated(Normal(0, 0.5); lower = 0)
        δ_r ~ IsoNormalVec(0.0, τ_r, nb)
    end
    τ_l ~ truncated(Normal(0, 0.5); lower = 0)
    δ_l ~ IsoNormalVec(0.0, τ_l, nb)
    # shared age curve (the race data's bins) and career slopes (one per driver, centred across them)
    τ_age ~ truncated(Normal(0, 0.2ps.s); lower = 0)
    e_age ~ StdNormalVec(length(rm.args.g.age_years) - 1)
    fage = age_curve(τ_age, e_age, rm.args.age_basis)
    τ_slope ~ truncated(Normal(0, 0.5ps.s); lower = 0)
    u_slope ~ StdNormalVec(length(jd.ids))
    sl = career_slopes(τ_slope, u_slope)
    if incident             # shared incident offsets, centred across every driver (as the race model's dinc)
        τ_inc ~ truncated(Normal(0, 0.5); lower = 0)
        u_inc ~ StdNormalVec(length(jd.ids))
        oi = τ_inc .* (u_inc .- mean(u_inc))
        oir, oil = jd.Sr * oi, jd.Sl * oi
    else
        oir, oil = nothing, nothing
    end
    a_race = dev === :both ? jd.Sr * a .+ jd.Pr * δ_r : jd.Sr * a
    a_lap = jd.Sl * a .+ jd.Pl * δ_l
    race ~ to_submodel(race_given(rm, a_race, fage, jd.Sr * sl, oir))
    lap ~ to_submodel(lap_given(lm, a_lap, jd.Sl * sl, fage[lapage], oil))
    return (; a, a_race, a_lap, fage, sl, oir, oil)
end

"The prior sd of the lap part's log pace scale about the race part's last season (`joint_scaled_model`)."
const LAP_SCALE_SD = 0.5

"""
    joint_scaled_model(rm, lm, jd, lapage, incident)

The joint model with the lap part on its own pace scale (#210). In the race part a driver's ability a is multiplied by the
season's pace scale κ, whose mean over the seasons is 1: 3.1 in 1950, 0.47 in 2020. a is in average-season units, not in
% of a 2021 race, so the lap part needs a scale too; without one the spread of the same drivers' effects more than
doubled from 2020 to 2021.

    race part:  κ_season·(a + age + slope)
    lap part:   κ_L·(a + age + slope) + δ,   κ_L = κ_last·exp(l_κ),   l_κ ~ N(0, LAP_SCALE_SD)

- **κ_last** is the race part's last season; lap % needn't spread as finishing gaps do, so κ_L is only centred there.
- **δ ~ N(0, τ_l)** for drivers in both parts, as in `dev = :lap`, in lap %.
- **Sampled:** `a` for the race part's drivers and `a_l`, each lap driver's whole effect κ_L·a + δ, which the laps pin. For
  a driver only in the laps a = a_l/κ_L, so a_l ~ N(0, κ_L·σ_a). That way κ_L doesn't stretch every lap driver's effect.
  `joint_drivers` gives a, δ and κ_L from a draw.
- τ_slope and τ_inc have twice the prior scale of `joint_model`: their posteriors were 1.7 and 2.3 prior sds out.
"""
@model function joint_scaled_model(rm, lm, jd::JointDrivers, lapage::Vector{Int}, incident::Bool = false)
    nr, nl = length(jd.race_idx), length(jd.lap_idx)
    ps = rm.args.ps
    σ_a ~ truncated(Normal(0, 2ps.s); lower = 0)
    a ~ IsoNormalVec(0.0, σ_a, nr)
    τ_l ~ truncated(Normal(0, 0.5); lower = 0)
    a_l ~ FlatVec(nl)
    l_κ ~ Normal(0, LAP_SCALE_SD)
    τ_age ~ truncated(Normal(0, 0.2ps.s); lower = 0)
    e_age ~ StdNormalVec(length(rm.args.g.age_years) - 1)
    fage = age_curve(τ_age, e_age, rm.args.age_basis)
    τ_slope ~ truncated(Normal(0, ps.s); lower = 0)
    u_slope ~ StdNormalVec(length(jd.ids))
    sl = career_slopes(τ_slope, u_slope)
    if incident
        τ_inc ~ truncated(Normal(0, 1); lower = 0)
        u_inc ~ StdNormalVec(length(jd.ids))
        oi = τ_inc .* (u_inc .- mean(u_inc))
        oir, oil = jd.Sr * oi, jd.Sl * oi
    else
        oir, oil = nothing, nothing
    end
    race ~ to_submodel(race_given(rm, a, fage, jd.Sr * sl, oir))
    κL = race * exp(l_κ)
    both = Float64.(jd.lap_idx .<= nr)
    sd = both .* τ_l .+ (1 .- both) .* (κL * σ_a)
    @addlogprob! (; logprior = sum(normlogpdf.((a_l .- κL .* (jd.Sl[:, 1:nr] * a)) ./ sd)) - sum(log.(sd)))
    lap ~ to_submodel(lap_given(lm, a_l, κL .* (jd.Sl * sl), κL .* fage[lapage], oil))
    return (; a, a_l, κL, fage, sl, oir, oil)
end

"""
    joint_drivers(θ, jd::JointDrivers) -> (; a, a_lap, δ, κL)

From a draw of a joint model (`draw_params`): every driver's shared ability `a` (in `jd.ids`' order), the lap drivers'
effects `a_lap`, the deviations `δ` of those in both parts (`jd.both`'s order) and the lap part's pace scale. Without a
scale (`dev = :lap`) κL is 1.
"""
function joint_drivers(θ, jd::JointDrivers)
    haskey(θ, :a_l) || return (; θ.a, a_lap = jd.Sl * θ.a .+ jd.Pl * θ.δ_l, δ = θ.δ_l, κL = 1.0)
    race = NamedTuple(Symbol(string(k)[6:end]) => v for (k, v) in pairs(θ) if startswith(string(k), "race."))
    κL = season_pace_scale(race)[end] * exp(θ.l_κ)
    nr = length(jd.race_idx)
    a = vcat(θ.a, zeros(length(jd.ids) - nr))
    for (k, i) in enumerate(jd.lap_idx)
        i > nr && (a[i] = θ.a_l[k] / κL)
    end
    lap = Dict(i => θ.a_l[k] for (k, i) in enumerate(jd.lap_idx))
    return (; a, a_lap = θ.a_l, δ = [lap[i] - κL * a[i] for i in jd.both], κL)
end

# a chain's draw `i` as a NamedTuple of its parameters (vectors as vectors)
function draw_params(chain, i::Int = 0, c::Int = 1)
    ps = Turing.FlexiChains.parameters(chain)
    i == 0 && (i = size(chain[first(ps)], 1))        # the last draw (a joint chain has no plain σ)
    return NamedTuple(Symbol(string(vn)) => chain[vn][i, c] for vn in ps)
end

"""
    joint_init(race_draw, lap_draw, jd::JointDrivers)

Starting values for `joint_effects` from a race draw and a lap draw (NamedTuples of each
model's parameters: a fit's draw via `draw_params`, or `paceloss_init_values`).
- **Race drivers:** the race drivers' effects become their shared ability, with `σ_a` the race
  σ_comp.
- **Lap-only drivers:** their lap effect.
- **Drivers in both:** the lap deviation makes a + δ_lap the lap draw's own effect, with τ_l
  its spread.
- **Age curve and career slopes:** from the race draw, with lap-only drivers' slopes at 0.
- **Incident offsets** (`incident = true`): from the race draw's dinc, lap-only drivers at 0; the
  lap part's own incident baseline and sizes from the race draw's (the same process), and the lap
  draw's big-loss and dinc terms dropped (the incident term replaces them).
"""
joint_init(race_draw::NamedTuple, lap_draw::NamedTuple, jd::JointDrivers; incident::Bool = false, dev::Symbol = :lap) =
    InitFromParams(joint_init_values(race_draw, lap_draw, jd; incident, dev))
"The values behind `joint_init`, as a nested NamedTuple."
function joint_init_values(
        race_draw::NamedTuple, lap_draw::NamedTuple, jd::JointDrivers; incident::Bool = false,
        dev::Symbol = :lap
    )
    σ_a = race_draw.σ_comp
    ar = σ_a .* (race_draw.z_comp .- mean(race_draw.z_comp))
    al = lap_draw.a_comp .- mean(lap_draw.a_comp)
    a = zeros(length(jd.ids))
    a[jd.lap_idx] .= al
    a[jd.race_idx] .= ar
    lap_of = Dict(i => r for (r, i) in enumerate(jd.lap_idx))
    dl = [al[lap_of[i]] - a[i] for i in jd.both]
    τ_l = isempty(dl) || length(dl) < 2 ? 0.1 : max(std(dl), 0.02)
    shared = (:σ_comp, :z_comp, :a_comp, :τ_slope, :u_slope, :τ_age, :e_age, (incident ? (:τ_dinc, :u_dinc) : ())...)
    race = NamedTuple(k => v for (k, v) in pairs(race_draw) if k ∉ shared)
    lap = NamedTuple(k => v for (k, v) in pairs(lap_draw) if k ∉ shared && !(incident && k in (:a_ρ, :δ_λ2)))
    if incident             # the lap part's incident baseline and sizes start at the race draw's
        lap = merge(lap, (; a_πi = race_draw.a_π, a_λi = race_draw.a_λ, a_ρi = race_draw.a_ρ, δ_λi = race_draw.δ_λ2))
    end
    # the age curve from the race draw; each driver's slope from the race draw, 0 for lap-only drivers
    u = zeros(length(jd.ids))
    u[jd.race_idx] .= race_draw.u_slope .- mean(race_draw.u_slope)
    base = (;
        σ_a, a, (dev === :both ? (; τ_r = 0.1, δ_r = zeros(length(jd.both))) : (;))..., τ_l, δ_l = dl,
        τ_age = race_draw.τ_age, e_age = race_draw.e_age, τ_slope = race_draw.τ_slope, u_slope = u,
    )
    if incident
        ui = zeros(length(jd.ids))
        ui[jd.race_idx] .= race_draw.u_dinc .- mean(race_draw.u_dinc)
        base = merge(base, (; τ_inc = race_draw.τ_dinc, u_inc = ui))
    end
    return (; base..., race, lap)
end

"""
    joint_restart_values(draw::NamedTuple, jd::JointDrivers) -> NamedTuple

Starting values for a `dev = :lap` joint model from a draw of a `dev = :both` one (`draw_params`
of its chain: flat keys, the submodels' as `race.x` and `lap.x`). Each driver in both keeps both
effects: a ← a + δ_race (their race effect) and δ_lap ← δ_lap - δ_race; τ_race and δ_race are dropped.
"""
function joint_restart_values(draw::NamedTuple, jd::JointDrivers)
    a = copy(draw.a)
    a[jd.both] .+= draw.δ_r
    top, race, lap = Pair{Symbol, Any}[], Pair{Symbol, Any}[], Pair{Symbol, Any}[]
    for (k, v) in pairs(draw)
        n = string(k)
        if startswith(n, "race.")
            push!(race, Symbol(n[6:end]) => v)
        elseif startswith(n, "lap.")
            push!(lap, Symbol(n[5:end]) => v)
        elseif k ∉ (:τ_r, :δ_r, :a, :δ_l)
            push!(top, k => v)
        end
    end
    return (; top..., a, δ_l = draw.δ_l .- draw.δ_r, race = (; race...), lap = (; lap...))
end

"""
    joint_resume_values(draw::NamedTuple; lap = (;)) -> NamedTuple

Starting values for a joint model from a draw of one with the same parametrisation (`draw_params` of its
chain: flat keys, the submodels' as `race.x` and `lap.x`), regrouped. The other laps' terms
(`OTHER_PARAMS`) are dropped from the lap part and `lap`'s entries merged in (e.g. `other_laps_init` on
re-typed laps, #170).
"""
function joint_resume_values(draw::NamedTuple; lap::NamedTuple = (;))
    top, race, lp = Pair{Symbol, Any}[], Pair{Symbol, Any}[], Pair{Symbol, Any}[]
    for (k, v) in pairs(draw)
        n = string(k)
        if startswith(n, "race.")
            push!(race, Symbol(n[6:end]) => v)
        elseif startswith(n, "lap.")
            Symbol(n[5:end]) in OTHER_PARAMS || push!(lp, Symbol(n[5:end]) => v)
        else
            push!(top, k => v)
        end
    end
    return (; top..., race = (; race...), lap = merge((; lp...), lap))
end

"""
    joint_metric_from(jm, jm_old, Minv_old; default = 1.0) -> Vector

A diagonal inverse metric for joint model `jm` from an adapted one of another joint model
`jm_old` (e.g. a `dev = :both` fit), matched by variable name and length; `default` elsewhere.
"""
function joint_metric_from(jm, jm_old, Minv_old::AbstractVector; default::Real = 1.0)
    jr, n = varranges(jm)
    jo, no = varranges(jm_old)
    no == length(Minv_old) || throw(DimensionMismatch("Minv_old has $(length(Minv_old)) entries, the old model $no"))
    M = fill(Float64(default), n)
    for (name, r) in jr
        haskey(jo, name) && length(jo[name]) == length(r) && (M[r] .= Minv_old[jo[name]])
    end
    return M
end

# name => range of each variable in a model's sampler (linked) vector
function varranges(model)
    DPPL = Turing.DynamicPPL
    vi = DPPL.link!!(DPPL.VarInfo(model), model)
    out, pos = Dict{String, UnitRange{Int}}(), 0
    for vn in keys(vi)
        n = length(DPPL.getindex_internal(vi, vn))
        out[string(vn)] = (pos + 1):(pos + n); pos += n
    end
    return out, pos
end

"""
    joint_warm_metric(jm, lm_std, lap_Minv; default = 1.0, other = 0.01) -> Vector

A diagonal inverse metric for the joint model `jm`, for warm-up to start from:
- **Lap part:** each `lap.` variable takes the lap fit's adapted variances (`lap_Minv`, in the
  layout of `lm_std`, the lap model as that fit had it), matched by name. Without them the
  lap part's posterior, concentrated by about 130k laps, forces a tiny step and maximum tree
  depth from the start (the #128 smoke run).
- **Other laps' terms and the lap part's incident terms** (not in the lap fit): `other`.
- **Race part:** with `race = (rm_fit, race_Minv)`, a race fit's adapted variances, matched by
  name (a variable of another length takes its block's median); else `default`.
- **Shared terms:** `default`, as a race fit's cold start.
"""
function joint_warm_metric(
        jm, lm_std, lap_Minv::AbstractVector; default::Real = 1.0, other::Real = 0.01,
        race = nothing
    )
    jr, n = varranges(jm)
    lr, nl = varranges(lm_std)
    nl == length(lap_Minv) || throw(DimensionMismatch("lap_Minv has $(length(lap_Minv)) entries, the lap model $nl"))
    M = fill(Float64(default), n)
    for (name, r) in jr
        startswith(name, "lap.") || continue
        k = name[5:end]
        if haskey(lr, k) && length(lr[k]) == length(r)
            M[r] .= lap_Minv[lr[k]]
        elseif Symbol(k) in OTHER_PARAMS || Symbol(k) in INC_PARAMS
            M[r] .= other
        end
    end
    race === nothing || _race_warm!(M, jr, race...)
    return M
end

# `race = (rm_fit, race_Minv)`: the race part's variables, and the shared terms that replace the
# race model's own, from a race fit's adapted variances (`rm_fit` that fit's model, e.g. on more
# seasons), matched by name; a variable whose length differs (per race, per driver, per car on
# other seasons) takes the median of its block
function _race_warm!(M, jr, rm_fit, race_Minv::AbstractVector)
    rr, nr = varranges(rm_fit)
    nr == length(race_Minv) || throw(DimensionMismatch("race_Minv has $(length(race_Minv)) entries, the race model $nr"))
    # the shared terms that replace the race model's own: the age curve, the slopes, the incident
    # offsets (its dinc) and the drivers' spread
    shared = Dict(
        "τ_age" => "τ_age", "e_age" => "e_age", "τ_slope" => "τ_slope", "u_slope" => "u_slope",
        "τ_inc" => "τ_dinc", "u_inc" => "u_dinc", "σ_a" => "σ_comp"
    )
    for (name, r) in jr
        k = startswith(name, "race.") ? name[6:end] : get(shared, name, nothing)
        (k === nothing || !haskey(rr, k)) && continue
        M[r] .= length(rr[k]) == length(r) ? race_Minv[rr[k]] : median(race_Minv[rr[k]])
    end
    return M
end
