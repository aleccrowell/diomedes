# Warm start for a WRC refit after merging driver ids (#201), from a fit of the same model on the same rows with the
# API's own ids: chain k starts from its chain k's last draw, with the metric and step size of its chain 1.
#
#   julia --project scripts/wrc_warm_merged_ids.jl <data> <model> <folder of the earlier fit's blocks> [its driver_ids.csv]
#
# Without the last argument the earlier fit is taken to have used the API's own ids.
# A person takes the values of their earliest id. In the earlier fit 2026 had no drivers in common with other
# seasons, so its level floated against them; merging fixes it. People first seen in 2026 move by the mean difference
# between the returning drivers' two ids, and each stage's level moves by its crews' mean change, so the stages'
# expected times stay as they were. Writes the init= and metric= files of `gap_fit.jl … chain k block=25`.
using Diomedes, Serialization, Statistics

include("gap_data.jl")
data, name, dir = ARGS[1], ARGS[2], ARGS[3]
old_table = length(ARGS) > 3 ? Diomedes.wrc_person_ids(ARGS[4]) : Dict{String, String}()
s = model_spec(name)
res, g = gap_data(data)
ids = WRCTiming().person_ids
raw = fetch_results(WRCTiming(person_ids = old_table), 2018:2026)
key(r) = (r.event_id, r.stage_id, r.entrant, r.machine_id, r.time_ms, r.road_order, get(ids, r.competitor_id, r.competitor_id))
rawid = Dict(key(r) => r.competitor_id for r in eachrow(raw))
row_raw = [rawid[key(r)] for r in eachrow(g.rows)]
old_ids = sort(unique(row_raw))
at = Dict(id => i for (i, id) in enumerate(old_ids))
nd, no = length(g.competitors), length(old_ids)
println("$no ids -> $nd people")
src = [get(at, p, 0) for p in g.competitors]
# a person whose earliest id has no usable time takes another of theirs
for i in findall(==(0), src)
    src[i] = at[first(row_raw[j] for j in eachindex(row_raw) if g.rows.competitor_id[j] == g.competitors[i])]
end
m = paceloss_effects(
    g; loss_duration = s.loss_duration, era = s.era, pace_scale = s.pace_scale, age = s.age,
    big_loss = s.big_loss, slopes = s.slopes, dev = s.dev, centred_drivers = s.centred_drivers,
    driver_ν = s.driver_ν, race_hier = s.race_hier, race_mean = s.race_mean, circ = s.circ,
    track = s.track, dinc = s.dinc, durc = s.durc, rgam = s.rgam, surf = s.surf, road = s.road,
    km = s.km, roadw = s.roadw, jdrv = s.jdrv
)
vr, nv = Diomedes.varranges(m)
o_row = [at[r] for r in row_raw]                       # each row's driver in the earlier fit
order = g.rows.kind .== :timed
all(order) || error("expected timed rows only")
first_season = Dict(i => minimum(g.rows.season[g.t_comp .== i]) for i in 1:nd)
fresh = [first_season[i] == 2026 for i in 1:nd]        # people first seen in 2026
returning = (g.rows.season .== 2026) .& .!fresh[g.t_comp]
rix, nr = Diomedes.wrc_stage_rallies(g)
blocks(v) = v in (:u_dx,) ? length(vr[string(v)]) ÷ nd : 1
pick(x, nb) = [x[(b - 1) * no + j] for b in 1:nb for j in src]
for k in 1:4
    n = maximum(parse(Int, mm[1]) for mm in match.(Regex("^gap_$(data)_$(name)_chain$(k)_block(\\d+)\\.jls\$"), readdir(dir)) if mm !== nothing)
    θ = Diomedes.draw_params(Diomedes.block_chain(joinpath(dir, "gap_$(data)_$(name)_chain$(k)_block$n.jls")))
    length(θ.a_comp) == no && length(θ.γ) == length(g.races) || error("not a fit of these rows: $(length(θ.a_comp)) drivers")
    a = pick(θ.a_comp, 1)
    # with the API's own ids, 2026 floated: people first seen then move with the returning drivers
    Δ = isempty(old_table) ? mean(θ.a_comp[o_row[returning]] .- a[g.t_comp[returning]]) : 0.0
    a[fresh] .-= Δ
    d_row = (θ.a_comp[o_row] .- mean(θ.a_comp)) .- (a[g.t_comp] .- mean(a))
    dγ, cnt = zeros(length(g.races)), zeros(length(g.races))
    for (r, d) in zip(g.t_race, d_row)
        dγ[r] += d; cnt[r] += 1
    end
    dγ ./= cnt
    γ = θ.γ .+ dγ
    μ_r = θ.μ_r .+ [mean(dγ[rix .== q]) for q in 1:nr]
    iv = merge(θ, (; a_comp = a, u_o = pick(θ.u_o, 1), u_b = pick(θ.u_b, 1), u_dx = pick(θ.u_dx, blocks(:u_dx)), γ, μ_r))
    all(length(iv[v]) == length(vr[string(v)]) for v in keys(iv)) || error("sizes differ from the model's")
    rs = [mean(dγ[g.race_season .== q]) for q in unique(g.race_season)]
    println("chain $k, block $n: returning drivers' 2026 ids were $(round(Δ; digits = 2)) above their earlier ones; stage levels moved by season ", round.(rs; digits = 2))
    serialize("output/gap_$(data)_$(name)_init_chain$k.jls", iv)
end
ad = Diomedes.checkpoint_adapted(joinpath(dir, "gap_$(data)_$(name)_chain1"))
M, pos = zeros(nv), 0
for (n, r) in sort!(collect(vr); by = x -> first(x[2]))
    nb = n in ("a_comp", "u_o", "u_b", "u_dx") ? length(r) ÷ nd : 0
    len = nb > 0 ? nb * no : length(r)
    old = ad.Minv[(pos + 1):(pos + len)]
    global pos += len
    M[r] .= nb > 0 ? pick(old, nb) : old
end
pos == length(ad.Minv) && all(>(0), M) || error("the earlier metric has $(length(ad.Minv)) entries, matched $pos")
serialize("output/gap_$(data)_$(name)_warm_metric.jls", (; Minv = M, ϵ = ad.ϵ))
println("metric: $nv entries, step $(round(ad.ϵ; sigdigits = 3))")
