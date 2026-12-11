# Warm start for a WRC model from a fitted one in blocks (#182): each chain's starting values from the old fit's
# chain k (its last draw), and a starting metric and step size from the old chain 1's adapted ones, matched by
# variable name and length. New variables start near 0 with a unit metric (scales: a small one).
#
#   julia --project scripts/wrc_warm_from_fit.jl <data> <old model> <new model>
#
# Writes output/gap_<data>_<new>_init_chain{1..4}.jls and output/gap_<data>_<new>_warm_metric.jls, for
# `gap_fit.jl <data> <new> chain k block=25 init=output/…_init_chain{k}.jls metric=output/…_warm_metric.jls`.
using Diomedes, Serialization, Statistics

include("gap_data.jl")
data, old, new = ARGS[1], ARGS[2], ARGS[3]
_, g = gap_data(data)
build(name) = let s = model_spec(name)
    paceloss_effects(g; loss_duration = s.loss_duration, era = s.era, pace_scale = s.pace_scale, age = s.age,
                     big_loss = s.big_loss, slopes = s.slopes, dev = s.dev, centred_drivers = s.centred_drivers,
                     driver_ν = s.driver_ν, race_hier = s.race_hier, race_mean = s.race_mean, circ = s.circ,
                     track = s.track, dinc = s.dinc, durc = s.durc, rgam = s.rgam, surf = s.surf, road = s.road,
                     km = s.km, roadw = s.roadw)
end
m_old, m_new = build(old), build(new)
names_old, names_new = Diomedes.model_param_names(model_spec(old)), Diomedes.model_param_names(model_spec(new))
chains = gap_chain_list(data, old)
fresh = Diomedes.paceloss_init_values(g, m_new; roadw = model_spec(new).roadw, surf = model_spec(new).surf,
                                      rgam = model_spec(new).rgam)       # only for the new variables' shapes
for (k, ch) in enumerate(chains)
    θ = Diomedes.draw(ch, names_old, size(ch[:σ_comp], 1), 1)
    start(n) = let v = startswith(string(n), "τ") ? 0.1 : 0.0     # a new variable: scales small, the rest at 0
        fresh[n] isa Number ? v : fill(v, length(fresh[n]))
    end
    iv = NamedTuple(n => (haskey(θ, n) ? θ[n] : start(n)) for n in names_new)
    out = "output/gap_$(data)_$(new)_init_chain$k.jls"
    serialize(out, iv)
    println("chain $k: last draw of the old chain $k -> $out; new: ", join(setdiff(names_new, keys(θ)), ", "))
end
ad = Diomedes.checkpoint_adapted("output/gap_$(data)_$(old)_chain1")
M = Diomedes.joint_metric_from(m_new, m_old, ad.Minv)
vr, _ = Diomedes.varranges(m_new)
for (n, r) in vr
    n in string.(names_old) && continue
    startswith(n, "τ") && (M[r] .= 0.1)        # log scale of a new scale
    println("new variable $n ($(length(r))): metric $(M[first(r)])")
end
serialize("output/gap_$(data)_$(new)_warm_metric.jls", (; Minv = M, ϵ = ad.ϵ))
println("metric from the old chain 1 (step $(round(ad.ϵ; sigdigits = 3))) -> output/gap_$(data)_$(new)_warm_metric.jls")
