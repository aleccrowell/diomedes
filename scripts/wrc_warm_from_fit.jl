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
                     km = s.km, roadw = s.roadw, jdrv = s.jdrv)
end
m_old, m_new = build(old), build(new)
names_old, names_new = Diomedes.model_param_names(model_spec(old)), Diomedes.model_param_names(model_spec(new))
chains = gap_chain_list(data, old)
fresh = Diomedes.paceloss_init_values(g, m_new; roadw = model_spec(new).roadw, surf = model_spec(new).surf,
                                      rgam = model_spec(new).rgam, jdrv = model_spec(new).jdrv)   # new variables' shapes
s_old, s_new = model_spec(old), model_spec(new)
races, comps = vcat(g.t_race, g.c_race), vcat(g.t_comp, g.c_comp)
# dinc → jdrv (#190): the old loss offsets seed the routine offsets (c's at 0, so o = τ_o·u_o exactly), and each
# driver's pace moves up by their mean excess ordinary loss over their own stages, since the new driver effect is
# typical pace including routine skew; the incident offsets start at 0
function to_joint(θ)
    cov = LossCovariates(g, s_old)
    πr, λr = Diomedes.race_loss(θ, cov, s_old.loss_duration, s_old.era)
    ρ = Diomedes.logistic(θ.a_ρ)
    o = θ.τ_dinc .* (θ.u_dinc .- mean(θ.u_dinc))
    ex, cnt = zeros(length(g.competitors)), zeros(Int, length(g.competitors))
    for (r, d) in zip(races, comps)
        q = Diomedes.logistic(Diomedes.logit(πr[r]) + o[d])
        ex[d] += (q - πr[r]) * (1 - ρ) * λr[r]; cnt[d] += 1
    end
    return (; a_comp = θ.a_comp .+ ex ./ max.(cnt, 1), τ_o = θ.τ_dinc, u_o = θ.u_dinc)
end
for (k, ch) in enumerate(chains)
    θ = Diomedes.draw(ch, names_old, size(ch[:σ_comp], 1), 1)
    s_new.jdrv && s_old.dinc && (θ = merge(θ, to_joint(θ)))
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
alias = Dict("τ_o" => "τ_dinc", "u_o" => "u_dinc")          # dinc → jdrv (#190)
vo, _ = Diomedes.varranges(m_old)
for (n, r) in vr
    if haskey(alias, n) && haskey(vo, alias[n]) && length(vo[alias[n]]) == length(r)
        M[r] .= ad.Minv[vo[alias[n]]]; println("new variable $n: metric from the old $(alias[n])"); continue
    end
    n in string.(names_old) && continue
    startswith(n, "τ") && (M[r] .= 0.1)        # log scale of a new scale
    println("new variable $n ($(length(r))): metric $(M[first(r)])")
end
serialize("output/gap_$(data)_$(new)_warm_metric.jls", (; Minv = M, ϵ = ad.ϵ))
println("metric from the old chain 1 (step $(round(ad.ϵ; sigdigits = 3))) -> output/gap_$(data)_$(new)_warm_metric.jls")
