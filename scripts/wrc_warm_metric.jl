# A starting diagonal metric for a new WRC model's warm-up (#82), so warm-up doesn't start from a unit metric.
# With ~54,000 stage times the scalars' posteriors are narrow; from a unit metric the sampler then needs a tiny
# step and the maximum tree depth until the first metric update (about 5 min an iteration on four cores).
#
#   julia --project scripts/wrc_warm_metric.jl <data> <model> [old fit tag] [old fit dir]
#
# Writes output/gap_<data>_<model>_warm_metric.jls, (; Minv, ϵ), for `gap_fit.jl … chain k metric=<file>`.
# Each variable's variance in the sampler's (unconstrained) space comes from, in order:
# - drivers (a_comp) and car-seasons (b_mach): the old fit's posterior sd by id (its effects tables), the
#   block median for new ones;
# - other variables in the old fit with the same name: its posterior variances (log scale for scales), or the
#   block median when the length differs (other seasons or stages);
# - the new terms: rough guesses (below). Warm-up adapts all of them; the start only needs the right order.
using Diomedes, CSV, DataFrames, Serialization, Statistics
using Turing: FlexiChains

include("gap_data.jl")
data, model = ARGS[1], ARGS[2]
old = get(ARGS, 3, "gap_wrc2018-2025_pl_dur_rw_kappa_cdrv_tdrv_fgam")
olddir = get(ARGS, 4, "output")
res, g = gap_data(data)
s = model_spec(model)
m = paceloss_effects(g; loss_duration = s.loss_duration, era = s.era, pace_scale = s.pace_scale, age = s.age,
                     big_loss = s.big_loss, slopes = s.slopes, dev = s.dev, centred_drivers = s.centred_drivers,
                     driver_ν = s.driver_ν, race_hier = s.race_hier, race_mean = s.race_mean, circ = s.circ,
                     track = s.track, dinc = s.dinc, durc = s.durc, rgam = s.rgam, surf = s.surf, road = s.road, km = s.km)
vr, n = Diomedes.varranges(m)

chs = [rehash_chain!(deserialize(joinpath(olddir, "$(old)_chain$k.jls"))) for k in 1:4]
oldnames = Set(string.(FlexiChains.parameters(chs[1])))
positive(name) = startswith(name, "σ") || startswith(name, "τ") || name == "δ_λ2"
function oldvar(name)
    vals = reduce(vcat, [vec(c[Symbol(name)]) for c in chs])
    X = vals[1] isa Real ? reshape(Float64.(vals), :, 1) : permutedims(reduce(hcat, vals))
    positive(name) && (X = log.(X))
    return vec(var(X; dims = 1))
end
bylabel(file, labels) = let t = CSV.read(joinpath(olddir, "$(old)_$file"), DataFrame)
    d = Dict(string(l) => v^2 for (l, v) in zip(t.label, t.sd))
    med = median(values(d))
    [get(d, string(l), med) for l in labels]
end
guess = Dict("μ_γ" => 0.1, "τ_r" => 0.01, "τ_γ" => 1e-3, "μ_r" => 0.1, "τ_dx" => 0.1, "u_dx" => 1.0,
             "β_road" => 1e-3, "τ_cx" => 0.1, "u_cx" => 0.5, "β_track_π" => 0.01, "β_track_λ" => 0.01,
             "a_ρ" => 0.01, "δ_λ2" => 0.005, "τ_dinc" => 0.02, "u_dinc" => 1.0)

M = fill(NaN, n)
for (name, r) in vr
    src = if name == "a_comp"
        M[r] .= bylabel("competitor_effects.csv", g.competitors); "old fit, by driver id"
    elseif name == "b_mach"
        M[r] .= bylabel("machine_effects.csv", g.machines); "old fit, by car-season"
    elseif name in oldnames
        v = oldvar(name)
        length(v) == length(r) ? (M[r] .= v; "old fit") : (M[r] .= median(v); "old fit, block median")
    elseif haskey(guess, name)
        M[r] .= guess[name]; "guess"
    else
        M[r] .= 1.0; "unit (no source)"
    end
    println(rpad(name, 10), lpad(length(r), 6), "  median var ", round(median(M[r]); sigdigits = 3), "  ", src)
end
any(isnan, M) && error("metric has unset entries")
# starting values near the old fit (`gap_fit.jl … init=<file>`): drivers and car-seasons by id (0 for new
# ones), and their spreads, so chains don't have to find the driver/car split from zero
oldmean(file, labels) = let t = CSV.read(joinpath(olddir, "$(old)_$file"), DataFrame)
    d = Dict(string(l) => v for (l, v) in zip(t.label, t.mean))
    [get(d, string(l), 0.0) for l in labels]
end
scal(name) = mean(reduce(vcat, [vec(c[Symbol(name)]) for c in chs]))
iv = (; σ_comp = scal("σ_comp"), σ_mach = scal("σ_mach"), a_comp = oldmean("competitor_effects.csv", g.competitors),
      b_mach = oldmean("machine_effects.csv", g.machines))
serialize("output/gap_$(data)_$(model)_init.jls", iv)
println("wrote output/gap_$(data)_$(model)_init.jls: σ_comp $(round(iv.σ_comp; digits = 2)), σ_mach $(round(iv.σ_mach; digits = 2))")
out = "output/gap_$(data)_$(model)_warm_metric.jls"
serialize(out, (; Minv = M, ϵ = 0.05))
println("wrote $out ($n coordinates)")
