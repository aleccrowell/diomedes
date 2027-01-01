# A block metric for the joint model from an earlier run of it (#210), and a start per chain for `joint_fit.jl chain <k> warm=…`.
#
#   julia --project=. scripts/joint_metric.jl curve <dir> <k> <block>      one draw's curvature over the block (7 min)
#   julia --project=. scripts/joint_metric.jl build <dir> <last blocks, e.g. 18,18,17,19> [cap=100]
#   julia --project=. scripts/joint_metric.jl raceloss <dir> <k:block,…>         starts from draws of the model before `raceloss`
#
# `raceloss` writes output/warm_rl_chain<i>.jls for the i-th k:block: that block's last draw, each race's loss share and
# size at the shared values, and its metric, with guessed variances for the new terms and for the shared ones they loosen.
#
# The race cars' chassis and engine walks (with the season pace scale) have a few directions some 10⁴ times as sharply
# curved as a diagonal metric allows for; they alone set the step size (511 leapfrog steps a draw). The metric is the
# draws' variances, but over those terms the block S·V·min(1, cap/λ)·V'·S, with V and λ from the curvature (minus the
# Hessian of the log density) averaged over draws of several chains, in the scale S of the variances.
using Diomedes, Statistics, LinearAlgebra, Serialization, DataFrames
import Turing
include("gap_data.jl"); include("joint_setup.jl"); include("joint_terms.jl")
const DP = Turing.DynamicPPL
const BLOCK = r"^race\.(z_ch|z_en|e_κ|τ_κ|τ_ch|τ_en|σ0_ch|σ0_en|δ_own|δ_reg|β_works|σ_mach)$"
action, dir = ARGS[1], ARGS[2]
R, L = joint_race_model(), joint_lap_model()
jm = joint_effects(R.rm, L.lm, JointDrivers(R.g, L.d); dev = :scaled)
vr, n = Diomedes.varranges(jm)
idx = reduce(vcat, [collect(vr[q]) for q in sort!(filter(q -> occursin(BLOCK, q), collect(keys(vr))))])
const OLD = action == "raceloss"
file(k, j) = joinpath(dir, "$(joint_tag(; raceloss = !OLD))_chain$(k)_block$j.jls")
linked(θ) = Float64.(last(DP.init!!(jm, DP.VarInfo(jm), Turing.InitFromParams(nest_draw(θ)), DP.LinkAll()))[:])
if action == "curve"
    k, j = parse.(Int, ARGS[3:4])
    f = DP.LogDensityFunction(jm, DP.getlogjoint_internal, DP.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
    G(x) = DP.LogDensityProblems.logdensity_and_gradient(f, x)[2]
    b = Diomedes.read_block(file(k, j))
    x, s = linked(Diomedes.draw_params(b.chain)), sqrt.(b.Minv isa AbstractVector ? b.Minv : b.Minv.diag)
    g0, h = G(x), 1.0e-4
    H = reduce(hcat, [(y = copy(x); y[i] += h * s[i]; -(G(y) .- g0)[idx] ./ (h * s[i])) for i in idx])
    serialize(joinpath(dir, "curve_chain$(k)_$j.jls"), (; H = (H + H') / 2, idx))
elseif action == "build"
    last_ = parse.(Int, split(ARGS[3], ","))
    cap = length(ARGS) > 3 ? parse(Float64, split(ARGS[4], "=")[2]) : 100.0
    X = [linked(Diomedes.draw_params(c, i)) for k in eachindex(last_) for j in 1:last_[k] for c in (Diomedes.read_block(file(k, j)).chain,) for i in 5:5:size(c, 1)]
    v = vec(var(reduce(hcat, X); dims = 2))
    Hs = [deserialize(joinpath(dir, f)) for f in readdir(dir) if startswith(f, "curve_chain")]
    all(h -> h.idx == idx, Hs) || error("curvatures of another block")
    s = sqrt.(v[idx])
    e = eigen(Symmetric(s .* mean(h.H for h in Hs) .* s'))
    B = Symmetric(s .* (e.vectors * Diagonal(min.(1.0, cap ./ max.(e.values, 1.0e-9))) * e.vectors') .* s')
    M = Diomedes.BlockInvMetric(v, idx, B)
    for k in eachindex(last_)
        c = Diomedes.read_block(file(k, last_[k])).chain
        θ = Diomedes.draw_params(c)
        serialize("output/warm_chain$k.jls", (; values = Dict(string(q) => x for (q, x) in pairs(θ)), Minv = M, ϵ = 0.03, logjoint = c[:logjoint][end, 1]))
    end
    println("metric from $(length(X)) draws and $(length(Hs)) curvatures: top curvature $(round(maximum(e.values))), $(count(>(cap), e.values)) directions capped at $cap")
elseif action == "raceloss"
    d = L.d
    for (i, kb) in enumerate(split(ARGS[3], ","))
        k, j = parse.(Int, split(kb, ":"))
        local b = Diomedes.read_block(file(k, j))
        local v = Dict{String, Any}(string(q) => x for (q, x) in pairs(Diomedes.draw_params(b.chain)))
        local M, to, pos = zeros(n), zeros(Int, length(b.Minv)), 0
        for q in string.(Turing.FlexiChains.parameters(b.chain))
            m = length(v[q])
            M[vr[q]] .= b.Minv.diag[(pos + 1):(pos + m)]; to[(pos + 1):(pos + m)] .= vr[q]
            pos += m
        end
        v["lap.lπ_r"] = v["lap.a_π"] .+ d.race_track * v["lap.β_track_π"]
        v["lap.lλ_r"] = v["lap.a_λ"] .+ d.race_track * v["lap.β_track_λ"]
        v["lap.τ_rl"] = [0.8, 0.4]
        M[vr["lap.lπ_r"]] .= 0.06; M[vr["lap.lλ_r"]] .= 0.015; M[vr["lap.τ_rl"]] .= [0.005, 0.003]
        # the shared terms are now known from 136 races, not 128,000 laps: about τ²/(races with the covariate)
        nc = max.(vec(sum(d.race_track; dims = 1)), 1)
        M[vr["lap.a_π"]] .= 1 / length(d.races); M[vr["lap.a_λ"]] .= 0.16 / length(d.races)
        M[vr["lap.β_track_π"]] .= 1 ./ (nc .+ 1); M[vr["lap.β_track_λ"]] .= 0.16 ./ (nc .+ 0.16)
        all(>(0), M) || error("no metric for $([q for (q, r) in vr if any(<=(0), M[r])])")
        vi = last(DP.init!!(jm, DP.VarInfo(jm), Turing.InitFromParams(nest_draw((; (Symbol(q) => v[q] for q in keys(vr))...))), DP.UnlinkAll()))
        was, now_ = b.chain[:loglikelihood][end, 1], DP.getloglikelihood(vi)
        println("start $i from chain $k block $j: log likelihood $(round(now_; digits = 4)), in that fit $(round(was; digits = 4))")
        isapprox(was, now_; rtol = 1.0e-9) || error("the start does not reproduce its draw")
        serialize("output/warm_rl_chain$i.jls", (; values = v, Minv = Diomedes.BlockInvMetric(M, to[b.Minv.idx], b.Minv.block), ϵ = b.ϵ, logjoint = DP.getlogjoint(vi)))
    end
end
