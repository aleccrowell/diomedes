# Held-out fits of the joint race + lap model (#120): fit without a fold's driver-races; heldout_score.jl scores them.
#
#   julia --project scripts/heldout.jl <split> <k> [K=4] [draws=300] [warmup=300] [tcirc=true] [from=<tag>] [dir=output] [dry]
#
# The splits (`heldout_entries`): pairs (driver-team pairs never seen together), races, forecast. Fold k is one chain. It
# starts from the last draw of chain k of a finished fit of the full data (`from`, in `dir`), whose layout and metric it
# shares. What only hidden data informed starts at its prior's centre, with its prior's variance. The rest of the start
# has seen the hidden data, so warm-up has to be long enough to forget it: the scorer compares the draws' two halves.
using Diomedes, LinearAlgebra, Statistics, Printf, Random, Serialization, DataFrames
import Turing
include("gap_data.jl"); include("joint_setup.jl"); include("joint_terms.jl")
const OPTIONS = ["K", "draws", "warmup", "tcirc", "from", "dir"]
for a in filter(a -> occursin('=', a), ARGS)
    String(first(split(a, "="))) in OPTIONS || error("unknown option $a (known: $(join(OPTIONS, ", ")))")
end
opt(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit = 2)[2]))
what, k = ARGS[1], parse(Int, ARGS[2])
K, tcirc = parse(Int, opt("K", "4")), opt("tcirc", "true") == "true"
from, dir = opt("from", joint_tag()), opt("dir", "output")
(; jm, full, L, jd, hidden, scored) = joint_heldout_model(what, k, K; tcirc)
vr, n = Diomedes.varranges(jm)
nb = maximum(parse(Int, m[1]) for m in match.(Regex("^\\Q$(from)_chain$(k)_block\\E(\\d+)\\.jls\$"), readdir(dir)) if m !== nothing)
b = Diomedes.read_block(joinpath(dir, "$(from)_chain$(k)_block$nb.jls"))
v = Dict{String, Any}(string(q) => x for (q, x) in pairs(Diomedes.draw_params(b.chain)))
# the earlier fit's metric, by name: the same variables in the same order, but for the traffic by circuit it may have more of
blocky = b.Minv isa BlockInvMetric
diag0 = blocky ? b.Minv.diag : b.Minv
Minv, pos, to = zeros(n), 0, zeros(Int, length(diag0))      # to: the position here of the fit's entry, 0 if it has none
for q in string.(Turing.FlexiChains.parameters(b.chain))
    m = length(v[q])
    if haskey(vr, q)
        length(vr[q]) == m || error("$q: $m entries in the fit, $(length(vr[q])) here")
        Minv[vr[q]] .= diag0[(pos + 1):(pos + m)]
        to[(pos + 1):(pos + m)] .= vr[q]
    end
    global pos += m
end
pos == length(diag0) || error("the metric has $(length(diag0)) entries, the draw $pos")
foreach(q -> haskey(vr, q) || delete!(v, q), collect(keys(v)))
all(>(0), Minv) || error("no metric for $([q for (q, r) in vr if any(<=(0), Minv[r])])")
set!(q, idx, start, var) = (any(idx) || return; x = copy(v[q]); x[idx] .= start; v[q] = x; Minv[vr[q][idx]] .= var; nothing)
nest() = nest_draw(NamedTuple(Symbol(q) => x for (q, x) in v))
d0, d1, rwk, dr, xl = full.args.lm.args.d, jm.args.lm.args.d, jm.args.lm.args.rw.rwk, jm.args.lm.args.dr, jm.args.lm.args.xl
# races with nothing left: their own terms
gone(race, m) = [!(r in Set(race)) for r in 1:m]
hid, nog = gone(d1.race, length(d1.races)), gone(d1.x_group, length(d1.group_type))
set!("lap.γ", hid, v["lap.μ_γ"], 4.0); set!("lap.γ1", gone(d1.s_race, length(d1.races)), 0.0, 4.0)
set!("lap.δ", hid, v["lap.μ_δ"], v["lap.τ_δ"]^2); set!("lap.u_rd", hid, 0.0, 1.0); set!("lap.u_wr", hid[L.cnd.wetraces], 0.0, 1.0)
set!("lap.ν_x", nog, v["lap.μ_x"][xl.gt[nog]], v["lap.τ_x"][xl.gt[nog]] .^ 2)
if haskey(vr, "lap.lπ_r")
    set!("lap.lπ_r", hid, (v["lap.a_π"] .+ d1.race_track * v["lap.β_track_π"])[hid], v["lap.τ_rl"][1]^2)
    set!("lap.lλ_r", hid, (v["lap.a_λ"] .+ d1.race_track * v["lap.β_track_λ"])[hid], v["lap.τ_rl"][2]^2)
end
if haskey(vr, "lap.κπ_r")
    set!("lap.κπ_r", hid, v["lap.κ_fp"][1], v["lap.τ_κr"][1]^2)
    set!("lap.κλ_r", hid, v["lap.κ_fp"][2], v["lap.τ_κr"][2]^2)
end
g1 = jm.args.rm.args.g
set!("race.γ", gone(vcat(g1.t_race, g1.c_race), length(g1.races)), v["race.μ_γ"], (4 * jm.args.rm.args.ps.s)^2)
# the cars' drift states: x̃ = x + W·a, with the shares W of the laps left
al = v["a_l"] .- mean(v["a_l"])
v["lap.xt_cr"] = v["lap.xt_cr"] .+ (jm.args.lm.args.rw.W .- full.args.lm.args.rw.W) * al
hs = [!(s in Set(dr.state[unique(dr.cells.lap)])) for s in eachindex(rwk.prev)]
any(hs) && (Minv[vr["lap.xt_cr"][hs]] .= max.(Minv[vr["lap.xt_cr"][hs]], v["lap.τ_cr"]^2 / 2))
# the driver-races left without laps: their mean given the rest
none = gone(vcat(dr.cells.lap, dr.cells.start), length(dr.comp))
set!("lap.t_dr", none, first(lap_race_means(nest(), jm))[none], v["lap.τ_dr"]^2 + v["lap.τ_cw"]^2)
# a block metric keeps its dense block, but for the entries given a new variance above: those no longer covary with the rest
M0 = Minv
if blocky
    here = findall(>(0), to[b.Minv.idx])
    old = b.Minv.idx[here]
    V, new = b.Minv.block[here, here], findall(Minv[to[old]] .!= diag0[old])
    V[new, :] .= 0; V[:, new] .= 0
    foreach(j -> V[j, j] = Minv[to[old[j]]], new)
    M0 = BlockInvMetric(Minv, to[old], V)
    M0.diag == Minv && isposdef(Symmetric(V)) || error("the block metric is not the one intended")
    println("block metric: $(length(old)) of $(length(b.Minv.idx)) entries, $(length(new)) with a new variance")
end
init = Turing.InitFromParams(nest())
println("$what, fold $k of $K, tcirc = $tcirc: $(length(hidden)) driver-races hidden, $(length(scored)) scored; $(count(hid)) of $(length(hid)) lap races and $(count(none)) of $(length(none)) lap driver-races without laps")
println("rows seen: $(length(g1.y) + length(g1.lo)) of $(length(full.args.rm.args.g.y) + length(full.args.rm.args.g.lo)) results, $(length(d1.y)) of $(length(d0.y)) clean laps; from block $nb of chain $k of $from"); flush(stdout)
if "dry" in ARGS
    DP = Turing.DynamicPPL
    vi = last(DP.init!!(jm, DP.VarInfo(jm), init, DP.UnlinkAll()))
    own = sum(rows_loglik(nest(), jm))
    @printf("start: log prior %.1f, log likelihood %.4f; from the row terms %.4f\n", DP.getlogprior(vi), DP.getloglikelihood(vi), own)
    isapprox(own, DP.getloglikelihood(vi); rtol = 1.0e-8) || error("the row terms, which score the fit, differ from the model")
    exit()
end
BLAS.set_num_threads(1)     # one core per fold
t = @elapsed ch = Diomedes.run_nuts_checkpointed(
    jm, init, "output/$(heldout_tag(what, k, K, tcirc))"; n_samples = parse(Int, opt("draws", "300")), n_adapts = parse(Int, opt("warmup", "300")),
    δ = 0.8, block = 25, seed = 200 + k, progress_log = stdout, external = blocky ? Diomedes.block_nuts(M0, b.ϵ; δ = 0.8, adapt = :step) : lap_warm_sampler(M0, b.ϵ; δ = 0.8)
)
println("fold $k: $(round(t / 60; digits = 1)) min, mean leapfrog steps per draw $(round(mean(ch[:n_steps]); digits = 1))")
