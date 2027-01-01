# The joint race + lap model (#128, #210): one chain, or a check, a benchmark or a combine of saved chains.
#
#   julia --project scripts/joint_fit.jl chain <k> [draws=1000] [warmup=300] [block=25] [delta=0.8] [start=<path>] [step=<x>] [dry]
#   julia --project scripts/joint_fit.jl combine [<n>=4]
#   julia --project scripts/joint_fit.jl bench [n=10]
#
# The model is `joint_race_model()` and `joint_lap_model()` (joint_setup.jl) with `dev = :scaled`: the race part on
# 1950-2020, the lap part on every lap of 2021-2026, one ability per driver across both and a pace scale for the lap part.
# Options of the model (on by default, but for onesize) are part of the fit's name (`joint_tag`): tcirc, driverrace, x170, alllaps, raceloss, racekappa, onesize.
# An unknown option is an error: before #210 one was ignored, and the fit silently was another model's.
#
# Chain k starts from `start` (default output/start_chain<k>.jls): the last draw, metric and step size of a chain of an
# earlier fit, with a label per entry, carried to this model and data by label (joint_labels.jl, joint_carry.jl).
# It is saved in blocks (`run_nuts_checkpointed`) as output/<tag>_chain<k>_block<j>.jls, and a rerun continues.
# With `warm=<path>` it starts instead from a draw of this very model (joint_metric.jl writes one per chain: `values`, the
# block metric `Minv` and `ϵ`): the metric is kept, warm-up tunes the step size only and forgets the start.
# `step=<x>` samples the blocks not yet saved (after the first) at this step size. `dry` stops after the starting point.
# Versions of this script before #210 also started from the separate race and lap fits, and grew a fit by new races.
using Diomedes, LinearAlgebra, Statistics, Printf, Random, Serialization, CSV, DataFrames
import Turing
import MCMCDiagnosticTools as MDT
include("gap_data.jl"); include("joint_setup.jl"); include("joint_labels.jl"); include("joint_carry.jl"); include("joint_terms.jl")

const OPTIONS = ["draws", "warmup", "block", "delta", "start", "step", "n", "tcirc", "driverrace", "x170", "alllaps", "raceloss", "racekappa", "onesize", "tag", "warm"]
for a in filter(a -> occursin('=', a), ARGS)
    String(first(split(a, "="))) in OPTIONS || error("unknown option $a (known: $(join(OPTIONS, ", ")))")
end
opt(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit = 2)[2]))
flag(k, d = "true") = (v = opt(k, d); v in ("true", "false") || error("$k=$v: true or false"); v == "true")
args = filter(a -> !occursin('=', a) && a != "dry", ARGS)
action = get(args, 1, "bench")
const MODEL = (; tcirc = flag("tcirc"), driverrace = flag("driverrace"), x170 = flag("x170"), alllaps = flag("alllaps"), raceloss = flag("raceloss"), racekappa = flag("racekappa"), onesize = flag("onesize", "false"))
tag = joint_tag(; MODEL...) * opt("tag", "")

function joint()
    R, L = joint_race_model(), joint_lap_model(; MODEL...)
    jd = JointDrivers(R.g, L.d)
    return (; R, L, jd, jm = joint_effects(R.rm, L.lm, jd; dev = :scaled))
end

# chain k's draws of a fit saved in blocks
function block_chain_k(prefix, k)
    fs = sort(
        filter(f -> occursin(Regex("^\\Q$(prefix)_chain$(k)_block\\E\\d+\\.jls\$"), f), readdir("output")),
        by = f -> parse(Int, match(r"_block(\d+)\.jls$", f)[1])
    )
    isempty(fs) && error("no saved blocks for $(prefix)_chain$(k)")
    return reduce(vcat, [Diomedes.block_chain(joinpath("output", f)) for f in fs])
end

if action == "bench"
    (; jd, jm) = joint()
    DP = Turing.DynamicPPL
    f = DP.LogDensityFunction(jm, DP.getlogjoint_internal, DP.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
    x = 0.1 .* randn(Xoshiro(1), DP.LogDensityProblems.dimension(f))
    grad() = DP.LogDensityProblems.logdensity_and_gradient(f, x)
    grad(); grad()
    n = parse(Int, opt("n", "10"))
    t = @elapsed for _ in 1:n
        grad()
    end
    @printf("joint model: %d parameters (%s); gradient %.0f ms (mean of %d)\n", length(x), string(jd), 1000t / n, n)
elseif action == "chain"
    LinearAlgebra.BLAS.set_num_threads(1)     # four chains on four cores
    k = parse(Int, args[2])
    (; L, jd, jm) = joint()
    δ, warm = parse(Float64, opt("delta", "0.8")), opt("warm", "")
    if isempty(warm)
        start = deserialize(opt("start", "output/start_chain$k.jls"))
        v, M0 = joint_carry(start, jm)
        external = lap_warm_sampler(M0, start.ϵ / 2; δ)
    else
        start = deserialize(warm)
        vr, n = Diomedes.varranges(jm)
        length(start.Minv) == n && all(q -> length(start.values[q]) == length(vr[q]), keys(vr)) || error("$warm is of another model")
        v, M0 = nest_draw((; (Symbol(q) => start.values[q] for q in keys(vr))...)), start.Minv
        # a name the model doesn't know would be drawn from the prior without a word
        DP = Turing.DynamicPPL
        lp = DP.getlogjoint(last(DP.init!!(jm, DP.VarInfo(jm), Turing.InitFromParams(v), DP.UnlinkAll())))
        println("start: log density $(round(lp; digits = 1)), $(round(start.logjoint; digits = 1)) in the run it is from"); flush(stdout)
        abs(lp - start.logjoint) < 500 || error("the start is not the draw it was made from")
        external = Diomedes.block_nuts(M0, start.ϵ; δ, adapt = :step)
    end
    init = Turing.InitFromParams(v)
    println("$tag chain $k: $(length(M0)) parameters; $jd; $(L.d)"); flush(stdout)
    if "dry" in ARGS
        DP = Turing.DynamicPPL
        vi = last(DP.init!!(jm, DP.VarInfo(jm), init, DP.UnlinkAll()))
        @printf("start: log prior %.1f, log likelihood %.1f\n", DP.getlogprior(vi), DP.getloglikelihood(vi))
        exit()
    end
    t = @elapsed ch = Diomedes.run_nuts_checkpointed(
        jm, init, "output/$(tag)_chain$(k)"; n_samples = parse(Int, opt("draws", "1000")),
        n_adapts = parse(Int, opt("warmup", "300")), δ, block = parse(Int, opt("block", "25")), seed = 10 + k,
        progress_log = stdout, log_every = 25, external,
        fixed_step = isempty(opt("step", "")) ? nothing : parse(Float64, opt("step", ""))
    )
    println("chain $k: $(round(t / 60; digits = 1)) min, mean leapfrog steps per draw $(round(mean(ch[:n_steps]); digits = 1))")
elseif action == "combine"
    chs = [block_chain_k(tag, k) for k in 1:parse(Int, get(args, 2, "4"))]
    m = minimum(size(c[:σ_a], 1) for c in chs)
    println("$(length(chs)) chains × $m draws")
    scalars = [p for p in Turing.FlexiChains.parameters(chs[1]) if chs[1][p][1] isa Real]
    rows = map(scalars) do p
        P = reduce(hcat, [Float64.(vec(Array(c[p]))[1:m]) for c in chs])
        A = reshape(P, size(P)..., 1)
        (; p = string(p), mean = mean(P), sd = std(P), rhat = MDT.rhat(A)[1], ess = MDT.ess(A)[1], tail = MDT.ess(A; kind = :tail)[1])
    end
    for r in sort(rows; by = r -> -r.rhat)
        @printf("%-14s %8.3f ± %.3f  R-hat %.3f  ESS %4.0f  tail %4.0f\n", r...)
    end
else
    error("unknown action $action (chain, combine, bench)")
end
