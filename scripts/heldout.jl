# Held-out races for the joint race + lap model (#120, stage B): fit without a fold of whole races, then score them.
#
#   julia --project scripts/heldout.jl chain <k> [K=4] [draws=300] [warmup=300] [tcirc=true] [from=<tag>] [dir=output] [dry]
#
# Fold k is one chain. It starts from the last draw of chain k of a finished fit of the full data (`from`, in `dir`),
# whose layout it shares, with that fit's metric. The hidden races' own terms start at their priors' centres with their
# priors' variances. The starting point has seen the hidden races, so warm-up has to be long enough to forget them:
# `score` compares the first and second half of the draws.
using Diomedes, Statistics, Printf, Random, Serialization, DataFrames
import Turing
include("gap_data.jl"); include("joint_setup.jl")
opt(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit = 2)[2]))
k = parse(Int, ARGS[2])
K, tcirc = parse(Int, opt("K", "4")), opt("tcirc", "true") == "true"
from, dir = opt("from", joint_tag()), opt("dir", "output")
M = joint_heldout_model(k, K; tcirc)
(; jm, R, L, jd, hidden) = M
vr, n = Diomedes.varranges(jm)
nb = maximum(parse(Int, m[1]) for m in match.(Regex("^\\Q$(from)_chain$(k)_block\\E(\\d+)\\.jls\$"), readdir(dir)) if m !== nothing)
b = Diomedes.read_block(joinpath(dir, "$(from)_chain$(k)_block$nb.jls"))
dr = Dict{String, Any}(string(q) => v for (q, v) in pairs(Diomedes.draw_params(b.chain)))
# the earlier fit's metric, by name (its layout: the same variables in the same order, without the new ones)
Minv, pos = zeros(n), 0
for (q, r) in sort!(collect(vr); by = x -> first(x[2]))
    if haskey(dr, q)
        length(dr[q]) == length(r) || error("$q: $(length(dr[q])) entries in the fit, $(length(r)) here")
        Minv[r] .= b.Minv[(pos + 1):(pos + length(r))]; global pos += length(r)
    end
end
pos == length(b.Minv) || error("the metric has $(length(b.Minv)) entries, matched $pos")
rng = Xoshiro(5000 + k)
set!(q, idx, start, var) = (v = copy(dr[q]); v[idx] .= start; dr[q] = v; Minv[vr[q][idx]] .= var)
if tcirc
    nu = length(vr["lap.u_tc"])
    dr["lap.τ_tc"], dr["lap.u_tc"] = fill(0.15, 2) .* (0.8 .+ 0.4 .* rand(rng, 2)), 0.3 .* randn(rng, nu)
    Minv[vr["lap.τ_tc"]] .= 0.05; Minv[vr["lap.u_tc"]] .= 0.1
end
d, rwk, xl = L.d, jm.args.lm.args.rw.rwk, jm.args.lm.args.xl
hid = in.(d.races, Ref(Set(hidden)))
set!("lap.γ", hid, dr["lap.μ_γ"], 4.0)
set!("lap.γ1", hid, 0.0, 4.0)
set!("lap.δ", hid, dr["lap.μ_δ"], dr["lap.τ_δ"]^2)
set!("lap.u_rd", hid, 0.0, 1.0)
wr = L.cnd.wetraces
set!("lap.u_wr", hid[wr], 0.0, 1.0)
xgr = zeros(Int, length(d.group_type)); xgr[d.x_group] .= d.x_race
set!("lap.ν_x", hid[xgr], dr["lap.μ_x"][xl.gt[hid[xgr]]], dr["lap.τ_x"][xl.gt[hid[xgr]]] .^ 2)
# a hidden race's car states: x̃ = x + W·a with W = 0 there, so take the driver part out again
al = jd.Sl * dr["a"] .+ jd.Pl * dr["δ_l"]
al .-= mean(al)      # as the lap model centres its drivers
hs = hid[rwk.race]
x = dr["lap.xt_cr"] .- M.full.args.lm.args.rw.W * al
dr["lap.xt_cr"] = x .+ jm.args.lm.args.rw.W * al
Minv[vr["lap.xt_cr"][hs]] .= max.(Minv[vr["lap.xt_cr"][hs]], dr["lap.τ_cr"]^2 / 2)
rr = Diomedes.race_first_rows(R.g)
hr = in.(R.g.rows.event_id[rr], Ref(Set(hidden)))
s4 = 4 * jm.args.rm.args.ps.s
set!("race.γ", hr, dr["race.μ_γ"], s4^2)
v = Diomedes.joint_resume_values(
    (; (Symbol(q) => dr[q] for q in keys(dr))...);
    lap = NamedTuple(p => dr["lap.$p"] for p in Diomedes.OTHER_PARAMS if haskey(dr, "lap.$p"))
)
init = Turing.InitFromParams(v)
println("fold $k of $K, tcirc = $tcirc: $(length(hidden)) races hidden ($(count(hr)) results races of $(length(hr)), $(count(hid)) lap races of $(length(hid)))")
println("rows seen: $(length(jm.args.rm.args.g.y) + length(jm.args.rm.args.g.lo)) of $(length(R.g.y) + length(R.g.lo)) results, $(length(jm.args.lm.args.d.y)) of $(length(d.y)) clean laps; from block $nb of chain $k of $from"); flush(stdout)
if "dry" in ARGS
    DP = Turing.DynamicPPL
    vi = last(DP.init!!(jm, DP.VarInfo(jm), init, DP.UnlinkAll()))
    @printf("start: log prior %.1f, log likelihood %.1f\n", DP.getlogprior(vi), DP.getloglikelihood(vi))
    # the hidden and the seen races' likelihoods add up to the full model's
    ll(m) = DP.getloglikelihood(last(DP.init!!(m, DP.VarInfo(m), init, DP.UnlinkAll())))
    A, others = M.full.args, setdiff(unique(vcat(R.g.rows.event_id, d.races)), hidden)
    rest = Diomedes.joint_model(
        Diomedes.hide_results(A.rm, others), Diomedes.hide_races(A.lm, intersect(others, d.races)), jd, A.lapage, A.incident, A.dev
    )
    @printf("likelihood seen %.3f + hidden %.3f = %.3f; full model %.3f\n", ll(jm), ll(rest), ll(jm) + ll(rest), ll(M.full))
    f = DP.LogDensityFunction(jm, DP.getlogjoint_internal, DP.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
    x0 = DP.link!!(vi, jm)[:]
    lp, gr = DP.LogDensityProblems.logdensity_and_gradient(f, x0)
    t = @elapsed (
        for _ in 1:3
            DP.LogDensityProblems.logdensity_and_gradient(f, x0)
        end
    )
    @printf("gradient finite: %s; %.0f ms; %d parameters; largest scaled gradient %.1f\n", all(isfinite, gr), 1000t / 3, n, maximum(abs, gr .* sqrt.(Minv)))
    exit()
end
tag = "heldout_K$(K)$(tcirc ? "_tcirc" : "")_fold$k"
t = @elapsed ch = Diomedes.run_nuts_checkpointed(
    jm, init, "output/$tag"; n_samples = parse(Int, opt("draws", "300")), n_adapts = parse(Int, opt("warmup", "300")),
    δ = 0.8, block = 25, seed = 200 + k, progress_log = stdout, external = lap_warm_sampler(Minv, b.ϵ; δ = 0.8)
)
println("fold $k: $(round(t / 60; digits = 1)) min, mean leapfrog steps per draw $(round(mean(ch[:n_steps]); digits = 1))")
