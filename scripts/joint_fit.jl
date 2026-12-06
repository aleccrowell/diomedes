# The joint race + lap model (#128): one chain, or a combine of saved chains.
#
#   julia --project scripts/joint_fit.jl chain <k> [draws=1000] [warmup=500] [block=25] [delta=0.8] [dev=lap|both]
#                                             [warmfrom=<dev = :both joint tag>] [race_warm=true] [probe]
#                                             [restartfrom=<dev = :lap joint tag> from=1,2] [x170=true|false]
#   julia --project scripts/joint_fit.jl combine [<n>=4] [probe]
#   julia --project scripts/joint_fit.jl bench [n=10]
#
# The race part is the published race model (`durc`) on 1950–2020, so no race is in both
# parts. The lap part is the lap model of #159 on 2021–2026 (recorded pit stops, reconciled;
# `cond wetallg wetrace racedegc tyreage pitfix keepslow keepwet rwrel`, no age curve), on every
# lap (`alllaps`): the laps the clean-lap model leaves out come in with their own shifts, and the
# drivers' and cars' effects are on every lap, so both parts measure a share of total time.
# Incidents are the race model's process in both parts: at most one per driver-race, its size in
# % of race time landing on one lap (`incident`, in place of the lap model's big losses and
# incident proneness), with the drivers' offsets shared and each part's own baseline and sizes.
#
# Chain k starts at the race model's starting values (`paceloss_init_values`; the published
# race fit covers other seasons) and the last draw of chain k of the lap fit (`joint_init`).
# It is saved in blocks (`run_nuts_checkpointed`) under output/joint_<tag>_chain<k>. Drivers in both
# parts have a shared ability equal to their race effect and a lap deviation (`dev=lap`, tag
# _lapdev; `dev=both`, #128's first fit, gave the race part a deviation too). With `warmfrom`, chain k
# starts from chain k of a `dev=both` fit instead (its last draw re-expressed, its adapted metric and
# step size) and warms up for 300 iterations.
# `x170=true` (the default, tag _x170; #170, #172): the other laps leave out red-flag suspensions (a lap over
# SUSPENSION × the race's median clean lap), the in- and out-laps of stops between slicks and wet tyres are grouped
# apart (`pit_tyre_switches`), the group shifts are sampled centred (`xcentred`) and their spreads τ_x have a
# half-N(0, 20) prior; `x170=false` is the #128 fit's model. With `restartfrom=<tag of a dev = :lap
# fit>`, chain k starts from a draw of that fit's chain from[k] (cycled; a repeat takes a draw 500 before the
# end, so no two chains start alike), with its adapted metric and step size, the other laps' terms started
# afresh from the laps (`other_laps_init`); it warms up for 300 iterations. #172: from=1,2, the chains in the
# higher mode.
# `bench` times one log density and gradient of the joint model (cost and hard stops).
using Diomedes, Statistics, Printf, Random, Serialization, CSV, DataFrames
import Turing
import MCMCDiagnosticTools as MDT
include("gap_data.jl")

const RACE_MODE = "jolpica1950-2020+partial"
const RACE_MODEL = "pl_durc_rw_kappa_age_big_slope_dev_circ_track_walk1_works_dinc"
const LAP_SEASONS = 2021:2026
const RACE_WARM_MODE = "jolpica1950-2026+partial"   # the published race fit, for `race_warm`
const LAP_TAG = "laps_2021-2026_recorded_slopes_lead_tyremgmt_starts_circ_track_dinc_big_rwalk_nostartdrv_rwrel_traffic_fpace_short_cond_wetallg_wetrace_racedegc_tyreage_pitfix_keepslow_keepwet"

opt(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit = 2)[2]))
args = filter(a -> !occursin('=', a) && a != "probe", ARGS)
action = get(args, 1, "bench")
probe = "probe" in ARGS
alllaps = opt("alllaps", "true") == "true"     # alllaps=false: the lap part on clean laps only (diagnostics)
dev = Symbol(opt("dev", "lap"))                 # :lap (a = the race effect) or :both (#128's first fit)
x170 = opt("x170", "true") == "true"
tag = "joint_" * RACE_MODEL * "_inc" * (dev === :lap ? "_lapdev" : "") * (alllaps ? "" : "_cleanlaps") * (x170 ? "_x170" : "") *
      (probe ? "_probe" : "")

function race_model()
    _, g = gap_data(RACE_MODE; io = devnull)
    s = model_spec(RACE_MODEL)
    rm = paceloss_effects(g; loss_duration = s.loss_duration, era = s.era, pace_scale = s.pace_scale, age = s.age,
                          big_loss = s.big_loss, slopes = s.slopes, dev = s.dev, centred_drivers = s.centred_drivers,
                          driver_ν = s.driver_ν, race_hier = s.race_hier, race_mean = s.race_mean, circ = s.circ,
                          track = s.track, walk = s.walk, walk1 = s.walk1, works = s.works, dinc = s.dinc, durc = s.durc)
    return g, rm, s
end

function lap_model(; x170::Bool = x170)
    jol = JolpicaF1()
    ss = collect(LAP_SEASONS)
    res, laps, pits = fetch_results(jol, ss), fetch_laps(jol, ss), fetch_pit_stops(jol, ss)
    lc = read_lap_conditions()
    nums = jolpica_driver_numbers(jol, ss)
    rec = reconcile_pit_stops(pits, lc, nums)
    d = prepare_laps(laps, res; pits = :recorded, pit_stops = rec.stops, circuits = circuit_table(), stoppage = false,
                     keep_laps = Diomedes.wet_green_laps(lc), alllaps, suspension = x170 ? Diomedes.SUSPENSION : Inf,
                     pit_switch = x170 ? Diomedes.pit_tyre_switches(lc, nums) : nothing)
    ctx = LapContext(d, laps; traffic = true, fpace = true, short = true)
    cnd = LapConditions(d, lc, nums; wetdev = true, wetcar = true, wetmin = 1, wetglobal = true, wetrace = true,
                        racedeg = true, racedegc = true, tyreage = true, noage = rec.noage)
    kw = (; slopes = true, lead = true, tyre_mgmt = true, starts = true, age = false, circuits = true, track = true,
          dinc = true, big = true, rwalk = true, sdrv = false, ctx, cond = cnd, rwrel = true)
    # its age curve, slopes and incident offsets come from the joint model's shared ones; the race model's
    # incident process (`incident`) replaces the lap model's big losses and incident proneness
    lm = lap_effects(d; kw..., age = true, alllaps, big = false, dinc = false, incident = true,
                     xcentred = x170, xτ_sd = x170 ? 20.0 : 5.0)
    # the lap model as the lap fit had it (clean laps only): its layout maps that fit's adapted metric
    lm_std = lap_effects(d; kw...)
    return d, lm, lm_std
end

# chain k's draws of a fit saved in blocks
function block_chain_k(prefix, k)
    fs = sort(filter(f -> occursin(Regex("^\\Q$(prefix)_chain$(k)_block\\E\\d+\\.jls\$"), f), readdir("output")),
              by = f -> parse(Int, match(r"_block(\d+)\.jls$", f)[1]))
    isempty(fs) && error("no saved blocks for $(prefix)_chain$(k)")
    return reduce(vcat, [Diomedes.block_chain(joinpath("output", f)) for f in fs])
end

if action == "bench"
    g, rm, _ = race_model()
    d, lm, lm_std = lap_model()
    jd = JointDrivers(g, d)
    jm = joint_effects(rm, lm, jd; dev)
    LDF = Turing.DynamicPPL.LogDensityFunction
    LDP = Turing.DynamicPPL.LogDensityProblems
    f = LDF(jm, Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
    x = 0.1 .* randn(Xoshiro(1), LDP.dimension(f))
    for _ in 1:2; LDP.logdensity_and_gradient(f, x); end
    n = parse(Int, opt("n", "10"))
    t = @elapsed for _ in 1:n; LDP.logdensity_and_gradient(f, x); end
    @printf("joint model: %d parameters (%s); gradient %.0f ms (mean of %d)\n", LDP.dimension(f), string(jd), 1000t / n, n)
    @printf("hard stop for iteration 100: 100 × 1023 × %.3f s × 1.05 = %.1f h\n", t / n, 100 * 1023 * t / n * 1.05 / 3600)
elseif action == "chain"
    k = parse(Int, args[2])
    g, rm, s = race_model()
    d, lm, lm_std = lap_model()
    jd = JointDrivers(g, d)
    jm = joint_effects(rm, lm, jd; dev)
    δ = parse(Float64, opt("delta", "0.8"))
    wf = opt("warmfrom", "")
    rf = opt("restartfrom", "")
    if !isempty(rf)
        # restartfrom=<tag of a dev = :lap joint fit>: a draw of its chain from[k], the other laps' terms afresh
        dev === :lap || error("restartfrom restarts a dev = :lap fit")
        from = parse.(Int, split(opt("from", "1,2"), ","))
        src = from[mod1(k, length(from))]
        sc = block_chain_k(rf, src)
        nd = size(sc[:σ_a], 1)
        i = k <= length(from) ? nd : nd - 500
        dr = Diomedes.draw_params(sc, i)
        v = Diomedes.joint_resume_values(dr; lap = Diomedes.other_laps_init(d, lm.args.xl))
        init = Turing.InitFromParams(v)
        ad = Diomedes.checkpoint_adapted("output/$(rf)_chain$(src)")
        # the old fit's metric by name and length (its model: the tag's x170 setting); the group shifts at
        # about their posterior variance, σ_x² / n over each group's laps
        _, lm_old, _ = lap_model(; x170 = occursin("_x170", rf))
        M0 = Diomedes.joint_metric_from(jm, joint_effects(rm, lm_old, jd; dev), ad.Minv)
        lm_old = nothing; GC.gc()
        jr, _ = Diomedes.varranges(jm)
        if haskey(jr, "lap.ν_x")
            xl = lm.args.xl
            ng = [count(==(g), d.x_group) for g in eachindex(d.group_type)]
            M0[jr["lap.ν_x"]] .= v.lap.σ_x[xl.gt] .^ 2 ./ ng
        end
        external = lap_warm_sampler(M0, ad.ϵ; δ)
        println("joint chain $k (dev = $dev, x170 = $x170): $(jd); other laps $(length(d.x_y)) in $(length(d.group_type)) ",
                "groups (excluded $(get(d.excluded, :suspension, 0)) suspension laps); from draw $i of chain $src of $rf ",
                "(adapted metric, step ", round(ad.ϵ; sigdigits = 3), "), other laps' terms afresh"); flush(stdout)
    elseif !isempty(wf)
        # warmfrom=<tag of a dev = :both joint fit>: chain k's last draw, re-expressed for dev = :lap (each
        # driver in both keeps both effects), and its adapted metric and step size, matched by name
        dev === :lap || error("warmfrom maps a dev = :both fit onto dev = :lap")
        init = Turing.InitFromParams(Diomedes.joint_restart_values(Diomedes.draw_params(block_chain_k(wf, k)), jd))
        ad = Diomedes.checkpoint_adapted("output/$(wf)_chain$(k)")
        M0 = Diomedes.joint_metric_from(jm, joint_effects(rm, lm, jd; dev = :both), ad.Minv)
        external = lap_warm_sampler(M0, ad.ϵ; δ)
        println("joint chain $k (dev = $dev): $(jd); from chain $k of $wf (last draw, adapted metric, step ",
                round(ad.ϵ; sigdigits = 3), ")"); flush(stdout)
    else
        r0 = Diomedes.paceloss_init_values(g, rm; rng = Xoshiro(k), loss_duration = s.loss_duration, era = s.era,
                                           pace_scale = s.pace_scale, age = s.age, big_loss = s.big_loss, slopes = s.slopes,
                                           dev = s.dev, race_mean = s.race_mean, circ = s.circ, track = s.track, walk = s.walk,
                                           walk1 = s.walk1, works = s.works, dinc = s.dinc)
        lc = block_chain_k(LAP_TAG, k)
        # the lap fit's last draw, with the other laps' terms (not in that fit) started from the laps
        l0 = alllaps ? merge(Diomedes.draw_params(lc), Diomedes.other_laps_init(d, lm.args.xl)) : Diomedes.draw_params(lc)
        init = joint_init(r0, l0, jd; incident = true, dev)
        # warm-up from a metric with the lap fit's adapted variances on the lap part (see joint_warm_metric);
        # race_warm=true: the race part (and the shared terms) from the published race fit's chain k
        # (1950–2026), matched by name, instead of a unit metric
        la = Diomedes.checkpoint_adapted("output/$(LAP_TAG)_chain$(k)")
        racew = if opt("race_warm", "false") == "true"
            _, gf = gap_data(RACE_WARM_MODE; io = devnull)
            rmf = paceloss_effects(gf; loss_duration = s.loss_duration, era = s.era, pace_scale = s.pace_scale, age = s.age,
                                   big_loss = s.big_loss, slopes = s.slopes, dev = s.dev, centred_drivers = s.centred_drivers,
                                   driver_ν = s.driver_ν, race_hier = s.race_hier, race_mean = s.race_mean, circ = s.circ,
                                   track = s.track, walk = s.walk, walk1 = s.walk1, works = s.works, dinc = s.dinc, durc = s.durc)
            ra = Diomedes.checkpoint_adapted("output/gap_$(RACE_WARM_MODE)_$(RACE_MODEL)_chain$(k)")
            (rmf, ra.Minv)
        else
            nothing
        end
        M0 = Diomedes.joint_warm_metric(jm, lm_std, la.Minv; race = racew)
        external = lap_warm_sampler(M0, 0.1 * la.ϵ; δ)
        println("joint chain $k (dev = $dev): $(jd); race part from its starting values, lap part from lap chain $k's ",
                "last draw; metric warm on the lap part"); flush(stdout)
    end
    mkpath("output")
    t = @elapsed ch = Diomedes.run_nuts_checkpointed(jm, init, "output/$(tag)_chain$(k)";
                                                     n_samples = parse(Int, opt("draws", "1000")),
                                                     n_adapts = parse(Int, opt("warmup", isempty(wf) && isempty(rf) ? "500" : "300")),
                                                     δ, block = parse(Int, opt("block", "25")), seed = k, progress_log = stdout,
                                                     external)
    println("chain $k: $(round(t / 60; digits = 1)) min, mean leapfrog steps per draw $(round(mean(ch[:n_steps]); digits = 1))")
elseif action == "check"
    # the starting point of chain k: log density by part, and the gradient's largest entries
    k = parse(Int, get(args, 2, "2"))
    g, rm, s = race_model()
    d, lm, lm_std = lap_model()
    jd = JointDrivers(g, d)
    jm = joint_effects(rm, lm, jd; dev)
    r0 = Diomedes.paceloss_init_values(g, rm; rng = Xoshiro(k), loss_duration = s.loss_duration, era = s.era,
                                       pace_scale = s.pace_scale, age = s.age, big_loss = s.big_loss, slopes = s.slopes,
                                       dev = s.dev, race_mean = s.race_mean, circ = s.circ, track = s.track, walk = s.walk,
                                       walk1 = s.walk1, works = s.works, dinc = s.dinc)
    l0 = merge(Diomedes.draw_params(block_chain_k(LAP_TAG, k)), Diomedes.other_laps_init(d, lm.args.xl))
    v = Diomedes.joint_init_values(r0, l0, jd; incident = true, dev)
    DP = Turing.DynamicPPL
    vi = DP.VarInfo(jm)
    vi = last(DP.init!!(jm, vi, Turing.InitFromParams(v), DP.UnlinkAll()))
    @printf("log prior %.1f, log likelihood %.1f\n", DP.getlogprior(vi), DP.getloglikelihood(vi))
    rv = first(DP.evaluate!!(jm, vi))                 # the model's return value at the starting point
    @printf("race part log lik %.1f; lap part log lik %.1f\n",
            DP.loglikelihood(Diomedes.race_given(jm.args.rm, rv.a_race, rv.fage, jd.Sr * rv.sl, rv.oir), v.race),
            DP.loglikelihood(Diomedes.lap_given(jm.args.lm, rv.a_lap, jd.Sl * rv.sl, rv.fage[jm.args.lapage], rv.oil), v.lap))
    xl = lm.args.xl
    println("other laps: ", length(d.x_y), " in ", length(d.group_type), " groups; types ",
            [Diomedes.LAP_TYPES[t] for t in xl.types], "; μ_x ", round.(v.lap.μ_x; digits = 1), "; σ_x ", round.(v.lap.σ_x; digits = 2))
    f = DP.LogDensityFunction(jm, DP.getlogjoint_internal, DP.LinkAll(); adtype = Diomedes.gap_sampler().adtype)
    vil = DP.link!!(deepcopy(vi), jm)
    x = vil[:]
    lp, gr = DP.LogDensityProblems.logdensity_and_gradient(f, x)
    println("linked log density $(round(lp; digits = 1)); gradient finite: $(all(isfinite, gr)); max |grad| $(round(maximum(abs, gr); digits = 1))")
    rows = let pos = 0, rows = Tuple{String,Float64,Int}[]
        for vn in keys(vil)
            n = length(DP.getindex_internal(vil, vn))
            push!(rows, (string(vn), maximum(abs, gr[(pos + 1):(pos + n)]), n)); pos += n
        end
        rows
    end
    sort!(rows; by = r -> -r[2])
    for r in rows[1:min(12, end)]; @printf("  %-22s max |grad| %10.1f (%d)\n", r...); end
elseif action == "combine"
    n = parse(Int, get(args, 2, "4"))
    chs = [block_chain_k(tag, k) for k in 1:n]
    m = minimum(size(c[:σ_a], 1) for c in chs)
    chs = [c[iter = 1:m] for c in chs]
    arr(c, p) = reduce(hcat, [vec(Array(x[p])) for x in c])
    println("$(n) chains × $(m) draws")
    for p in (:σ_a, :τ_r, :τ_l, :τ_inc)
        string(p) in string.(Turing.FlexiChains.parameters(chs[1])) || continue    # τ_r: dev = :both only
        P = arr(chs, p)
        @printf("%-5s %.3f ± %.3f (90%% %.3f to %.3f; R-hat %.3f, ESS %.0f)\n", p, mean(P), std(P), quantile(vec(P), 0.05),
                quantile(vec(P), 0.95), MDT.rhat(reshape(P, size(P)..., 1))[1], MDT.ess(reshape(P, size(P)..., 1))[1])
    end
    g, _, _ = race_model()
    d, _, _ = lap_model()
    jd = JointDrivers(g, d)
    # shared ability of every driver (share of time), centred over them
    A = reduce(vcat, [permutedims(stack(vec(c[:a]))) for c in chs])
    A .-= mean(A; dims = 2)
    out = DataFrame(driver = jd.ids, mean = vec(mean(A; dims = 1)), sd = vec(std(A; dims = 1)),
                    in_race = in.(eachindex(jd.ids), Ref(Set(jd.race_idx))), in_laps = in.(eachindex(jd.ids), Ref(Set(jd.lap_idx))))
    CSV.write("output/$(tag)_shared_drivers.csv", out)
    println("wrote output/$(tag)_shared_drivers.csv")
else
    error("unknown action $action (chain, combine, bench)")
end
