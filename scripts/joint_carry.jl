# Starting values and metric for the joint model from an earlier fit of it on other data (#210). Needs joint_labels.jl.
#
# `start` is one chain's export (output/start_chain<k>.jls): its last draw, adapted variances and step size, by parameter
# name, with a label per entry (`joint_labels`), and the lap drivers' effects and race-walk states worked out. Entries go
# to the same label; new ones start at their variable's median (levels) or 0 (standardised terms), with its median metric.

const CARRY_STD = r"^(race\.|lap\.)?(u|z|e)_"            # standardised terms: a new entry starts at 0

function joint_carry(start, jm; κ0 = 0.7, window = 4)
    rm, lm, jd = jm.args.rm, jm.args.lm, jm.args.jd
    vr, n = Diomedes.varranges(jm)
    lab = joint_labels(rm, lm, jd)
    d, dr, rwk = lm.args.d, lm.args.dr, lm.args.rw.rwk
    V, M = Dict{String, Any}(), fill(NaN, n)
    fresh = String[]
    function put!(q, v, m)
        V[q] = v
        return M[vr[q]] .= m
    end
    by(l, v) = Dict(zip(l, v))
    pick(new, old, v, def) = [get(by(old, v), x, def) for x in new]
    for (q, r) in vr
        q in ("a", "a_l", "l_κ", "lap.t_dr", "lap.τ_dr", "lap.τ_cw", "lap.xt_cr", "lap.τ_cr") && continue
        if !haskey(start.values, q)
            push!(fresh, q); continue
        end
        v, m = start.values[q], start.Minv[q]
        if haskey(lab, q)
            def = occursin(CARRY_STD, q) ? 0.0 : median(v)
            put!(q, pick(lab[q], start.labels[q], v, def), pick(lab[q], start.labels[q], m, median(m)))
        else
            length(m) == length(r) || error("$q: $(length(m)) entries in the start, $(length(r)) here, and no labels")
            put!(q, v, m)
        end
    end
    # drivers: the race part's keep their ability, the lap part's their whole effect in the laps
    a0, ma = start.values["a"], start.Minv["a"]
    put!("a", pick(rm.args.g.competitors, start.ids, a0, 0.0), pick(rm.args.g.competitors, start.ids, ma, median(ma)))
    al = pick(d.competitors, start.lap_ids, start.a_lap, 0.0)
    put!("a_l", al, 0.01)
    race = NamedTuple(Symbol(q[6:end]) => v for (q, v) in V if startswith(q, "race."))
    κend = Diomedes.season_pace_scale(race)[end]
    put!("l_κ", log(κ0 / κend), 0.05)
    # the car's drift: the earlier walk's states, smoothed over `window` races either side within the season
    x = pick(rwk.names, start.walk_names, start.walk, 0.0)
    x = x .- [mean(x[rwk.race .== r]) for r in eachindex(rwk.counts)][rwk.race]
    works = [first(rsplit(s, " "; limit = 2)) for s in rwk.names]
    seas = d.race_season[rwk.race]
    slow = [mean(x[j] for j in max(1, i - window):min(length(x), i + window) if works[j] == works[i] && seas[j] == seas[i]) for i in eachindex(x)]
    ac = al .- mean(al)
    put!("lap.xt_cr", slow .+ lm.args.rw.W * ac, 0.01)
    put!("lap.τ_cr", 0.07, 0.02)
    # each driver-race's pace: the earlier fit's terms, its race-to-race states unsmoothed
    v = NamedTuple(Symbol(q) => y for (q, y) in V)
    nm, nk, ns = length(d.machines), size(d.race_x, 2), length(d.seasons)
    cx = v[Symbol("lap.τ_cx")][repeat(1:nk; inner = nm)] .* Diomedes.center_by(
        v[Symbol("lap.u_cx")], reduce(vcat, [d.mach_season .+ (k - 1) * ns for k in 1:nk]), repeat(Diomedes.lap_mach_counts(d), nk)
    )
    sl = jd.Sl * Diomedes.career_slopes(v.τ_slope, v.u_slope)
    fage = Diomedes.age_curve(v.τ_age, v.e_age, rm.args.age_basis)[jm.args.lapage]
    put!("lap.t_dr", Diomedes.driver_race_means(ac, κ0 .* sl, κ0 .* fage, cx, x, dr, d.race_x), 0.003)
    put!("lap.τ_dr", 0.2, 0.002); put!("lap.τ_cw", 0.2, 0.005)
    # the other laps' terms from the laps themselves: their groups change with the data (which laps are neutralised)
    xl = lm.args.xl
    if xl !== nothing
        o = Diomedes.other_laps_init(d, xl)
        nl, ng = [count(==(t), xl.xt) for t in eachindex(xl.types)], [count(==(g), d.x_group) for g in eachindex(d.group_type)]
        put!("lap.σ_x", o.σ_x, 1 ./ nl); put!("lap.μ_x", o.μ_x, o.τ_x .^ 2 ./ xl.ngt); put!("lap.τ_x", o.τ_x, 0.5 ./ xl.ngt)
        put!("lap.a_qx", o.a_qx, 20 ./ nl); put!("lap.a_lx", o.a_lx, 10 ./ nl)
        put!("lap.ν_x", o.ν_x, o.σ_x[xl.gt] .^ 2 ./ ng)
    end
    if haskey(vr, "lap.lπ_r") && !haskey(start.values, "lap.lπ_r")       # each race's loss share and size: from the shared ones
        for (q, a, b, m) in (("lap.lπ_r", "lap.a_π", "lap.β_track_π", 0.06), ("lap.lλ_r", "lap.a_λ", "lap.β_track_λ", 0.015))
            put!(q, V[a] .+ d.race_track * V[b], m)
        end
        put!("lap.τ_rl", [0.8, 0.4], [0.005, 0.003])
        filter!(!in(("lap.lπ_r", "lap.lλ_r", "lap.τ_rl")), fresh)
    end
    if haskey(vr, "lap.κπ_r") && !haskey(start.values, "lap.κπ_r")       # each race's slopes on the field pace: from the shared ones
        put!("lap.κπ_r", fill(V["lap.κ_fp"][1], length(d.races)), 0.1); put!("lap.κλ_r", fill(V["lap.κ_fp"][2], length(d.races)), 0.01)
        put!("lap.τ_κr", [0.4, 0.1], [0.004, 0.0003])
        filter!(!in(("lap.κπ_r", "lap.κλ_r", "lap.τ_κr")), fresh)
    end
    for q in fresh
        r = vr[q]
        occursin("tc", q) || error("no starting value for $q")
        q == "lap.τ_tc" ? put!(q, fill(0.15, length(r)), 0.05) : put!(q, zeros(length(r)), 0.1)
    end
    all(isfinite, M) && all(>(0), M) || error("the metric isn't filled in")
    vals = (; (Symbol(q) => V[q] for q in keys(vr))...)
    lapother = NamedTuple(p => vals[Symbol("lap.", p)] for p in Diomedes.OTHER_PARAMS if haskey(vals, Symbol("lap.", p)))
    return Diomedes.joint_resume_values(vals; lap = lapother), M
end
