# The joint race + lap fit's site tables (#174): every F1 result on the site comes from this one fit.
# Included by scripts/export_site.jl (`export_site.jl joint [tag]`); needs joint_setup.jl.
#
# The fit (scripts/joint_fit.jl, #128/#170/#210): the race model on 1950–2020 and the lap model on every lap of
# 2021–2026, with one ability per driver (`a`), one age curve, one career slope and one incident offset per
# driver shared by both parts; the lap part has its own pace scale κ_L and a deviation δ_l for drivers in both: a
# driver's lap effect is κ_L·a + δ_l, in % of a lap of 2021–2026. Its chains are read from
# their saved blocks (output/<tag>_chain<k>_block<j>.jls) over the draws all chains have.
#
# Writes docs/src/assets/data/joint/:
#   drivers.csv        every driver: the shared ability a (% of race time, average-season units, centred
#                      over all drivers; negative = faster) with 90% intervals, career slope, incident offset and
#                      the pace / incident / overall split (as the race export's, in a reference race of the race
#                      part), race results (1950–2020) and lap-part races (2021–2026), the lap deviation δ_l and
#                      lap effect κ_L·a + δ_l for drivers with laps
#   ranks.csv          drivers with ≥ 20 races (both parts): P(fastest), P(top 3), P(top 10), rank median and 90%
#   era_ranks.csv      the same drivers' median rank if generations weren't equally good on average: the data can't
#                      tell (#210), so for drifts of ±0.05 and ±0.1 % a decade, in average-season units
#   cars.csv           car-seasons, `part` race (1950–2020: total, chassis / engine / residual / works split,
#                      development trend, circuit slopes) or lap (2021–2026: the race-level chassis walk's mean
#                      over the car's laps, centred within season), % of time, negative = faster
#   driver_seasons.csv driver and car parts of each driver-season (`part` race or lap); both relative to the season's
#                      average entrant (weighted by races), draw by draw
#   traffic.csv        seconds behind the car ahead (the two closest bins): the cost by circuit, % of a lap (#125)
#   seasons.csv        the race part's seasons: incident probability π, mean loss λ, pace scale κ
#   walks.csv          the race part's chassis and engine walks
#   track.csv          the race part's track terms
#   age_curve.csv      the shared age curve (race results and lap-part races per age)
#   lap_drivers.csv, lap_cars.csv, peak.csv   the lap part's driver and car tables (tyre management, starts,
#                      circuit slopes, peak pace and consistency)
#   conditions.csv, wet_drivers.csv, wet_cars.csv, wet_races.csv, race_degradation.csv   the lap part's
#                      per-lap conditions terms, as export_site.jl laps_conditions wrote them
#   modes.csv, manifest.json   chains and their mean log density, convergence of every exported quantity

# A joint draw's parameters, split into the shared ones and each part's (prefixes removed)
function split_joint_draw(θ::NamedTuple)
    top, race, lap = Pair{Symbol, Any}[], Pair{Symbol, Any}[], Pair{Symbol, Any}[]
    for (k, v) in pairs(θ)
        n = string(k)
        startswith(n, "race.") ? push!(race, Symbol(n[6:end]) => v) :
            startswith(n, "lap.") ? push!(lap, Symbol(n[5:end]) => v) : push!(top, k => v)
    end
    return (; top...), (; race...), (; lap...)
end

function joint_chains(tag; n = 4)
    blocks(k) = sort(
        filter(f -> occursin(Regex("^\\Q$(tag)_chain$(k)_block\\E\\d+\\.jls\$"), f), readdir("output")),
        by = f -> parse(Int, match(r"_block(\d+)\.jls$", f)[1])
    )
    chs = [reduce(vcat, [Diomedes.block_chain(joinpath("output", f)) for f in blocks(k)]) for k in 1:n if !isempty(blocks(k))]
    m = minimum(size(c[:σ_a], 1) for c in chs)
    return [c[iter = 1:m] for c in chs], m
end

# R-hat and bulk ESS of a draws × quantities matrix (draws ordered i within c, nc chains)
function conv_of(X, nc)
    A = permutedims(reshape(X, size(X, 1) ÷ nc, nc, size(X, 2)), (1, 2, 3))
    r, e = MCMCDiagnosticTools.rhat(A), MCMCDiagnosticTools.ess(A)
    t = MCMCDiagnosticTools.ess(A; kind = :tail)
    ok = .!isnan.(r)                    # a constant (e.g. the works term of a car without one) has no R-hat
    return (;
        max_rhat = round(maximum(r[ok]); digits = 3), min_ess = round(minimum(e[ok]); digits = 1),
        min_tail_ess = round(minimum(t[ok]); digits = 1), over_105 = count(>(1.05), r[ok]), n = count(ok),
    )
end

function export_joint(tag)
    outdir = joinpath(OUT, "joint")
    mkpath(outdir)
    R = joint_race_model()
    all(occursin(tag), ("_scaled", "_x170", "_tcirc", "_dr", "_rl", "_kr", "_one")) || error("$tag: this export is for the model of #210 (scaled, x170, tcirc, dr, rl, kr, one)")
    L = joint_lap_model()
    g, s, d, cnd = R.g, R.s, L.d, L.cnd
    jd = JointDrivers(g, d)
    jm = joint_effects(R.rm, L.lm, jd; dev = :scaled)
    rm2, lm2, lapage = jm.args.rm, jm.args.lm, jm.args.lapage
    chs, ni = joint_chains(tag)
    nc = length(chs)
    ndraw = ni * nc
    println("joint fit $tag: $nc chains × $ni draws; $(jd)"); flush(stdout)

    # ---- shared terms and both parts, one pass over the draws (row k: draw i of chain c, i within c) ----
    sc, cov = season_counts(g), LossCovariates(g, s)
    ncs = cov.n_seasons
    seasons = minimum(g.race_season) .+ (0:(ncs - 1))
    nid, nr, nl = length(jd.ids), length(g.competitors), length(d.competitors)
    nm, nml = length(g.machines), length(d.machines)
    B = rm2.args.age_basis
    cw = cov.cars
    machs = vcat(g.t_mach, g.c_mach)
    nrows_m = [count(==(m), machs) for m in 1:nm]
    rowrace = vcat(g.t_race, g.c_race)
    function carpart(x, rowstate, κr)
        v = zeros(nm)
        for (r, m) in enumerate(machs)
            v[m] += κr[rowrace[r]] * x[rowstate[r]]
        end
        return sum_to_zero_by(v ./ nrows_m, g.mach_season, sc)
    end
    A, SL, OI = zeros(ndraw, nid), zeros(ndraw, nid), zeros(ndraw, nid)       # shared: ability, slope, incident offset
    AC = zeros(ndraw, length(g.age_years))
    DL = zeros(ndraw, length(jd.both))                                          # lap deviations
    lp, ll, lk = zeros(ndraw, ncs), zeros(ndraw, ncs), zeros(ndraw, ncs)
    CX, TR = zeros(ndraw, 3nm), zeros(ndraw, 6)
    WC, WE = zeros(ndraw, length(cw.chassis.prev)), zeros(ndraw, length(cw.engine.prev))
    CH, EN, WK, BM, DV = zeros(ndraw, nm), zeros(ndraw, nm), zeros(ndraw, nm), zeros(ndraw, nm), zeros(ndraw, nm)
    IP = zeros(ndraw, nid)
    # lap part
    rwk = lm2.args.rw.rwk
    Wrel = lm2.args.rw.W
    mc = Diomedes.lap_mach_counts(d)
    lapsof = [findall(==(m), d.mach) for m in eachindex(d.machines)]
    LC, TD, TM, SC, LCX = zeros(ndraw, nml), zeros(ndraw, nl), zeros(ndraw, nml), zeros(ndraw, nml), zeros(ndraw, 3nml)
    bsh = Diomedes.short_blocks(nl, nml)
    SH = zeros(ndraw, 5nl)
    nwc = length(cnd.wetcars)
    WTD, WTC, WR, RD = zeros(ndraw, nl), zeros(ndraw, nml), zeros(ndraw, length(cnd.wetraces)), zeros(ndraw, length(d.races))
    cnames = Diomedes.cond_names(true)
    CND = zeros(ndraw, length(cnames))
    lapscal = (:σ, :β_fp, :τ_wetd, :τ_wetc, :τ_wr, :τ_rd)
    LS = zeros(ndraw, length(lapscal))
    LJ = zeros(ndraw)
    LE, KL = zeros(ndraw, nl), zeros(ndraw)                                    # lap effects κ_L·a + δ, the lap part's scale
    tcirc = lm2.args.ctx.tcirc
    TC = zeros(ndraw, 2length(tcirc))
    SCAL = Dict{String, Vector{Float64}}()
    scal!(k, n, v) = (haskey(SCAL, n) || (SCAL[n] = zeros(ndraw)); SCAL[n][k] = v)
    k = 0
    for c in 1:nc, i in 1:ni
        k += 1
        θ = Diomedes.draw_params(chs[c], i)
        top, θr, θl = split_joint_draw(θ)
        LJ[k] = chs[c][:logjoint][i, 1]
        jq = Diomedes.joint_drivers(θ, jd)
        abar = mean(jq.a)
        A[k, :] = jq.a .- abar
        LE[k, :] = jq.a_lap .- jq.κL * abar
        KL[k] = jq.κL
        sl = career_slopes(top.τ_slope, top.u_slope)
        SL[k, :] = sl
        oi = top.τ_inc .* (top.u_inc .- mean(top.u_inc))
        OI[k, :] = oi
        AC[k, :] = age_curve(top.τ_age, top.e_age, B)
        DL[k, :] = jq.δ
        for (n, v) in (
                ("sigma_a", top.σ_a), ("tau_l", top.τ_l), ("tau_inc", top.τ_inc), ("tau_slope", top.τ_slope),
                ("chassis_step", θr.τ_ch), ("chassis_first", θr.σ0_ch), ("engine_step", θr.τ_en), ("engine_first", θr.σ0_en),
                ("residual_sd", θr.σ_mach), ("ownership_multiplier", exp(θr.δ_own)), ("regulation_multiplier", exp(θr.δ_reg)),
                ("works", θr.β_works), ("tau_dev", θr.τ_dev),
                ("lap_scale", jq.κL), ("driver_race_sd", θl.τ_dr), ("car_race_sd", θl.τ_cw), ("car_drift", θl.τ_cr),
                ("tau_cx_speed", θr.τ_cx[1]), ("tau_cx_rough", θr.τ_cx[2]), ("tau_cx_temp", θr.τ_cx[3]),
            )
            scal!(k, n, v)
        end
        # race part (its own terms, as the race export reads them)
        sπ, sλ = track_shift(θr, cov)
        lp[k, :] = θr.a_π .+ sπ .+ rw_path(θr.τ_π_rw .* θr.e_π_rw)
        ll[k, :] = θr.a_λ .+ sλ .+ rw_path(θr.τ_λ_rw .* θr.e_λ_rw)
        lk[k, :] = rw_path(Diomedes.kappa_steps(θr))
        CX[k, :] = circuit_slopes(θr.τ_cx, θr.u_cx, g, sc)
        TR[k, :] = vcat(θr.β_track_π, θr.β_track_λ)
        DV[k, :] = dev_trends(θr.τ_dev, θr.u_dev, g, sc)
        xc, xe = car_walk_states(θr, cw)
        WC[k, :], WE[k, :] = xc, xe
        κr = race_pace_scale(θr, cov)
        CH[k, :], EN[k, :] = carpart(xc, cw.row_ch, κr), carpart(xe, cw.row_en, κr)
        WK[k, :] = carpart([θr.β_works, 0.0], [w > 0 ? 1 : 2 for w in cw.row_works], κr)
        BM[k, :] = sum_to_zero_by(Diomedes.car_residuals(θr, cov), g.mach_season, sc)
        # incident part, every driver, in the race part's reference race (see export_race)
        πr, λr = Diomedes.race_loss(θr, cov, s.loss_duration, s.era)
        ρ, λ2 = logistic(θr.a_ρ), exp(θr.a_λ + θr.δ_λ2)
        Lbar, λbar = mean(logit.(πr)), exp(mean(log.(λr)))
        IP[k, :] = (logistic.(Lbar .+ oi) .- logistic(Lbar)) .* ((1 - ρ) * λbar + ρ * λ2)
        # lap part: the car-seasons' race-walk means (states relative to the drivers, x = x̃ - W·a_lap)
        alap = jq.a_lap
        TC[k, :] = repeat(θl.η_tr[1:2]; inner = length(tcirc)) .+ Diomedes.traffic_circuit_devs(θl.τ_tc, θl.u_tc, length(tcirc))
        xr = Diomedes.center_by(θl.xt_cr .- Wrel * alap, rwk.race, rwk.counts)
        LC[k, :] = sum_to_zero_by(
            [isempty(lapsof[m]) ? 0.0 : mean(xr[rwk.lap[lapsof[m]]]) for m in eachindex(d.machines)],
            d.mach_season, mc
        )
        TD[k, :] = career_slopes(θl.τ_td, θl.u_td)
        TM[k, :] = θl.τ_tm .* sum_to_zero_by(θl.u_tm, d.mach_season, mc)
        SC[k, :] = θl.τ_sc .* sum_to_zero_by(θl.u_sc, d.mach_season, mc)
        LCX[k, :] = reduce(
            vcat, [
                θl.τ_cx[j] .* sum_to_zero_by(θl.u_cx[((j - 1) * nml + 1):(j * nml)], d.mach_season, mc)
                    for j in 1:size(d.race_x, 2)
            ]
        )
        # peak pace and consistency (#113), drivers: shortfall q, size λ, mean qλ, sd, and the peak
        o = θl.τ_sh[bsh] .* Diomedes.center_by(θl.u_sh, bsh, [nl, nml, nl, nml])
        q = logistic.(θl.a_π .+ o[bsh .== 1]); λ = exp.(θl.a_λ .+ o[bsh .== 3]); E = q .* λ
        SH[k, :] = vcat(q, λ, E, λ .* sqrt.(q .* (2 .- q)), (alap .- mean(alap)) .- (E .- mean(E)))
        WTD[k, :] = θl.τ_wetd .* (θl.u_wetd .- mean(θl.u_wetd))
        WTC[k, :] = Diomedes.wet_scatter(
            θl.τ_wetc .* Diomedes.center_by(θl.u_wetc, Diomedes.wet_car_groups(d, cnd)...),
            cnd.wetcars, nml
        )
        WR[k, :] = θl.τ_wr .* (θl.u_wr .- mean(θl.u_wr))
        RD[k, :] = θl.τ_rd .* (θl.u_rd .- mean(θl.u_rd))
        CND[k, :] = Diomedes.cond_sd(true) .* θl.z_cond
        LS[k, :] = [θl[s] for s in lapscal]
    end
    q(X, p) = [quantile(col, p) for col in eachcol(X)]
    mn(X) = vec(mean(X; dims = 1)); sdv(X) = vec(std(X; dims = 1))
    names_of = merge(
        Dict(r.competitor_id => r.competitor_name for r in eachrow(R.res)),
        Dict(r.competitor_id => r.competitor_name for r in eachrow(L.res))
    )

    # ---- drivers: shared terms, both parts' counts ----
    comps = vcat(g.t_comp, g.c_comp)
    rowseason = vcat(g.race_season[g.t_race], g.race_season[g.c_race])
    lapraces = [length(unique(d.race[d.comp .== c])) for c in eachindex(d.competitors)]
    lapspan(c) = (x = d.rows.season[d.comp .== c]; (minimum(x), maximum(x)))
    rrows, lraces = zeros(Int, nid), zeros(Int, nid)
    fs, ls_ = fill(typemax(Int), nid), fill(typemin(Int), nid)
    for (r, i) in enumerate(jd.race_idx)
        rrows[i] = count(==(r), comps)
        fs[i] = min(fs[i], minimum(rowseason[comps .== r])); ls_[i] = max(ls_[i], maximum(rowseason[comps .== r]))
    end
    for (l, i) in enumerate(jd.lap_idx)
        lraces[i] = lapraces[l]
        a0, b0 = lapspan(l); fs[i] = min(fs[i], a0); ls_[i] = max(ls_[i], b0)
    end
    OV = A .+ IP
    LA = zeros(ndraw, nid)                                   # lap effect κ_L·a + δ_l (drivers with laps), % of a lap
    LA[:, jd.lap_idx] = LE
    dt = DataFrame(
        id = jd.ids, name = [names_of[x] for x in jd.ids], race_rows = rrows, lap_races = lraces,
        rows = rrows .+ lraces, first_season = fs, last_season = ls_,
        mean = mn(A), sd = sdv(A), q05 = q(A, 0.05), q95 = q(A, 0.95),
        slope_mean = mn(SL), slope_sd = sdv(SL),
        incident_mean = mn(OI), incident_q05 = q(OI, 0.05), incident_q95 = q(OI, 0.95),
        pace_part_mean = mn(A), incident_part_mean = mn(IP), incident_part_q05 = q(IP, 0.05),
        incident_part_q95 = q(IP, 0.95), overall_mean = mn(OV), overall_q05 = q(OV, 0.05), overall_q95 = q(OV, 0.95)
    )
    inl = falses(nid); inl[jd.lap_idx] .= true
    inb = falses(nid); inb[jd.both] .= true
    dev = zeros(ndraw, nid); dev[:, jd.both] = DL
    dt.lap_dev_mean = [inb[i] ? mn(dev[:, i:i])[1] : missing for i in 1:nid]
    dt.lap_dev_q05 = [inb[i] ? quantile(dev[:, i], 0.05) : missing for i in 1:nid]
    dt.lap_dev_q95 = [inb[i] ? quantile(dev[:, i], 0.95) : missing for i in 1:nid]
    inr = falses(nid); inr[jd.race_idx] .= true
    dt.part = [inb[i] ? "both" : inr[i] ? "race" : "lap" for i in 1:nid]
    dt.lap_mean = [inl[i] ? mean(LA[:, i]) : missing for i in 1:nid]
    dt.lap_sd = [inl[i] ? std(LA[:, i]) : missing for i in 1:nid]
    sort!(dt, :mean)
    CSV.write(joinpath(outdir, "drivers.csv"), round_floats!(dt))

    # ---- ranks among drivers with ≥ 20 races in either part ----
    nraces = rrows .+ lraces
    elig = findall(>=(20), nraces)
    function ranks(X)
        Rk = zeros(Int, ndraw, length(elig))
        for k in 1:ndraw
            Rk[k, sortperm(X[k, elig])] .= 1:length(elig)
        end
        return Rk
    end
    Rk, Rp = ranks(OV), ranks(A)
    rt = DataFrame(
        id = jd.ids[elig], name = [names_of[x] for x in jd.ids[elig]], rows = nraces[elig],
        p_top1 = mn(Rk .== 1), p_top3 = mn(Rk .<= 3), p_top10 = mn(Rk .<= 10),
        rank_median = [median(x) for x in eachcol(Rk)], rank_q05 = [quantile(x, 0.05) for x in eachcol(Rk)],
        rank_q95 = [quantile(x, 0.95) for x in eachcol(Rk)],
        p_top1_pace = mn(Rp .== 1), p_top3_pace = mn(Rp .<= 3), p_top10_pace = mn(Rp .<= 10),
        rank_median_pace = [median(x) for x in eachcol(Rp)]
    )
    sort!(rt, :rank_median)
    CSV.write(joinpath(outdir, "ranks.csv"), round_floats!(rt))

    # ---- the ranking if generations differ (#210) ----
    # Adding g·(year of the driver's mean race) to every ability and taking it out of the career slopes leaves the
    # likelihood as it is, so the data say nothing on g. The fit's prior puts it at 0: every generation equally good.
    yr = zeros(nid)
    for (r, i) in enumerate(jd.race_idx)
        yr[i] += sum(rowseason[comps .== r])
    end
    for (l, r, y) in unique(zip(d.comp, d.race, d.rows.season))
        yr[jd.lap_idx[l]] += y
    end
    yr ./= max.(nraces, 1)
    er = DataFrame(id = jd.ids[elig], name = [names_of[x] for x in jd.ids[elig]], mean_year = round.(yr[elig]; digits = 1))
    for (col, g10) in ((:rank_newer_slower_10, 0.1), (:rank_newer_slower_05, 0.05), (:rank_equal, 0.0), (:rank_newer_faster_05, -0.05), (:rank_newer_faster_10, -0.1))
        er[!, col] = [median(x) for x in eachcol(ranks(OV .+ (g10 / 10) .* (yr .- mean(yr[elig]))'))]
    end
    CSV.write(joinpath(outdir, "era_ranks.csv"), round_floats!(sort!(er, :rank_equal)))

    # ---- car-seasons: race part to 2020, lap part from 2021 ----
    TOT = BM .+ CH .+ EN .+ WK
    constr(id, season) = replace(id, Regex("_$(season)\$") => "")
    ct = DataFrame(
        id = g.machines, season = [seasons[x] for x in g.mach_season], part = "race",
        rows = nrows_m, mean = mn(TOT), sd = sdv(TOT), q05 = q(TOT, 0.05), q95 = q(TOT, 0.95),
        chassis_mean = mn(CH), engine_mean = mn(EN), residual_mean = mn(BM), works_mean = mn(WK),
        dev_mean = mn(DV), dev_sd = sdv(DV)
    )
    for (j, n) in enumerate(cov.circuits.x_names)
        X = CX[:, ((j - 1) * nm + 1):(j * nm)]
        ct[!, Symbol(n, "_mean")], ct[!, Symbol(n, "_sd")] = mn(X), sdv(X)
    end
    lseason = [d.seasons[x] for x in d.mach_season]
    # each car-season's works (its chassis walk, #95): follows a team across renames
    ct.works = [first(rsplit(cw.chassis.names[cw.row_ch[findfirst(==(m), machs)]], " "; limit = 2)) for m in 1:nm]
    cwl = CarWalks(d)
    lt = DataFrame(
        id = d.machines, season = lseason, part = "lap", rows = [length(unique(d.race[lapsof[m]])) for m in 1:nml],
        mean = mn(LC), sd = sdv(LC), q05 = q(LC, 0.05), q95 = q(LC, 0.95),
        works = [first(rsplit(cwl.chassis.names[cwl.row_ch[m]], " "; limit = 2)) for m in 1:nml]
    )
    ct = vcat(ct, lt; cols = :union)
    ct.constructor = [constr(x, y) for (x, y) in zip(ct.id, ct.season)]
    sort!(ct, [:season, :mean])
    CSV.write(
        joinpath(outdir, "cars.csv"), round_floats!(
            select(
                ct, :id, :constructor, :works, :season, :part, :rows,
                Not([:id, :constructor, :works, :season, :part, :rows])
            )
        )
    )

    # ---- seasons (race part) ----
    st = DataFrame(
        season = seasons, races = [count(==(x), g.race_season) for x in seasons],
        pi_mean = mn(logistic.(lp)), pi_q05 = logistic.(q(lp, 0.05)), pi_q95 = logistic.(q(lp, 0.95)),
        lambda_mean = mn(exp.(ll)), lambda_q05 = exp.(q(ll, 0.05)), lambda_q95 = exp.(q(ll, 0.95)),
        kappa_mean = mn(exp.(lk)), kappa_q05 = exp.(q(lk, 0.05)), kappa_q95 = exp.(q(lk, 0.95))
    )
    CSV.write(joinpath(outdir, "seasons.csv"), round_floats!(st))

    # ---- track terms, walks, age curve ----
    names_t = cov.circuits.track_names
    labels = Dict(:tight => "Walls (tight score 1 vs 0)", :mixed => "Mixed race (vs dry)", :wet => "Wet race (vs dry)")
    tt = DataFrame(term = string.(names_t), label = [labels[n] for n in names_t], share = mn(cov.circuits.track))
    for (col, off) in ((:pi_odds, 0), (:lambda_mult, 3))
        E = exp.(TR[:, off .+ (1:3)])
        tt[!, Symbol(col, "_mean")], tt[!, Symbol(col, "_q05")], tt[!, Symbol(col, "_q95")] = mn(E), q(E, 0.05), q(E, 0.95)
    end
    CSV.write(joinpath(outdir, "track.csv"), round_floats!(tt))
    wt = DataFrame()
    for (family, ws, W) in (("chassis", cw.chassis, WC), ("engine", cw.engine, WE))
        parts = split.(ws.names)
        append!(
            wt, DataFrame(
                family = family, walk = first.(parts), season = parse.(Int, last.(parts)),
                mean = mn(W), q05 = q(W, 0.05), q95 = q(W, 0.95), own_change = Bool.(ws.own), reg_change = Bool.(ws.reg)
            )
        )
    end
    CSV.write(joinpath(outdir, "walks.csv"), round_floats!(wt))
    lap_age_races = zeros(Int, length(g.age_years))
    for (c, r, b) in unique(zip(d.comp, d.race, d.abin))
        b > 0 && (lap_age_races[lapage[b]] += 1)
    end
    CSV.write(
        joinpath(outdir, "age_curve.csv"),
        round_floats!(
            DataFrame(
                age = g.age_years, race_rows = Int.(g.age_rows), lap_races = lap_age_races,
                mean = mn(AC), q05 = q(AC, 0.05), q95 = q(AC, 0.95)
            )
        )
    )

    # ---- driver-seasons: race part (κ × (a + career terms)) and lap part (κ_L·(a + career terms) + δ_l), each less the
    # season's mean over its entries (weighted by races), so 0 is the season's average entrant (#210) ----
    K = exp.(lk)
    qs(x) = (mean(x), quantile(x, 0.05), quantile(x, 0.95))
    ds = DataFrame(
        driver = String[], name = String[], season = Int[], part = String[], car = String[], constructor = String[],
        rows = Int[], driver_mean = Float64[], driver_q05 = Float64[], driver_q95 = Float64[],
        car_mean = Float64[], car_q05 = Float64[], car_q95 = Float64[],
        total_mean = Float64[], total_q05 = Float64[], total_q95 = Float64[]
    )
    # race part: each pair's career terms averaged over its rows (rm2's career rows, on the joint age centre)
    cr = rm2.args.career_rows.rows
    dm = Dict{Tuple{Int, Int}, Int}()
    for (x, m) in zip(comps, machs)
        dm[(x, m)] = get(dm, (x, m), 0) + 1
    end
    keys_dm = collect(keys(dm))
    pidx = Dict(p => j for (j, p) in enumerate(keys_dm))
    rowpair = [pidx[(x, m)] for (x, m) in zip(comps, machs)]
    H = zeros(ndraw, length(keys_dm))
    for k in 1:ndraw
        hk = driver_offsets(cr, AC[k, :], SL[k, jd.race_idx])
        for (r, p) in enumerate(rowpair)
            H[k, p] += hk[r]
        end
    end
    H ./= [dm[p] for p in keys_dm]'
    DP = [K[:, g.mach_season[m]] .* (A[:, jd.race_idx[x]] .+ H[:, pj]) for (pj, (x, m)) in enumerate(keys_dm)]
    function centre!(D, season, w)          # less the season's weighted mean, draw by draw
        for s in unique(season)
            i = findall(==(s), season)
            m = sum(w[j] .* D[j] for j in i) ./ sum(w[i])
            foreach(j -> D[j] .-= m, i)
        end
        return D
    end
    centre!(DP, [g.mach_season[m] for (_, m) in keys_dm], [dm[p] for p in keys_dm])
    for (pj, (x, m)) in enumerate(keys_dm)
        si = g.mach_season[m]
        dpart = DP[pj]
        push!(
            ds, (
                g.competitors[x], names_of[g.competitors[x]], seasons[si], "race", g.machines[m],
                constr(g.machines[m], seasons[si]), dm[(x, m)], qs(dpart)..., qs(TOT[:, m])..., qs(dpart .+ TOT[:, m])...,
            )
        )
    end
    # lap part: the driver's lap effect plus career terms over its laps (lm2's agec, on the joint age centre)
    fl = AC[:, lapage]
    lpairs = unique(zip(d.comp, d.mach))
    lidx = [findall(j -> d.comp[j] == l && d.mach[j] == m, eachindex(d.y)) for (l, m) in lpairs]
    LP = map(zip(lpairs, lidx)) do ((l, m), idx)          # the career terms are the same on all of a season's laps
        j, i = first(idx), jd.lap_idx[l]
        LA[:, i] .+ KL .* ((d.abin[j] > 0 ? fl[:, d.abin[j]] : zeros(ndraw)) .+ SL[:, i] .* lm2.args.d.agec[j])
    end
    centre!(LP, [d.mach_season[m] for (_, m) in lpairs], [length(unique(d.race[idx])) for idx in lidx])
    for (pj, (l, m)) in enumerate(lpairs)
        idx, dpart = lidx[pj], LP[pj]
        push!(
            ds, (
                d.competitors[l], names_of[d.competitors[l]], lseason[m], "lap", d.machines[m],
                constr(d.machines[m], lseason[m]), length(unique(d.race[idx])), qs(dpart)..., qs(LC[:, m])...,
                qs(dpart .+ LC[:, m])...,
            )
        )
    end
    sort!(ds, [:name, :season, :car])
    CSV.write(joinpath(outdir, "driver_seasons.csv"), round_floats!(ds))

    # ---- lap part: drivers, cars, peak pace, conditions ----
    lname = [names_of[x] for x in d.competitors]
    ldt = DataFrame(
        id = d.competitors, name = lname, laps = [count(==(l), d.comp) for l in 1:nl], races = lapraces,
        mean = mn(LA[:, jd.lap_idx]), sd = sdv(LA[:, jd.lap_idx]),
        tyre_mean = mn(TD), tyre_sd = sdv(TD), in_race = [i in Set(jd.both) for i in jd.lap_idx]
    )
    CSV.write(joinpath(outdir, "lap_drivers.csv"), round_floats!(sort!(ldt, :mean)))
    lct = DataFrame(
        id = d.machines, constructor = [constr(x, y) for (x, y) in zip(d.machines, lseason)], season = lseason,
        laps = [length(lapsof[m]) for m in 1:nml], mean = mn(LC), sd = sdv(LC),
        tyre_mean = mn(TM), tyre_sd = sdv(TM), starts = [count(==(m), d.s_mach) for m in 1:nml],
        start_mean = mn(SC), start_sd = sdv(SC)
    )
    for (j, n) in enumerate(d.race_x_names)
        X = LCX[:, ((j - 1) * nml + 1):(j * nml)]
        lct[!, Symbol(n, "_mean")], lct[!, Symbol(n, "_sd")] = mn(X), sdv(X)
    end
    CSV.write(joinpath(outdir, "lap_cars.csv"), round_floats!(sort!(lct, :mean)))
    col(X, j) = X[:, ((j - 1) * nl + 1):(j * nl)]
    pt = DataFrame(
        driver = d.competitors, name = lname, laps = [count(==(l), d.comp) for l in 1:nl],
        peak = mn(col(SH, 5)), peak_sd = sdv(col(SH, 5)), mean_pace = mn(LA[:, jd.lap_idx] .- mean(LA[:, jd.lap_idx]; dims = 2)),
        short_mean = mn(col(SH, 3)), short_mean_sd = sdv(col(SH, 3)), short_sd = mn(col(SH, 4)), short_sd_sd = sdv(col(SH, 4)),
        short_freq = mn(col(SH, 1)), short_size = mn(col(SH, 2))
    )
    CSV.write(joinpath(outdir, "peak.csv"), round_floats!(sort!(pt, :peak)))
    tt = DataFrame(
        circuit = repeat(tcirc, 2), gap = repeat(["under 0.5 s", "0.5 to 1 s"]; inner = length(tcirc)), mean = mn(TC), sd = sdv(TC),
        q05 = q(TC, 0.05), q95 = q(TC, 0.95),
        laps = [count(==(length(lm2.args.ctx.tnames) + j), lm2.args.ctx.tbin[:, end]) for j in 1:size(TC, 2)]
    )
    CSV.write(joinpath(outdir, "traffic.csv"), round_floats!(tt))
    nocomma(x) = replace(x, ", " => "; ", "," => ";")    # docs/src/assets/figures.js splits rows on every comma
    clab = Dict(k => (gr, lab, u) for (k, gr, lab, u) in vcat(COND_LABELS, COND_LABELS_OPT))
    cdt = DataFrame(term = String[], group = String[], label = String[], unit = String[], mean = Float64[], sd = Float64[])
    for (j, n) in enumerate(cnames)
        key = "cond[$n]"
        haskey(clab, key) && push!(cdt, (key, nocomma.(clab[key])..., mean(CND[:, j]), std(CND[:, j])))
    end
    for (j, n) in enumerate(lapscal)
        key = string(n)
        haskey(clab, key) && push!(cdt, (key, nocomma.(clab[key])..., mean(LS[:, j]), std(LS[:, j])))
    end
    CSV.write(joinpath(outdir, "conditions.csv"), round_floats!(cdt))
    wl(m) = count(j -> d.mach[j] == m && cnd.wet[j] > 0, eachindex(d.y))
    wd(l) = count(j -> d.comp[j] == l && cnd.wet[j] > 0, eachindex(d.y))
    CSV.write(
        joinpath(outdir, "wet_drivers.csv"),
        round_floats!(sort!(DataFrame(id = d.competitors, name = lname, wet_laps = wd.(1:nl), mean = mn(WTD), sd = sdv(WTD)), :mean))
    )
    CSV.write(
        joinpath(outdir, "wet_cars.csv"),
        round_floats!(
            sort!(
                DataFrame(
                    id = d.machines[cnd.wetcars], wet_laps = wl.(cnd.wetcars), mean = mn(WTC[:, cnd.wetcars]),
                    sd = sdv(WTC[:, cnd.wetcars])
                ), :mean
            )
        )
    )
    evname = Dict(r.event_id => nocomma(r.event_name) for r in eachrow(L.res))
    CSV.write(
        joinpath(outdir, "wet_races.csv"),
        round_floats!(
            DataFrame(
                id = d.races[cnd.wetraces], name = [evname[x] for x in d.races[cnd.wetraces]],
                wet_laps = [count(j -> d.race[j] == r && cnd.wet[j] > 0, eachindex(d.y)) for r in cnd.wetraces],
                mean = mn(WR), sd = sdv(WR)
            )
        )
    )
    CSV.write(
        joinpath(outdir, "race_degradation.csv"),
        round_floats!(
            DataFrame(
                id = d.races, name = [evname[x] for x in d.races], laps = [count(==(r), d.race) for r in eachindex(d.races)],
                mean = mn(RD), sd = sdv(RD)
            )
        )
    )

    # ---- chains and convergence ----
    lj = [mean(LJ[((c - 1) * ni + 1):(c * ni)]) for c in 1:nc]
    CSV.write(joinpath(outdir, "modes.csv"), round_floats!(DataFrame(chain = 1:nc, mean_logjoint = lj)))
    lapA = LA[:, jd.lap_idx]
    groups = (;
        drivers = conv_of(A, nc), lap_deviations = conv_of(DL, nc), slopes = conv_of(SL, nc),
        incident_offsets = conv_of(OI, nc), age_curve = conv_of(AC, nc), race_cars = conv_of(TOT, nc),
        race_walks = conv_of(hcat(WC, WE), nc), race_seasons = conv_of(hcat(lp, ll, lk), nc),
        race_circuits = conv_of(CX, nc), lap_drivers = conv_of(lapA, nc), lap_cars = conv_of(LC, nc),
        lap_tyres_starts = conv_of(hcat(TD, TM, SC), nc), lap_circuits = conv_of(LCX, nc), peak = conv_of(SH, nc),
        wet = conv_of(hcat(WTD, WTC[:, cnd.wetcars], WR), nc), race_degradation = conv_of(RD, nc),
        conditions = conv_of(hcat(CND, LS), nc), overall = conv_of(hcat(OV, IP), nc),
        car_split = conv_of(hcat(CH, EN, BM, DV), nc), track = conv_of(TR, nc), traffic = conv_of(TC, nc),
        driver_seasons = conv_of(hcat(reduce(hcat, DP), reduce(hcat, LP)), nc),
        scalars = conv_of(reduce(hcat, values(SCAL)), nc),
        mean_pace = conv_of(LA[:, jd.lap_idx] .- mean(LA[:, jd.lap_idx]; dims = 2), nc),
    )
    divs = sum(count(chs[c][:numerical_error] .> 0) for c in 1:nc)
    write_manifest(
        outdir, (;
            model = "joint race + lap model (src/joint.jl, #128, #210): race part $(JOINT_RACE_MODEL) on " *
                "$(first(seasons))–$(last(seasons)), lap part on every lap of $(first(d.seasons))–$(last(d.seasons)); shared " *
                "driver ability, age curve, career slopes and incident offsets; the lap part's own pace scale, lap deviations for " *
                "drivers in both, and one pace per driver and race",
            fit = tag, chains = nc, draws_per_chain = ni, mean_logjoint_by_chain = round.(lj; digits = 1),
            race_data = "F1 $(first(seasons))–$(last(seasons)), Jolpica API, all classified finishers and retirements from 1996 as partial gaps",
            lap_data = "F1 $(first(d.seasons))–$(last(d.seasons)), every lap (Jolpica lap times, reconciled pit stops; " *
                "conditions from FastF1 and OpenF1): $(length(d.races)) races, $(nl) drivers, $(length(d.y)) clean " *
                "laps, $(length(d.x_y)) other laps (pit, safety-car, restart) and $(length(d.s_y)) starts; " *
                "$(get(d.excluded, :suspension, 0)) red-flag suspension laps left out",
            drivers = (; total = nid, race = nr, lap = nl, both = length(jd.both)),
            scalars = NamedTuple(
                Symbol(n) => (; mean = r4(mean(v)), q05 = r4(quantile(v, 0.05)), q95 = r4(quantile(v, 0.95)))
                    for (n, v) in sort(collect(SCAL); by = first)
            ),
            circuit_covariate_sd = NamedTuple(
                Symbol(n) => r4(std(cov.circuits.x_raw[:, j]))
                    for (j, n) in enumerate(cov.circuits.x_names)
            ),
            lap_races_by_season = NamedTuple(Symbol(string(y)) => length(unique(d.race[d.rows.season .== y])) for y in d.seasons),
            convergence = (;
                max_rhat = maximum(v.max_rhat for v in values(groups)),
                min_ess = minimum(v.min_ess for v in values(groups)), divergences = divs, groups,
            ),
            exported_by = "scripts/export_site.jl joint",
        )
    )
    println(
        "wrote $outdir: $(nrow(dt)) drivers, $(nrow(ct)) car-seasons, $(nrow(ds)) driver-seasons; ",
        "R-hat ≤ $(maximum(v.max_rhat for v in values(groups))), ESS ≥ $(minimum(v.min_ess for v in values(groups)))"
    )
    for (k, v) in pairs(groups)
        println("  ", rpad(k, 18), v)
    end
    return
end
