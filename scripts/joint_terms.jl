# What a draw of the joint model (`dev = :scaled`, #210) says about each row of its data: means, noise and losses, for
# known-answer tests (joint_sim.jl) and held-out scoring (#120). Include after `using Diomedes`.
# θ is nested as the model's parameters are: (; a, a_l, …, race = (; …), lap = (; …)).
using LogExpFunctions: logistic, logit, logaddexp
import Random

"A chain's flat draw (`draw_params`) as the nested NamedTuple."
function nest_draw(θ)
    part(p) = NamedTuple(Symbol(string(k)[(length(p) + 1):end]) => v for (k, v) in pairs(θ) if startswith(string(k), p))
    return (; (k => v for (k, v) in pairs(θ) if !occursin('.', string(k)))..., race = part("race."), lap = part("lap."))
end

"The terms both parts share: age curve, career slopes, incident offsets, the lap part's scale."
function shared_terms(θ, jm)
    jd = jm.args.jd
    return (;
        fage = Diomedes.age_curve(θ.τ_age, θ.e_age, jm.args.rm.args.age_basis), sl = Diomedes.career_slopes(θ.τ_slope, θ.u_slope),
        oi = θ.τ_inc .* (θ.u_inc .- mean(θ.u_inc)), κL = Diomedes.season_pace_scale(θ.race)[end] * exp(θ.l_κ),
    )
end

"The race part's rows (timed, then lapped): mean (the race's level included), incident probability, routine and big mean loss, big share, noise."
function race_row_terms(θ, jm)
    rm, jd = jm.args.rm, jm.args.jd
    g, cov, t = rm.args.g, rm.args.cov, shared_terms(θ, jm)
    ψ = merge(θ.race, (; a_comp = θ.a))
    # development and circuit slopes from the model's own columns: `_row_means` would rebuild them from the rows left in a
    # held-out fit, centred otherwise, and can't when a race has none
    μt, μc = Diomedes._row_means(Base.structdiff(ψ, NamedTuple{(:τ_dev, :τ_cx)}), g, Diomedes.season_counts(g), cov)
    κ, rows, races = Diomedes.race_pace_scale(θ.race, cov), rm.args.career_rows.rows, vcat(g.t_race, g.c_race)
    sc, dev = Diomedes.season_counts(g), rm.args.dev_rows
    h = κ[races] .* Diomedes.driver_offsets(rows, t.fage, jd.Sr * t.sl) .+
        Diomedes.dev_trends(θ.race.τ_dev, θ.race.u_dev, g, sc)[dev.mach] .* dev.posc .+
        Diomedes.circuit_offsets(Diomedes.circuit_slopes(θ.race.τ_cx, θ.race.u_cx, g, sc), rm.args.circ_rows)
    h = h .- [mean(h[races .== r]) for r in eachindex(g.races)][races]        # as every term, relative to the race's mean
    πr, λr = Diomedes.race_loss(θ.race, cov, rm.args.loss_duration, rm.args.era)
    return (;
        μ = vcat(μt, μc) .+ h, q = logistic.(logit.(πr[races]) .+ (jd.Sr * t.oi)[vcat(g.t_comp, g.c_comp)]),
        λ = λr[races], ρ = logistic(θ.race.a_ρ), λ2 = exp(θ.race.a_λ + θ.race.δ_λ2), θ.race.σ,
    )
end

"The driver-races' prior means m[d, r] and the cars' drift states, given the lap part's parameters."
function lap_race_means(θ, jm)
    lm, jd = jm.args.lm, jm.args.jd
    d, dr, rw, t, l = lm.args.d, lm.args.dr, lm.args.rw, shared_terms(θ, jm), θ.lap
    nm, nk, ns, mc = length(d.machines), size(d.race_x, 2), length(d.seasons), Diomedes.lap_mach_counts(d)
    rw.Ws === nothing || error("career terms in the walk's share: not handled")
    a = θ.a_l .- mean(θ.a_l)
    xr = Diomedes.center_by(l.xt_cr .- rw.W * a, rw.rwk.race, rw.rwk.counts)
    cx = l.τ_cx[repeat(1:nk; inner = nm)] .*
        Diomedes.center_by(l.u_cx, reduce(vcat, [d.mach_season .+ (k - 1) * ns for k in 1:nk]), repeat(mc, nk))
    return Diomedes.driver_race_means(a, t.κL .* (jd.Sl * t.sl), t.κL .* t.fage[jm.args.lapage], cx, xr, dr, d.race_x), xr
end

"""
The lap part's rows. `clean`, `start` and `other`: each row's location `e` (its mean less the shortfall it is measured from),
noise σ, loss probability q and mean λ. Per driver-race of `inc`: its incident probability π, and per race the incidents'
mean sizes λI1, λI2 and their big share ρI.
"""
function lap_row_terms(θ, jm)
    lm, jd = jm.args.lm, jm.args.jd
    l, D = θ.lap, Diomedes
    (; d, ctx, cond, xl, inc, dr) = lm.args
    nc, nm, nk, nr, mc = length(d.competitors), length(d.machines), size(d.race_x, 2), length(d.races), D.lap_mach_counts(d)
    z = zeros(nc)
    td, tm = D.career_slopes(l.τ_td, l.u_td), l.τ_tm .* D.center_by(l.u_tm, d.mach_season, mc)
    ηt = isempty(ctx.tcirc) ? l.η_tr : vcat(l.η_tr, D.traffic_circuit_devs(l.τ_tc, l.u_tc, length(ctx.tcirc)))
    φ = l.β_fp .+ l.τ_fp .* D.center_by(l.u_fp, d.mach_season, mc)
    cv = vcat(D.cond_sd(ctx.short) .* l.z_cond, l.τ_rd .* (l.u_rd .- mean(l.u_rd)))
    gw, cwn = D.wet_car_groups(d, cond)
    wv = vcat(D.wet_scatter(l.τ_wetc .* D.center_by(l.u_wetc, gw, cwn), cond.wetcars, nm), l.τ_wetd .* (l.u_wetd .- mean(l.u_wetd)))
    isempty(cond.wetraces) || (wv = vcat(wv, D.wet_scatter(l.τ_wr .* (l.u_wr .- mean(l.u_wr)), cond.wetraces, nr)))
    f0, cx0 = zeros(length(d.age_years)), zeros(nm * nk)
    h, hb = D.lap_h(z, zeros(nm), l.β, z, zeros(nm), l.η, td, tm, f0, cx0, l.t_dr, ηt, φ, cv, wv, dr.cells, ctx, cond, d)
    bsh = D.short_blocks(nc, nm)
    sh = l.τ_sh[bsh] .* D.center_by(l.u_sh, bsh, [nc, nm, nc, nm])
    πr, λr = logistic.(l.a_π .+ d.race_track * l.β_track_π), exp.(l.a_λ .+ d.race_track * l.β_track_λ)
    haskey(l, :lπ_r) && ((πr, λr) = (logistic.(l.lπ_r), exp.(l.lλ_r)))          # each race its own (`raceloss`)
    κ = haskey(l, :κπ_r) ? vcat(l.κπ_r, l.κλ_r) : l.κ_fp           # and its own slopes on the field pace (`racekappa`)
    N = length(d.y)
    e, q, λ = zeros(N), zeros(N), zeros(N)
    for j in 1:N
        r, c, m = d.race[j], d.comp[j], d.mach[j]
        f, xb = ctx.fpace ? ctx.fp[j] : 0.0, logit(πr[r]) + sh[c] + sh[nc + m]
        λb = λr[r] * exp(sh[nc + nm + c] + sh[2nc + nm + m])
        cq, cλ = cond.on ? D.cond_short(cv, cond, j) : (0.0, 0.0)
        q[j], λ[j] = logistic(xb + κ[D.κ_row(κ, 1, r)] * f + cq), λb * exp(κ[D.κ_row(κ, 2, r)] * f + cλ)
        e[j] = l.γ[r] + l.δ[r] * d.fracc[j] + h[j] - hb[r] - logistic(xb) * λb
    end
    haskey(l, :u_sd) && error("per-driver start effects: not handled")
    sc, ns = l.τ_sc .* D.center_by(l.u_sc, d.mach_season, mc), length(d.s_y)
    μs = D.start_mu(l.γ1, z, zeros(nm), z, sc, l.g1, f0, cx0, l.t_dr, dr.cells, d)
    νx = haskey(l, :ν_x) ? l.ν_x : l.μ_x[xl.gt] .+ l.τ_x[xl.gt] .* l.u_x
    μx = D.other_lap_mu(l.γ, z, zeros(nm), l.t_dr, νx, xl, d)
    oil = jd.Sl * shared_terms(θ, jm).oi
    return (;
        clean = (; e, σ = fill(l.σ, N), q, λ), start = (; e = μs, σ = fill(l.σ1, ns), q = fill(logistic(l.a_π1), ns), λ = fill(exp(l.a_λ1), ns)),
        other = (; e = μx, σ = l.σ_x[xl.xt], q = logistic.(l.a_qx[xl.xt]), λ = exp.(l.a_lx[xl.xt])),
        inc = (; π = logistic.(l.a_πi .+ oil[inc.comp]), λI1 = exp(l.a_λi) .* inc.laps, λI2 = exp(l.a_λi + get(l, :δ_λi, 0.0)) .* inc.laps, ρI = haskey(l, :a_ρi) ? logistic(l.a_ρi) : 0.5),
    )
end

"The log likelihood of the joint model's data from the row terms: equal to the model's own (checked in joint_sim.jl)."
function rows_loglik(θ, jm)
    g, (; d, inc), D = jm.args.rm.args.g, jm.args.lm.args, Diomedes
    r, nt = race_row_terms(θ, jm), length(jm.args.rm.args.g.y)
    race = sum(D.pacebig_logpdf(g.y[i] - r.μ[i], r.σ, r.q[i], r.λ[i], r.ρ, r.λ2) for i in 1:nt)
    race += sum(D.pacebig_loginterval(g.lo[i] - m, g.hi[i] - m, r.σ, r.q[nt + i], r.λ[nt + i], r.ρ, r.λ2) for (i, m) in enumerate(r.μ[(nt + 1):end]); init = 0.0)
    L = lap_row_terms(θ, jm)
    s0, S = 0.0, fill(-Inf, length(inc.comp))
    for (seg, y, grp, rc) in ((L.clean, d.y, inc.gc, d.race), (L.start, d.s_y, inc.gs, d.s_race), (L.other, d.x_y, inc.go, d.x_race)), j in eachindex(y)
        x = y[j] - seg.e[j]
        v = D.paceloss_logpdf(x, seg.σ[j], seg.q[j], seg.λ[j])
        s0 += v
        S[grp[j]] = logaddexp(S[grp[j]], D.paceinc_logpdf(x, seg.σ[j], seg.q[j], seg.λ[j], L.inc.λI1[rc[j]], L.inc.λI2[rc[j]], L.inc.ρI) - v)
    end
    return race, s0 + sum(logaddexp(log1p(-L.inc.π[k]), log(L.inc.π[k]) + S[k] - log(inc.n[k])) for k in eachindex(S))
end
