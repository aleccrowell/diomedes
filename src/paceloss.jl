# Pace + loss noise (#9): two independent sources of variation around the
# expected gap μ.
#
#     y = μ + ε + L,   ε ~ Normal(0, σ)          small symmetric pace noise
#                      L = 0 with prob 1 - π     clean race
#                      L ~ Exponential(mean λ)   with prob π: time lost to an
#                                                incident (slower only)
#
# L can only make a result slower. That matches incidents (spins, damage, slow
# stops), which the symmetric Student-t could only approximate. π and λ may
# vary by race, e.g. with race duration or era (see `paceloss_effects`).
#
# With residual x = y - μ:
#   density  f(x) = (1-π)·φ_σ(x) + π·EMG(x),
#            EMG(x) = (1/λ)·exp(σ²/(2λ²) - x/λ)·Φ(x/σ - σ/λ)   (exponentially modified Gaussian)
#   CDF      F(x) = Φ(x/σ) - π·G(x),   G(x) = exp(σ²/(2λ²) - x/λ)·Φ(x/σ - σ/λ)
# so an interval has probability  F(hi) - F(lo) = D + π·(G(lo) - G(hi)),
# with D = Φ(hi/σ) - Φ(lo/σ). Lapped cars sit in the right tail, where D
# underflows and G must be differenced in log space.

"""
    emg_logkernel(x, σ, λ)

`σ²/(2λ²) - x/λ + log Φ(z)` with `z = x/σ - σ/λ`: log G(x), and the EMG log
density up to `-log λ`. When λ ≪ σ the three terms are huge and nearly cancel
(at λ ~ 1e-11 the naive sum gave a log density of +2.7e7 with NaN gradients,
which trapped NUTS). For z < 0, Φ(z) = erfcx(-z/√2)·exp(-z²/2)/2 cancels them
exactly: the kernel is -x²/(2σ²) + log(erfcx(-z/√2)/2).
"""
function emg_logkernel(x, σ, λ)
    z = x / σ - σ / λ
    return z < 0 ? -x^2 / (2σ^2) + log(erfcx(-z / sqrt(2)) / 2) : σ^2 / (2λ^2) - x / λ + normlogcdf(z)
end

"log G(x), with G as above."
paceloss_logG(x, σ, λ) = emg_logkernel(x, σ, λ)

"""
    paceloss_logpdf(x, σ, π, λ)

Log-density of the residual `x = y - μ` under pace noise + mixture loss.
"""
function paceloss_logpdf(x, σ, π, λ)
    lnorm = normlogpdf(x / σ) - log(σ)
    lemg = -log(λ) + emg_logkernel(x, σ, λ)
    return logaddexp(log1p(-π) + lnorm, log(π) + lemg)
end

"""
    paceloss_loginterval(lo, hi, σ, π, λ)

`log P(lo < x < hi)` for the residual under pace noise + mixture loss, `lo < hi`.

Computed as the mixture of the two components' interval probabilities,
`(1-π)·D + π·P_EMG`, with `D = Φ(hi/σ) - Φ(lo/σ)` and `P_EMG = D + (G(lo) - G(hi))`.
- Right of G's peak, G(lo) > G(hi): both terms of P_EMG are positive, so it is
  summed in log space. This is where lapped cars usually sit.
- Left of the peak, G(lo) ≤ G(hi): P_EMG = D - |G(lo) - G(hi)|. In the far left
  tail both are nearly equal and the difference cancels catastrophically
  (rounding once made it negative, which crashed the step-size search). There
  P_EMG is set to 0 when the cancellation leaves nothing. That is accurate: a
  positive loss shifts mass right, so in the far left P_EMG ≪ D and the
  interval probability is dominated by (1-π)·D.
"""
function paceloss_loginterval(lo, hi, σ, π, λ)
    logD = logdiffΦ(lo / σ, hi / σ)
    return logaddexp(log1p(-π) + logD, log(π) + log_pemg(lo, hi, σ, λ, logD))
end

"log P_EMG(lo < x < hi) for loss mean `λ`, given `logD = log(Φ(hi/σ) - Φ(lo/σ))` (see above)."
function log_pemg(lo, hi, σ, λ, logD)
    lGlo, lGhi = paceloss_logG(lo, σ, λ), paceloss_logG(hi, σ, λ)
    if lGlo > lGhi
        return logaddexp(logD, lGlo + log1mexp(lGhi - lGlo))
    else
        r = lGhi + log1mexp(lGlo - lGhi) - logD          # log(|G(lo) - G(hi)| / D)
        return r < 0 ? logD + log1mexp(r) : oftype(logD, -Inf)
    end
end

log_emg_pdf(x, σ, λ) = -log(λ) + emg_logkernel(x, σ, λ)

"""
    pacebig_logpdf(x, σ, π, λ, ρ, λ2)
    pacebig_loginterval(lo, hi, σ, π, λ, ρ, λ2)

Pace + loss noise with a **two-component incident loss** (#16): an incident
(probability π) costs Exponential(mean λ) with probability 1 - ρ, or a big loss
Exponential(mean λ2 > λ) with probability ρ (repairs, long stops, many laps
down):
    f(x) = (1-π)·φ_σ(x) + π·[(1-ρ)·EMG(x; λ) + ρ·EMG(x; λ2)].
With ρ → 0 these reduce to `paceloss_logpdf` / `paceloss_loginterval`.
"""
function pacebig_logpdf(x, σ, π, λ, ρ, λ2)
    lnorm = normlogpdf(x / σ) - log(σ)
    lloss = logaddexp(log1p(-ρ) + log_emg_pdf(x, σ, λ), log(ρ) + log_emg_pdf(x, σ, λ2))
    return logaddexp(log1p(-π) + lnorm, log(π) + lloss)
end

function pacebig_loginterval(lo, hi, σ, π, λ, ρ, λ2)
    logD = logdiffΦ(lo / σ, hi / σ)
    lloss = logaddexp(log1p(-ρ) + log_pemg(lo, hi, σ, λ, logD), log(ρ) + log_pemg(lo, hi, σ, λ2, logD))
    return logaddexp(log1p(-π) + logD, log(π) + lloss)
end

"""
    paceloss_loglik(γ, z_comp, σ_comp, z_mach, σ_mach, σ, πr, λr, κr, g::GapData, season_counts)

Log-likelihood of `paceloss_effects`: per-row means as in `gap_loglik`
(field-centred race intercepts, sum-to-zero effects), pace noise `σ`, and
per-race incident probability `πr[race]` and mean loss `λr[race]`. `κr` is a
per-race pace scale (`nothing` = 1): μ = γ + κ·(c - c̄) with c = driver + car.
"""
function paceloss_loglik(γ, z_comp, σ_comp, z_mach, σ_mach, σ, πr, λr, κr, g, season_counts)
    a = σ_comp .* sum_to_zero(z_comp)
    b = σ_mach .* sum_to_zero_by(z_mach, g.mach_season, season_counts)
    ct = a[g.t_comp] .+ b[g.t_mach]
    cc = a[g.c_comp] .+ b[g.c_mach]
    T = promote_type(eltype(ct), eltype(γ), typeof(σ), eltype(πr), eltype(λr),
                     κr === nothing ? Float64 : eltype(κr))
    csum, n = zeros(T, length(γ)), zeros(Int, length(γ))
    for (c, r) in zip(ct, g.t_race); csum[r] += c; n[r] += 1; end
    for (c, r) in zip(cc, g.c_race); csum[r] += c; n[r] += 1; end
    cbar = csum ./ max.(n, 1)
    k(r) = κr === nothing ? one(T) : κr[r]
    ll = zero(T)
    for i in eachindex(g.y)
        r = g.t_race[i]
        ll += paceloss_logpdf(g.y[i] - (γ[r] + k(r) * (ct[i] - cbar[r])), σ, πr[r], λr[r])
    end
    for i in eachindex(g.lo)
        r = g.c_race[i]
        μ = γ[r] + k(r) * (cc[i] - cbar[r])
        ll += paceloss_loginterval(g.lo[i] - μ, g.hi[i] - μ, σ, πr[r], λr[r])
    end
    return ll
end

# Value and gradient of a scalar function of 4 arguments via ForwardDiff duals.
const FD = ReverseDiff.ForwardDiff
@inline function value_grad4(f, a, b, c, d)
    D = FD.Dual{Nothing}
    r = f(D(a, 1.0, 0.0, 0.0, 0.0), D(b, 0.0, 1.0, 0.0, 0.0), D(c, 0.0, 0.0, 1.0, 0.0),
          D(d, 0.0, 0.0, 0.0, 1.0))
    return FD.value(r), FD.partials(r)
end

# Value and gradient of a scalar function of N arguments via ForwardDiff duals.
@inline function value_gradN(f, xs::Vararg{Real,N}) where {N}
    D = FD.Dual{Nothing}
    duals = ntuple(i -> D(xs[i], ntuple(j -> Float64(i == j), N)...), N)
    r = f(duals...)
    return FD.value(r), FD.partials(r)
end

# A row's incident probability: the race's, shifted on the logit scale by the
# driver's incident offset (#101) if the model has one.
row_π(πr, r, πd, d) = πd === nothing ? πr[r] : logistic(logit(πr[r]) + πd[d])

# Scatter ∂ℓ/∂π_row into the race's π and the driver's offset (#101): with
# π_row = logistic(logit(π_r) + o_d), ∂π_row/∂o_d = π_row(1 - π_row) and
# ∂π_row/∂π_r = π_row(1 - π_row) / (π_r(1 - π_r)).
@inline function scatter_π!(dπ, dπd, p, πr, r, πd, d)
    if πd === nothing
        dπ[r] += p
    else
        q = row_π(πr, r, πd, d)
        w = p * q * (1 - q)
        dπ[r] += w / (πr[r] * (1 - πr[r]))
        dπd[d] += w
    end
end

# R(u) = 1/(√π·erfcx(u)) - u, so that d log erfcx(u)/du = -2R(u). Directly the
# difference cancels for large u (λ ≪ σ in the EMG); there it comes from erfc's
# continued fraction, √π·erfcx(u) = 1/(u + (1/2)/(u + 1/(u + (3/2)/(u + …)))), whose
# tail after the first u is R (#102).
@inline function erfcx_tail(u, E)
    u <= 4 && return 1 / (sqrt(π) * E) - u
    t = u
    for k in 60:-1:2
        t = u + (k / 2) / t
    end
    return 0.5 / t
end

# `emg_logkernel(x, σ, λ)` and its (x, σ, λ) derivatives by hand (#102), along the same
# two branches so the numerics match the dual-number derivatives: for z < 0 through
# log erfcx (stable as λ → 0), else through log Φ(z).
@inline function emg_logkernel_grad(x, σ, λ)
    z = x / σ - σ / λ
    zx, zσ, zλ = 1 / σ, -x / σ^2 - 1 / λ, σ / λ^2
    if z < 0
        u = -z / sqrt(2)
        E = erfcx(u)
        m = sqrt(2) * erfcx_tail(u, E)                   # d log erfcx(-z/√2) / dz
        return -x^2 / (2σ^2) + log(E / 2), -x / σ^2 + m * zx, x^2 / σ^3 + m * zσ, m * zλ
    else
        lc = normlogcdf(z)
        m = exp(normlogpdf(z) - lc)                     # d log Φ(z) / dz
        return σ^2 / (2λ^2) - x / λ + lc, -1 / λ + m * zx, σ / λ^2 + m * zσ, -σ^2 / λ^3 + x / λ^2 + m * zλ
    end
end

# Value and (μ, σ, π, λ) derivatives of `paceloss_logpdf(y - μ, σ, π, λ)` (#102), all in
# closed form: the pace-noise and EMG components, then the mixture over π, with
# lq = (log(1 - π), log π) computed once per call site. With four-argument duals the
# per-row derivatives were most of a lap-model gradient.
@inline function paceloss_row_vg(y, μ, σ, π, λ, lq = (log1p(-π), log(π)))
    x = y - μ
    z = x / σ
    a = normlogpdf(z) - log(σ)
    K, Kx, Kσ, Kλ = emg_logkernel_grad(x, σ, λ)
    e = K - log(λ)
    # ℓ = log((1-π)·e^a + π·e^e); w the weight of the smaller term
    l1, l2 = lq[1] + a, lq[2] + e
    t = exp(-abs(l1 - l2))
    ℓ = max(l1, l2) + log1p(t)
    w = t / (1 + t)
    u1 = l1 >= l2 ? 1 - w : w
    u2 = 1 - u1
    return ℓ, u1 * z / σ - u2 * Kx, u1 * (z^2 - 1) / σ + u2 * Kσ, u2 / π - u1 / (1 - π), u2 * (Kλ - 1 / λ)
end

# ---- an incident added to a pace + loss row (the joint model's lap part, #128) ----
#
# y - μ = ε + L + I: pace noise ε ~ N(0, σ), the lap's own loss L ~ q·Exp(λs), and an incident
# I ~ Exp(λI) (mean λI), routine (λI1) or, with share ρ, big (λI2). For one incident size,
#     g(λI) = (1 - q)·EMG(λI) + q·H,   H = (λI·EMG(λI) - λs·EMG(λs)) / (λI - λs)
# (H: N ⊗ Exp(λs) ⊗ Exp(λI), the hypoexponential's weighted difference), and
#     f₁ = (1 - ρ)·g(λI1) + ρ·g(λI2).
# The incident sizes are far above the lap's own losses, so λI ≠ λs in practice; the
# weighted difference is taken in whichever order keeps it positive.

"`log EMG(x; σ, λ)` (the pace noise plus an Exp(mean λ) loss) and its (x, σ, λ) derivatives."
@inline function emg_logpdf_grad(x, σ, λ)
    K, Kx, Kσ, Kλ = emg_logkernel_grad(x, σ, λ)
    return K - log(λ), Kx, Kσ, Kλ - 1 / λ
end

# log g(λI) and its (x, σ, q, λs, λI) derivatives, from the two EMGs (log value, x, σ, λ derivatives)
@inline function _inc_one(Es, EI, q, λs, λI)
    lA, lB = log(λI) + EI[1], log(λs) + Es[1]
    if λI > λs
        lAB = lA + log1mexp(lB - lA); lD = log(λI - λs); sgn = 1.0
    else
        lAB = lB + log1mexp(lA - lB); lD = log(λs - λI); sgn = -1.0
    end
    lH = lAB - lD
    rA, rB = sgn * exp(lA - lAB), sgn * exp(lB - lAB)       # A/(A - B), B/(A - B), with signs
    Hx = rA * EI[2] - rB * Es[2]
    Hσ = rA * EI[3] - rB * Es[3]
    HλI = rA * (1 / λI + EI[4]) - 1 / (λI - λs)
    Hλs = -rB * (1 / λs + Es[4]) + 1 / (λI - λs)
    l, u1, u2 = mix2(log1p(-q) + EI[1], log(q) + lH)
    return l, u1 * EI[2] + u2 * Hx, u1 * EI[3] + u2 * Hσ, u2 / q - u1 / (1 - q), u2 * Hλs, u1 * EI[4] + u2 * HλI
end

"""
    paceinc_row_vg(y, μ, σ, q, λs, λI1, λI2, ρ)

`log f₁` of a pace + loss row with an incident added (see above), and its derivatives in
(μ, σ, q, λs, λI1, λI2, ρ), in closed form.
"""
@inline function paceinc_row_vg(y, μ, σ, q, λs, λI1, λI2, ρ)
    return paceinc_row_vg(y, μ, σ, q, λs, λI1, λI2, ρ, emg_logpdf_grad(y - μ, σ, λs))
end
# with log EMG(x; σ, λs) and its derivatives given (`Es`, from `emg_logpdf_grad`): shared with log f₀
@inline function paceinc_row_vg(y, μ, σ, q, λs, λI1, λI2, ρ, Es)
    x = y - μ
    g1 = _inc_one(Es, emg_logpdf_grad(x, σ, λI1), q, λs, λI1)
    g2 = _inc_one(Es, emg_logpdf_grad(x, σ, λI2), q, λs, λI2)
    l, v1, v2 = mix2(log1p(-ρ) + g1[1], log(ρ) + g2[1])
    return l, -(v1 * g1[2] + v2 * g2[2]), v1 * g1[3] + v2 * g2[3], v1 * g1[4] + v2 * g2[4], v1 * g1[5] + v2 * g2[5],
           v1 * g1[6], v2 * g2[6], v2 / ρ - v1 / (1 - ρ)
end

"""
    paceloss_inc_row_vg(y, μ, σ, q, λs, λI1, λI2, ρ, lq) -> (f₀ partials, f₁ partials)

A row's log f₀ (as `paceloss_row_vg`) and log f₁ (as `paceinc_row_vg`) with their derivatives,
taking the EMG of the row's own loss once for both (#128).
"""
@inline function paceloss_inc_row_vg(y, μ, σ, q, λs, λI1, λI2, ρ, lq = (log1p(-q), log(q)))
    x = y - μ
    z = x / σ
    a = normlogpdf(z) - log(σ)
    Es = emg_logpdf_grad(x, σ, λs)
    l, u1, u2 = mix2(lq[1] + a, lq[2] + Es[1])
    f0 = (l, u1 * z / σ - u2 * Es[2], u1 * (z^2 - 1) / σ + u2 * Es[3], u2 / q - u1 / (1 - q), u2 * Es[4])
    return f0, paceinc_row_vg(y, μ, σ, q, λs, λI1, λI2, ρ, Es)
end

"`log f₁` of the residual `x = y - μ` with an incident added (see `paceinc_row_vg`), generic (any number type)."
function paceinc_logpdf(x, σ, q, λs, λI1, λI2, ρ)
    Es = -log(λs) + emg_logkernel(x, σ, λs)
    function g(λI)
        EI = -log(λI) + emg_logkernel(x, σ, λI)
        lA, lB = log(λI) + EI, log(λs) + Es
        lH = (λI > λs ? lA + log1mexp(lB - lA) - log(λI - λs) : lB + log1mexp(lA - lB) - log(λs - λI))
        return logaddexp(log1p(-q) + EI, log(q) + lH)
    end
    return logaddexp(log1p(-ρ) + g(λI1), log(ρ) + g(λI2))
end

# Value and (μ, σ, π, λ, ρ, λ2) derivatives of one row of the big-loss model:
# `pacebig_logpdf(y - μ, …)` for a timed row, `pacebig_loginterval(lo - μ, hi - μ, …)`
# for a lapped one (#102). Only the three components (pace noise, the two EMGs)
# carry duals, over (μ, σ, loss mean); the mixture over π and ρ is differentiated
# in closed form. With all six arguments as duals this was ~2/3 of a gradient.
# log(e^l1 + e^l2) and the two terms' weights, with one exp and one log1p (#108)
@inline function mix2(l1, l2)
    l1 == -Inf && l2 == -Inf && return -Inf, NaN, NaN
    t = exp(-abs(l1 - l2))
    w = t / (1 + t)                              # the smaller term's weight, kept exact (not 1 - w)
    return max(l1, l2) + log1p(t), (l1 >= l2 ? (1 - w, w) : (w, 1 - w))...
end

@inline function pacebig_row_vg(y, lo, hi, interval::Bool, μ, σ, π, λ, ρ, λ2,
                                lq = (log1p(-π), log(π)), lρ = (log1p(-ρ), log(ρ)))
    if interval
        D = FD.Dual{Nothing}
        μd, σd, λd, λ2d = D(μ, 1.0, 0.0, 0.0), D(σ, 0.0, 1.0, 0.0), D(λ, 0.0, 0.0, 1.0), D(λ2, 0.0, 0.0, 1.0)
        l, h = lo - μd, hi - μd
        A = logdiffΦ(l / σd, h / σd)
        E1, E2 = log_pemg(l, h, σd, λd, A), log_pemg(l, h, σd, λ2d, A)
        a, e1, e2 = FD.value(A), FD.value(E1), FD.value(E2)
        pA, p1, p2 = FD.partials(A), FD.partials(E1), FD.partials(E2)
    else                    # timed rows in closed form, as `paceloss_row_vg` (#108)
        x = y - μ
        z = x / σ
        a, pA = normlogpdf(z) - log(σ), (z / σ, (z^2 - 1) / σ, 0.0)
        K1, K1x, K1σ, K1λ = emg_logkernel_grad(x, σ, λ)
        K2, K2x, K2σ, K2λ = emg_logkernel_grad(x, σ, λ2)
        e1, p1 = K1 - log(λ), (-K1x, K1σ, K1λ - 1 / λ)
        e2, p2 = K2 - log(λ2), (-K2x, K2σ, K2λ - 1 / λ2)
    end
    # loss part B = log((1-ρ)·e^E1 + ρ·e^E2), weights w1 + w2 = 1; lρ = (log(1-ρ), log ρ)
    B, w1, w2 = mix2(lρ[1] + e1, lρ[2] + e2)
    wp(w, q) = w == 0 ? 0.0 : w * q          # a zero-weight component's partials may be non-finite
    finite_B = B > -Inf
    dBμ = finite_B ? wp(w1, p1[1]) + wp(w2, p2[1]) : 0.0
    dBσ = finite_B ? wp(w1, p1[2]) + wp(w2, p2[2]) : 0.0
    dBλ, dBλ2 = finite_B ? (wp(w1, p1[3]), wp(w2, p2[3])) : (0.0, 0.0)
    dBρ = finite_B ? w2 / ρ - w1 / (1 - ρ) : 0.0      # e^(E2-B) - e^(E1-B)
    # row: ℓ = log((1-π)·e^A + π·e^B); lq = (log(1-π), log π)
    ℓ, u1, u2 = mix2(lq[1] + a, lq[2] + B)
    finite_B || ((u1, u2) = (1.0, 0.0))
    dμ = wp(u1, pA[1]) + u2 * dBμ
    dσ = wp(u1, pA[2]) + u2 * dBσ
    dπ = u2 / π - u1 / (1 - π)                         # e^(B-ℓ) - e^(A-ℓ)
    return ℓ, dμ, dσ, dπ, u2 * dBλ, u2 * dBρ, u2 * dBλ2
end

# Per-row values and derivatives with the big-loss component (#16): as
# paceloss_row_grads, plus scalar derivatives for ρ and λ2. `πd`: per-driver
# logit offsets on π (#101), or nothing; their derivatives come back in dπd.
function pacebig_row_grads(st, σ, πr, λr, ρ, λ2, g; πd = nothing)
    dμt, dμc = zeros(length(st.μt)), zeros(length(st.μc))
    dπ, dλ = zeros(length(πr)), zeros(length(λr))
    dπd = πd === nothing ? nothing : zeros(length(πd))
    val, dσ, dρ, dλ2 = 0.0, 0.0, 0.0, 0.0
    for i in eachindex(st.μt)
        r = g.t_race[i]
        v, pμ, pσ, pπ, pλ, pρ, pλ2 = pacebig_row_vg(g.y[i], 0.0, 0.0, false, st.μt[i], σ,
                                                    row_π(πr, r, πd, g.t_comp[i]), λr[r], ρ, λ2)
        val += v; dμt[i] = pμ; dσ += pσ; dλ[r] += pλ; dρ += pρ; dλ2 += pλ2
        scatter_π!(dπ, dπd, pπ, πr, r, πd, g.t_comp[i])
    end
    for i in eachindex(st.μc)
        r = g.c_race[i]
        v, pμ, pσ, pπ, pλ, pρ, pλ2 = pacebig_row_vg(0.0, g.lo[i], g.hi[i], true, st.μc[i], σ,
                                                    row_π(πr, r, πd, g.c_comp[i]), λr[r], ρ, λ2)
        val += v; dμc[i] = pμ; dσ += pσ; dλ[r] += pλ; dρ += pρ; dλ2 += pλ2
        scatter_π!(dπ, dπd, pπ, πr, r, πd, g.c_comp[i])
    end
    return val, dμt, dμc, dσ, dπ, dλ, dρ, dλ2, dπd
end

# Per-row values and (μ, σ, π, λ) derivatives from 4-component duals, given
# the row means in `st` (from row_means_ab).
function paceloss_row_grads(st, σ, πr, λr, g)
    dμt, dμc = zeros(length(st.μt)), zeros(length(st.μc))
    dπ, dλ = zeros(length(πr)), zeros(length(λr))
    val, dσ = 0.0, 0.0
    for i in eachindex(st.μt)
        r, y = g.t_race[i], g.y[i]
        v, pμ, pσ, pπ, pλ = paceloss_row_vg(y, st.μt[i], σ, πr[r], λr[r])
        val += v; dμt[i] = pμ; dσ += pσ; dπ[r] += pπ; dλ[r] += pλ
    end
    for i in eachindex(st.μc)
        r, lo, hi = g.c_race[i], g.lo[i], g.hi[i]
        v, p = value_grad4((μ, s, q, l) -> paceloss_loginterval(lo - μ, hi - μ, s, q, l),
                           st.μc[i], σ, πr[r], λr[r])
        val += v; dμc[i] = p[1]; dσ += p[2]; dπ[r] += p[3]; dλ[r] += p[4]
    end
    return val, dμt, dμc, dσ, dπ, dλ
end

# Fused reverse rule: per-row derivatives scattered into races and effects (and
# κ) by the shared gap-model pullback.
function ChainRulesCore.rrule(::typeof(paceloss_loglik), γ, z_comp, σ_comp, z_mach, σ_mach, σ, πr, λr,
                              κr, g, season_counts)
    st = gap_row_means(γ, z_comp, σ_comp, z_mach, σ_mach, g, season_counts; κ = κr)
    val, dμt, dμc, dσ, dπ, dλ = paceloss_row_grads(st, σ, πr, λr, g)
    d = gap_effects_pullback(dμt, dμc, st, σ_comp, σ_mach, g, season_counts; κ = κr)
    dκ = κr === nothing ? NoTangent() : d.dκ
    pullback(Δ) = (NoTangent(), Δ .* d.dγ, Δ .* d.dz_comp, Δ * d.dσ_comp, Δ .* d.dz_mach,
                   Δ * d.dσ_mach, Δ * dσ, Δ .* dπ, Δ .* dλ, dκ isa NoTangent ? dκ : Δ .* dκ,
                   NoTangent(), NoTangent())
    return val, pullback
end

"""
    paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv[, big], g::GapData, season_counts)

Log-likelihood of the pace-scale model (#15) with **centred** car effects.
Driver effects `a = σ_comp·(z_comp - mean)` are scaled by the per-race `κr`;
car effects are `b = b_mach - season mean` (their spread by season is set in
the prior, b_mach ~ N(0, σ_mach·κ_season)), so μ = γ + κ·a + b - (field mean).
Centred car effects avoid the ridge between κ_season and the spread of that
season's standardised effects that the non-centred form has; each car-season
has ~30+ results, so its effect is well determined by the data.

`hdrv` (`nothing`, or a value per row: timed rows, then lapped rows) is added
to each row's driver part, κ·(a[driver] + hdrv[row]). It carries the career
terms (#15): the population age curve and per-driver slopes (see
`driver_offsets`).
"""
function paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, g, season_counts)
    return paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, nothing, g, season_counts)
end

# `big` = nothing, or [ρ, λ2] for the two-component incident loss (#16).
paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, big, g, season_counts) =
    _loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, big, nothing, g, season_counts)

# With per-driver incident offsets (#101): `πd` shifts each row's π on the logit
# scale by its driver's offset (see `row_π`). Big-loss models only.
paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, ρ::Real, λ2::Real, πd::AbstractVector, g,
                   season_counts) =
    _loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, [ρ, λ2], πd, g, season_counts)

function _loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, big, πd, g, season_counts)
    a = σ_comp .* sum_to_zero(z_comp)
    b = sum_to_zero_by(b_mach, g.mach_season, season_counts)
    T = promote_type(eltype(a), eltype(b), eltype(γ), typeof(σ), eltype(πr), eltype(λr), eltype(κr),
                     hdrv === nothing ? Float64 : eltype(hdrv), big === nothing ? Float64 : eltype(big),
                     πd === nothing ? Float64 : eltype(πd))
    lpdf(x, r, d) = big === nothing ? paceloss_logpdf(x, σ, row_π(πr, r, πd, d), λr[r]) :
        pacebig_logpdf(x, σ, row_π(πr, r, πd, d), λr[r], big[1], big[2])
    lint(lo, hi, r, d) = big === nothing ? paceloss_loginterval(lo, hi, σ, row_π(πr, r, πd, d), λr[r]) :
        pacebig_loginterval(lo, hi, σ, row_π(πr, r, πd, d), λr[r], big[1], big[2])
    nt = length(g.t_race)
    h(i) = hdrv === nothing ? zero(T) : hdrv[i]
    ct = [κr[g.t_race[i]] * (a[g.t_comp[i]] + h(i)) + b[g.t_mach[i]] for i in eachindex(g.t_race)]
    cc = [κr[g.c_race[i]] * (a[g.c_comp[i]] + h(nt + i)) + b[g.c_mach[i]] for i in eachindex(g.c_race)]
    csum, n = zeros(T, length(γ)), zeros(Int, length(γ))
    for (c, r) in zip(ct, g.t_race); csum[r] += c; n[r] += 1; end
    for (c, r) in zip(cc, g.c_race); csum[r] += c; n[r] += 1; end
    cbar = csum ./ max.(n, 1)
    ll = zero(T)
    for i in eachindex(g.y)
        r = g.t_race[i]
        ll += lpdf(g.y[i] - (γ[r] + ct[i] - cbar[r]), r, g.t_comp[i])
    end
    for i in eachindex(g.lo)
        r = g.c_race[i]
        μ = γ[r] + cc[i] - cbar[r]
        ll += lint(g.lo[i] - μ, g.hi[i] - μ, r, g.c_comp[i])
    end
    return ll
end

# Reverse rule with per-driver incident offsets (#101): as the big-loss rule,
# plus the offsets' gradient.
function ChainRulesCore.rrule(::typeof(paceloss_loglik_cc), γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr,
                              hdrv, ρ::Real, λ2::Real, πd::AbstractVector, g::GapData, season_counts)
    zc = z_comp .- mean(z_comp)
    b = b_mach .- group_means(b_mach, g.mach_season, season_counts)[g.mach_season]
    st = row_means_ab(γ, σ_comp .* zc, b, g; κ = κr, κ_cars = false, hdrv)
    val, dμt, dμc, dσ, dπ, dλ, dρ, dλ2, dπd = pacebig_row_grads(st, σ, πr, λr, ρ, λ2, g; πd)
    d = row_pullback_ab(dμt, dμc, st, g; κ = κr, κ_cars = false, hdrv = hdrv !== nothing)
    dσ_comp = sum(d.da .* zc)
    dz_comp = σ_comp .* (d.da .- mean(d.da))
    db_mach = d.db .- group_means(d.db, g.mach_season, season_counts)[g.mach_season]
    dh = hdrv === nothing ? NoTangent() : d.dh
    pullback(Δ) = (NoTangent(), Δ .* d.dγ, Δ .* dz_comp, Δ * dσ_comp, Δ .* db_mach, Δ * dσ,
                   Δ .* dπ, Δ .* dλ, Δ .* d.dκ, dh isa NoTangent ? dh : Δ .* dh, Δ * dρ, Δ * dλ2,
                   Δ .* dπd, NoTangent(), NoTangent())
    return val, pullback
end
ReverseDiff.@grad_from_chainrules paceloss_loglik_cc(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                     σ_comp::ReverseDiff.TrackedReal, b_mach::ReverseDiff.TrackedArray,
                                                     σ::ReverseDiff.TrackedReal, πr::ReverseDiff.TrackedArray,
                                                     λr::ReverseDiff.TrackedArray, κr::ReverseDiff.TrackedArray,
                                                     hdrv::ReverseDiff.TrackedArray, ρ::ReverseDiff.TrackedReal,
                                                     λ2::ReverseDiff.TrackedReal, πd::ReverseDiff.TrackedArray,
                                                     g::GapData, season_counts::Vector{Int})

function ChainRulesCore.rrule(::typeof(paceloss_loglik_cc), γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr,
                              hdrv, g::GapData, season_counts)
    val, pb = ChainRulesCore.rrule(paceloss_loglik_cc, γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv,
                                   nothing, g, season_counts)
    pullback(Δ) = (d = pb(Δ); (d[1:10]..., d[12], d[13]))     # drop the `big` slot
    return val, pullback
end

function ChainRulesCore.rrule(::typeof(paceloss_loglik_cc), γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr,
                              hdrv, big, g, season_counts)
    zc = z_comp .- mean(z_comp)
    b = b_mach .- group_means(b_mach, g.mach_season, season_counts)[g.mach_season]
    st = row_means_ab(γ, σ_comp .* zc, b, g; κ = κr, κ_cars = false, hdrv)
    if big === nothing
        val, dμt, dμc, dσ, dπ, dλ = paceloss_row_grads(st, σ, πr, λr, g)
        dbig = NoTangent()
    else
        val, dμt, dμc, dσ, dπ, dλ, dρ, dλ2, _ = pacebig_row_grads(st, σ, πr, λr, big[1], big[2], g)
        dbig = [dρ, dλ2]
    end
    d = row_pullback_ab(dμt, dμc, st, g; κ = κr, κ_cars = false, hdrv = hdrv !== nothing)
    dσ_comp = sum(d.da .* zc)
    dz_comp = σ_comp .* (d.da .- mean(d.da))
    db_mach = d.db .- group_means(d.db, g.mach_season, season_counts)[g.mach_season]
    dh = hdrv === nothing ? NoTangent() : d.dh
    pullback(Δ) = (NoTangent(), Δ .* d.dγ, Δ .* dz_comp, Δ * dσ_comp, Δ .* db_mach, Δ * dσ,
                   Δ .* dπ, Δ .* dλ, Δ .* d.dκ, dh isa NoTangent ? dh : Δ .* dh,
                   dbig isa NoTangent ? dbig : Δ .* dbig, NoTangent(), NoTangent())
    return val, pullback
end

# The big-loss component as two scalars, ρ and λ2 (#16). The model passes them
# this way because [ρ, λ2] built from tracked scalars is a Vector of TrackedReal,
# not a TrackedArray, so it matches no binding: ReverseDiff then traces the
# scalar loop over every row, ~30× slower (gradients still correct).
# ---- drivers' typical pace, routine-loss and incident proneness (`jdrv`, #190) ---------------------------------
# Each row's loss probability π_rd = logistic(logit π_r + o_d) (the driver's routine offset, as `dinc`) and big-loss
# share ρ_rd = logistic(logit ρ + b_d) (the driver's incident offset). The row mean is shifted by
#     s_rd = -λ_r·(π_rd·(1 - ρ_rd) - π_r·(1 - ρ)),
# minus the driver's excess expected ordinary loss, so the driver effect is their typical pace including routine
# skew: o_d shapes a driver's stages without moving their mean, and only the big losses (incidents) add to it.
row_ρ(ρ, ρd, d) = logistic(logit(ρ) + ρd[d])

"""
    driver_joint_offsets(z_comp, τ_o, τ_b, c_ao, c_ab, c_ob, u_o, u_b) -> (o, b)

The drivers' routine offsets `o` (logit π) and incident offsets `b` (logit ρ) of `jdrv` (#190), centred across
drivers: with z the drivers' standardised centred pace (z_comp - mean), a Cholesky factor of the correlation of
(z, o, b) with partial correlations c_ao, c_ab, c_ob gives o = τ_o·(c_ao·z + √(1 - c_ao²)·u_o) and
b = τ_b·(c_ab·z + c_ob·√(1 - c_ab²)·u_o + √((1 - c_ab²)(1 - c_ob²))·u_b).
"""
function driver_joint_offsets(z_comp, τ_o, τ_b, c_ao, c_ab, c_ob, u_o, u_b)
    z = z_comp .- mean(z_comp)
    o = τ_o .* (c_ao .* z .+ sqrt(1 - c_ao^2) .* u_o)
    b = τ_b .* (c_ab .* z .+ (c_ob * sqrt(1 - c_ab^2)) .* u_o .+ sqrt((1 - c_ab^2) * (1 - c_ob^2)) .* u_b)
    return o .- mean(o), b .- mean(b)
end
routine_shift(q, πrr, ρq, ρ, λ) = -λ * (q * (1 - ρq) - πrr * (1 - ρ))

paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, ρ::Real, λ2::Real, πd::AbstractVector,
                   ρd::AbstractVector, g, season_counts) =
    _loglik_joint(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, ρ, λ2, πd, ρd, g, season_counts)

function _loglik_joint(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, ρ, λ2, πd, ρd, g, season_counts)
    a = σ_comp .* sum_to_zero(z_comp)
    b = sum_to_zero_by(b_mach, g.mach_season, season_counts)
    T = promote_type(eltype(a), eltype(b), eltype(γ), typeof(σ), eltype(πr), eltype(λr), eltype(κr),
                     hdrv === nothing ? Float64 : eltype(hdrv), typeof(ρ), typeof(λ2), eltype(πd), eltype(ρd))
    nt = length(g.t_race)
    h(i) = hdrv === nothing ? zero(T) : hdrv[i]
    ct = [κr[g.t_race[i]] * (a[g.t_comp[i]] + h(i)) + b[g.t_mach[i]] for i in eachindex(g.t_race)]
    cc = [κr[g.c_race[i]] * (a[g.c_comp[i]] + h(nt + i)) + b[g.c_mach[i]] for i in eachindex(g.c_race)]
    csum, n = zeros(T, length(γ)), zeros(Int, length(γ))
    for (c, r) in zip(ct, g.t_race); csum[r] += c; n[r] += 1; end
    for (c, r) in zip(cc, g.c_race); csum[r] += c; n[r] += 1; end
    cbar = csum ./ max.(n, 1)
    ll = zero(T)
    for i in eachindex(g.y)
        r, d = g.t_race[i], g.t_comp[i]
        q, ρq = row_π(πr, r, πd, d), row_ρ(ρ, ρd, d)
        μ = γ[r] + ct[i] - cbar[r] + routine_shift(q, πr[r], ρq, ρ, λr[r])
        ll += pacebig_logpdf(g.y[i] - μ, σ, q, λr[r], ρq, λ2)
    end
    for i in eachindex(g.lo)
        r, d = g.c_race[i], g.c_comp[i]
        q, ρq = row_π(πr, r, πd, d), row_ρ(ρ, ρd, d)
        μ = γ[r] + cc[i] - cbar[r] + routine_shift(q, πr[r], ρq, ρ, λr[r])
        ll += pacebig_loginterval(g.lo[i] - μ, g.hi[i] - μ, σ, q, λr[r], ρq, λ2)
    end
    return ll
end

# Per-row values and derivatives for `jdrv`: each row through `pacebig_row_vg` at its shifted mean, its own π and
# ρ; the shift's partials (closed form) are chained through the row's mean derivative.
function pacejoint_row_grads(st, σ, πr, λr, ρ, λ2, πd, ρd, g)
    dμt, dμc = zeros(length(st.μt)), zeros(length(st.μc))
    dπ, dλ, dπd, dρd = zeros(length(πr)), zeros(length(λr)), zeros(length(πd)), zeros(length(ρd))
    val, dσ, dρ, dλ2 = 0.0, 0.0, 0.0, 0.0
    lρ0 = ρ * (1 - ρ)
    function row!(i, timed)
        r, d = timed ? (g.t_race[i], g.t_comp[i]) : (g.c_race[i], g.c_comp[i])
        q, ρq, πrr, λ = row_π(πr, r, πd, d), row_ρ(ρ, ρd, d), πr[r], λr[r]
        s = routine_shift(q, πrr, ρq, ρ, λ)
        μ = (timed ? st.μt[i] : st.μc[i]) + s
        v, pμ, pσ, pπ, pλ, pρ, pλ2 = timed ? pacebig_row_vg(g.y[i], 0.0, 0.0, false, μ, σ, q, λ, ρq, λ2) :
                                             pacebig_row_vg(0.0, g.lo[i], g.hi[i], true, μ, σ, q, λ, ρq, λ2)
        val += v
        timed ? (dμt[i] = pμ) : (dμc[i] = pμ)
        dσ += pσ; dλ2 += pλ2
        wq, wρ = q * (1 - q), ρq * (1 - ρq)                  # ∂q/∂o_d, ∂ρq/∂b_d
        # ∂s: q, ρq, π_r (direct), ρ (direct), λ
        sq, sρq, sπ, sρ, sλ = -λ * (1 - ρq), λ * q, λ * (1 - ρ), -λ * πrr, s / λ
        gq = pπ + pμ * sq                                   # ∂ℓ/∂q, through the mixture and the shift
        gρq = pρ + pμ * sρq                                 # ∂ℓ/∂ρq
        dπ[r] += gq * wq / (πrr * (1 - πrr)) + pμ * sπ
        dπd[d] += gq * wq
        dλ[r] += pλ + pμ * sλ
        dρ += gρq * wρ / lρ0 + pμ * sρ
        dρd[d] += gρq * wρ
    end
    for i in eachindex(st.μt); row!(i, true); end
    for i in eachindex(st.μc); row!(i, false); end
    return val, dμt, dμc, dσ, dπ, dλ, dρ, dλ2, dπd, dρd
end

function ChainRulesCore.rrule(::typeof(paceloss_loglik_cc), γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr,
                              hdrv, ρ::Real, λ2::Real, πd::AbstractVector, ρd::AbstractVector, g::GapData, season_counts)
    zc = z_comp .- mean(z_comp)
    b = b_mach .- group_means(b_mach, g.mach_season, season_counts)[g.mach_season]
    st = row_means_ab(γ, σ_comp .* zc, b, g; κ = κr, κ_cars = false, hdrv)
    val, dμt, dμc, dσ, dπ, dλ, dρ, dλ2, dπd, dρd = pacejoint_row_grads(st, σ, πr, λr, ρ, λ2, πd, ρd, g)
    d = row_pullback_ab(dμt, dμc, st, g; κ = κr, κ_cars = false, hdrv = hdrv !== nothing)
    dσ_comp = sum(d.da .* zc)
    dz_comp = σ_comp .* (d.da .- mean(d.da))
    db_mach = d.db .- group_means(d.db, g.mach_season, season_counts)[g.mach_season]
    dh = hdrv === nothing ? NoTangent() : d.dh
    pullback(Δ) = (NoTangent(), Δ .* d.dγ, Δ .* dz_comp, Δ * dσ_comp, Δ .* db_mach, Δ * dσ,
                   Δ .* dπ, Δ .* dλ, Δ .* d.dκ, dh isa NoTangent ? dh : Δ .* dh, Δ * dρ, Δ * dλ2,
                   Δ .* dπd, Δ .* dρd, NoTangent(), NoTangent())
    return val, pullback
end
ReverseDiff.@grad_from_chainrules paceloss_loglik_cc(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                     σ_comp::ReverseDiff.TrackedReal, b_mach::ReverseDiff.TrackedArray,
                                                     σ::ReverseDiff.TrackedReal, πr::ReverseDiff.TrackedArray,
                                                     λr::ReverseDiff.TrackedArray, κr::ReverseDiff.TrackedArray,
                                                     hdrv::ReverseDiff.TrackedArray, ρ::ReverseDiff.TrackedReal,
                                                     λ2::ReverseDiff.TrackedReal, πd::ReverseDiff.TrackedArray,
                                                     ρd::ReverseDiff.TrackedArray, g::GapData, season_counts::Vector{Int})

function paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, ρ::Real, λ2::Real, g, season_counts)
    return paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv, [ρ, λ2], g, season_counts)
end

function ChainRulesCore.rrule(::typeof(paceloss_loglik_cc), γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr,
                              hdrv, ρ::Real, λ2::Real, g::GapData, season_counts)
    val, pb = ChainRulesCore.rrule(paceloss_loglik_cc, γ, z_comp, σ_comp, b_mach, σ, πr, λr, κr, hdrv,
                                   [ρ, λ2], g, season_counts)
    pullback(Δ) = (d = pb(Δ); (d[1:10]..., d[11][1], d[11][2], d[12], d[13]))   # split the `big` slot
    return val, pullback
end

# With the big-loss component (#16), with and without career offsets.
ReverseDiff.@grad_from_chainrules paceloss_loglik_cc(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                     σ_comp::ReverseDiff.TrackedReal, b_mach::ReverseDiff.TrackedArray,
                                                     σ::ReverseDiff.TrackedReal, πr::ReverseDiff.TrackedArray,
                                                     λr::ReverseDiff.TrackedArray, κr::ReverseDiff.TrackedArray,
                                                     hdrv::Nothing, ρ::ReverseDiff.TrackedReal, λ2::ReverseDiff.TrackedReal,
                                                     g::GapData, season_counts::Vector{Int})
ReverseDiff.@grad_from_chainrules paceloss_loglik_cc(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                     σ_comp::ReverseDiff.TrackedReal, b_mach::ReverseDiff.TrackedArray,
                                                     σ::ReverseDiff.TrackedReal, πr::ReverseDiff.TrackedArray,
                                                     λr::ReverseDiff.TrackedArray, κr::ReverseDiff.TrackedArray,
                                                     hdrv::ReverseDiff.TrackedArray, ρ::ReverseDiff.TrackedReal,
                                                     λ2::ReverseDiff.TrackedReal, g::GapData, season_counts::Vector{Int})

# With and without career offsets (uncompiled tapes only; see gap_loglik).
ReverseDiff.@grad_from_chainrules paceloss_loglik_cc(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                     σ_comp::ReverseDiff.TrackedReal, b_mach::ReverseDiff.TrackedArray,
                                                     σ::ReverseDiff.TrackedReal, πr::ReverseDiff.TrackedArray,
                                                     λr::ReverseDiff.TrackedArray, κr::ReverseDiff.TrackedArray,
                                                     hdrv::Nothing, g::GapData, season_counts::Vector{Int})
ReverseDiff.@grad_from_chainrules paceloss_loglik_cc(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                     σ_comp::ReverseDiff.TrackedReal, b_mach::ReverseDiff.TrackedArray,
                                                     σ::ReverseDiff.TrackedReal, πr::ReverseDiff.TrackedArray,
                                                     λr::ReverseDiff.TrackedArray, κr::ReverseDiff.TrackedArray,
                                                     hdrv::ReverseDiff.TrackedArray, g::GapData,
                                                     season_counts::Vector{Int})

# Uncompiled tapes only (see gap_loglik); one binding without and one with a pace scale.
ReverseDiff.@grad_from_chainrules paceloss_loglik(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                  σ_comp::ReverseDiff.TrackedReal, z_mach::ReverseDiff.TrackedArray,
                                                  σ_mach::ReverseDiff.TrackedReal, σ::ReverseDiff.TrackedReal,
                                                  πr::ReverseDiff.TrackedArray, λr::ReverseDiff.TrackedArray,
                                                  κr::Nothing, g::GapData, season_counts::Vector{Int})
ReverseDiff.@grad_from_chainrules paceloss_loglik(γ::ReverseDiff.TrackedArray, z_comp::ReverseDiff.TrackedArray,
                                                  σ_comp::ReverseDiff.TrackedReal, z_mach::ReverseDiff.TrackedArray,
                                                  σ_mach::ReverseDiff.TrackedReal, σ::ReverseDiff.TrackedReal,
                                                  πr::ReverseDiff.TrackedArray, λr::ReverseDiff.TrackedArray,
                                                  κr::ReverseDiff.TrackedArray, g::GapData,
                                                  season_counts::Vector{Int})

"""
Regulation regimes chosen a priori for changes plausibly affecting incident
frequency or time lost per incident (first season of each regime):

    1950 long races (500 km / 3 h)       1984 refuelling banned (turbo era)
    1958 races cut to 300 km / 2 h       1989 turbos banned; safety car from 1993
    1961 1.5 L formula                   1994 refuelling returns, driver aids banned
    1966 3.0 L formula                   2010 refuelling banned again
                                         2014 hybrid power units
"""
const REGIME_STARTS = [1950, 1958, 1961, 1966, 1984, 1989, 1994, 2010, 2014]

"""
    LossCovariates(g::GapData; circuits = nothing, durc = false)
    LossCovariates(g::GapData, spec)

Race-level covariates for the loss component: standardised log race duration
(winner's time), and three era groupings of the race's season: decade,
regulation regime (`REGIME_STARTS`), and season index (for a random walk).
With `circuits` (a table like `circuit_table()`), also the race's circuit
covariates (`RaceCircuits`, #81). The second form takes a model spec (see
`model_spec`) and reads `circuit_table()` when the model has circuit terms.

With `durc = true` (model token `durc`, #154) the standardised log duration is
centred within each season: 66 % of its variance over 1950–2026 is between seasons
(winner's times fell from about 159 min in 1950 to about 93 now), which the era
walks on π and λ also carry, so β_dur traded against them (r ≈ −0.6). Centred, β_dur
measures a race longer or shorter than its season's norm, and the walks keep the
season-level change.
"""
struct LossCovariates
    log_duration::Vector{Float64}   # standardised log(winner's race minutes)
    decade::Vector{Int}             # 1 = earliest decade in the data
    n_decades::Int
    regime::Vector{Int}             # index into REGIME_STARTS
    n_regimes::Int
    season::Vector{Int}             # 1 = earliest season in the data
    n_seasons::Int
    mach_season::Vector{Int}        # season index (as `season`) of each machine level
    circuits::Union{Nothing,RaceCircuits}   # circuit covariates (#81), if given
    cars::Union{Nothing,CarWalks}           # chassis and engine walks (#95), if given
end
LossCovariates(g::GapData, spec) =
    LossCovariates(g; circuits = get(spec, :surf, false) ? wrc_surface_circuits(g) :
                                 get(spec, :circ, false) || get(spec, :track, false) ? circuit_table() : nothing,
                   cars = get(spec, :walk, false) ? car_table() : nothing, durc = get(spec, :durc, false),
                   duration = get(spec, :km, false) ? wrc_stage_km(g) : nothing)
# `duration`: a per-race length to use in place of the winner's time (WRC stage km, `km`, #82)
function LossCovariates(g::GapData; circuits = nothing, cars = nothing, durc::Bool = false, duration = nothing)
    ld = log.(duration === nothing ? g.race_minutes : duration)
    lds = (ld .- mean(ld)) ./ std(ld)
    if durc         # centred within season, on the same (all-race) scale
        sm = Dict(s => mean(lds[g.race_season .== s]) for s in unique(g.race_season))
        lds = lds .- [sm[s] for s in g.race_season]
    end
    decades = g.race_season .÷ 10
    d0 = minimum(decades)
    regime = [searchsortedlast(REGIME_STARTS, s) for s in g.race_season]
    s0 = minimum(g.race_season)
    data_seasons = sort(unique(g.race_season))         # GapData.mach_season indexes these
    return LossCovariates(lds, decades .- d0 .+ 1, maximum(decades) - d0 + 1,
                          regime, length(REGIME_STARTS),
                          g.race_season .- s0 .+ 1, maximum(g.race_season) - s0 + 1,
                          data_seasons[g.mach_season] .- s0 .+ 1,
                          circuits === nothing ? nothing : RaceCircuits(g, circuits),
                          cars === nothing ? nothing : CarWalks(g, cars))
end

const ERA_TERMS = (:none, :decade, :regime, :rw)

# Independent normals N(0, s[i]) as one multivariate distribution (#102). Its
# log density is a few vectorised operations, so through ReverseDiff it costs
# far less than `arraydist(Normal.(0, s))`, which tracks every element
# (centred car effects: ~13 ms and ~65k allocations less per gradient).
# A subtype of AbstractMvNormal so the samplers' transforms treat it as
# unconstrained (Bijectors maps that type to the identity).
struct IndepNormal{T<:AbstractVector{<:Real}} <: Turing.Distributions.AbstractMvNormal
    s::T
end
Base.length(d::IndepNormal) = length(d.s)
Turing.Distributions._logpdf(d::IndepNormal, x::AbstractVector{<:Real}) =
    -sum(log, d.s) - sum(abs2.(x ./ d.s)) / 2 - length(x) * log(2π) / 2
Turing.Distributions._rand!(rng::AbstractRNG, d::IndepNormal, x::AbstractVector{<:Real}) =
    (x .= randn(rng, length(x)) .* d.s; x)
Turing.Distributions.mean(d::IndepNormal) = zeros(eltype(d.s), length(d.s))
Turing.Distributions.var(d::IndepNormal) = abs2.(d.s)

# Independent standard normals on R^n (#102), the same density as
# `filldist(Normal(), n)`. That one sums its elements' log densities one by one
# (`sum(abs2, x)`), so ReverseDiff records a scalar instruction per element
# (~4.7 ms per gradient for the 2,727 circuit slopes); `sum(abs2.(x))` is two
# array instructions. An AbstractMvNormal subtype: an identity transform.
struct StdNormalVec <: Turing.Distributions.AbstractMvNormal
    n::Int
end
Base.length(d::StdNormalVec) = d.n
Turing.Distributions._logpdf(d::StdNormalVec, x::AbstractVector{<:Real}) = -sum(abs2.(x)) / 2 - d.n * log(2π) / 2
Turing.Distributions._rand!(rng::AbstractRNG, d::StdNormalVec, x::AbstractVector{<:Real}) = (x .= randn(rng, length(x)); x)
Turing.Distributions.mean(d::StdNormalVec) = zeros(d.n)
Turing.Distributions.var(d::StdNormalVec) = ones(d.n)

# Independent N(μ, s) with scalar μ and s (#102), as `filldist(Normal(μ, s), n)`
# (the race intercepts), vectorised for the same reason.
struct IsoNormalVec{T<:Real,S<:Real} <: Turing.Distributions.AbstractMvNormal
    μ::T
    s::S
    n::Int
end
Base.length(d::IsoNormalVec) = d.n
Turing.Distributions._logpdf(d::IsoNormalVec, x::AbstractVector{<:Real}) =
    -sum(abs2.(x .- d.μ)) / (2 * d.s^2) - d.n * (log(d.s) + log(2π) / 2)
Turing.Distributions._rand!(rng::AbstractRNG, d::IsoNormalVec, x::AbstractVector{<:Real}) =
    (x .= d.μ .+ d.s .* randn(rng, length(x)); x)
Turing.Distributions.mean(d::IsoNormalVec) = fill(d.μ, d.n)
Turing.Distributions.var(d::IsoNormalVec) = fill(d.s^2, d.n)

# Independent half-normals N⁺(0, s) on [0, ∞)^n (#128), the same density as
# `filldist(truncated(Normal(0, s); lower = 0), n)`. That one links element by element, so under
# ReverseDiff the value is a vector of tracked scalars, not a tracked array: indexing it per row
# (a scale per lap type, on 18,000 laps) put every row's likelihood on the tape as scalars and
# missed the fused rules (the joint model's gradient took 2.5 s, not ~0.2). Linked by a broadcast
# log, so the value is one tracked array.
struct HalfNormalVec{S<:Real} <: Turing.Distributions.ContinuousMultivariateDistribution
    s::S
    n::Int
end
Base.length(d::HalfNormalVec) = d.n
Turing.Distributions._logpdf(d::HalfNormalVec, x::AbstractVector{<:Real}) =
    all(>=(0), x) ? -sum(abs2.(x)) / (2 * d.s^2) + d.n * (log(2) - log(d.s) - log(2π) / 2) : oftype(float(d.s), -Inf)
Turing.Distributions._rand!(rng::AbstractRNG, d::HalfNormalVec, x::AbstractVector{<:Real}) =
    (x .= d.s .* abs.(randn(rng, length(x))); x)
Turing.Distributions.insupport(::HalfNormalVec, x::AbstractVector) = all(>=(0), x)
Turing.Distributions.mean(d::HalfNormalVec) = fill(d.s * sqrt(2 / π), d.n)
Turing.Distributions.var(d::HalfNormalVec) = fill(d.s^2 * (1 - 2 / π), d.n)
struct _BExp end             # broadcast exp and log, with their log Jacobians, for the linking
struct _BLog end
(::_BExp)(x) = exp.(x)
(::_BLog)(x) = log.(x)
const _VB = Turing.Bijectors.VectorBijectors
_VB.with_logabsdet_jacobian(::_BExp, x::AbstractVector) = (exp.(x), sum(x))
_VB.with_logabsdet_jacobian(::_BLog, x::AbstractVector) = (y = log.(x); (y, -sum(y)))
_VB.inverse(::_BExp) = _BLog()
_VB.inverse(::_BLog) = _BExp()
_VB.from_linked_vec(::HalfNormalVec) = _BExp()
_VB.to_linked_vec(::HalfNormalVec) = _BLog()
_VB.linked_vec_length(d::HalfNormalVec) = length(d)
_VB.linked_optic_vec(d::HalfNormalVec) = _VB.optic_vec(d)

# Independent Student-t(ν) on R^n (#102), as `filldist(TDist(ν), n)` (random-walk
# steps), vectorised for the same reason. Unconstrained, like the normals above.
struct StdTVec <: Turing.Distributions.AbstractMvNormal
    ν::Float64
    n::Int
end
Base.length(d::StdTVec) = d.n
Turing.Distributions._logpdf(d::StdTVec, x::AbstractVector{<:Real}) =
    d.n * (loggamma((d.ν + 1) / 2) - loggamma(d.ν / 2) - log(d.ν * π) / 2) - (d.ν + 1) / 2 * sum(log1p.(abs2.(x) ./ d.ν))
Turing.Distributions._rand!(rng::AbstractRNG, d::StdTVec, x::AbstractVector{<:Real}) =
    (x .= rand(rng, TDist(d.ν), length(x)); x)
Turing.Distributions.mean(d::StdTVec) = zeros(d.n)
Turing.Distributions.var(d::StdTVec) = fill(d.ν > 2 ? d.ν / (d.ν - 2) : Inf, d.n)

# An improper flat density on R^n (#102), for parameters whose prior is added with
# @addlogprob! (walk states and the κ path sampled directly). `filldist(Flat(), n)`
# takes a per-element transform path when the sampler links its coordinates (~30×
# slower gradients); as an AbstractMvNormal subtype the transform is the identity.
struct FlatVec <: Turing.Distributions.AbstractMvNormal
    n::Int
end
Base.length(d::FlatVec) = d.n
Turing.Distributions._logpdf(::FlatVec, x::AbstractVector{<:Real}) = zero(eltype(x))
Turing.Distributions._rand!(rng::AbstractRNG, d::FlatVec, x::AbstractVector{<:Real}) = (x .= randn(rng, length(x)); x)
Turing.Distributions.mean(d::FlatVec) = zeros(d.n)

# Random-walk path from its increments, centred to mean zero over seasons:
# path[1] = 0, path[s] = Σ_{t<s} steps[t]. Written as a product with a constant
# lower-triangular matrix (no cumsum on tracked arrays).
rw_path(steps) = sum_to_zero(tril(ones(length(steps) + 1, length(steps)), -1) * steps)

"""
    race_loss(θ, cov::LossCovariates, loss_duration, era) -> (π_race, λ_race)

Per-race incident probability and mean loss from the loss parameters in `θ`.
It is shared by the model, the pointwise log-likelihoods and diagnostics, so
all three use the same definition. Race duration (standardised log winner's
time) has separate slopes on logit π (`β_dur_π`: more laps, more chances of
an incident) and log λ (`β_dur_λ`: loss size in % of a longer or shorter race).
Era effects act on both logit π and log λ:

- `:decade` / `:regime`: hierarchical group effects, sum to zero, scales
  `τ_π_era`, `τ_λ_era`, standardised effects `z_π_era`, `z_λ_era`;
- `:rw`: random walks over seasons with Student-t(3) steps (mostly smooth, with
  occasional jumps: inferred era boundaries), step scales `τ_π_rw`, `τ_λ_rw`,
  standardised steps `e_π_rw`, `e_λ_rw`; paths centred over seasons.

With track terms (#81, `θ` has `β_track_π`, `β_track_λ`; needs `cov.circuits`),
the race's tight score and mixed and wet indicators (`RaceCircuits.track`) have
slopes on logit π and log λ: walls turn mistakes into retirements and safety
cars, and rain into spins.
"""
function race_loss(θ, cov::LossCovariates, loss_duration::Bool, era::Symbol)
    n = length(cov.log_duration)
    logitπ = fill(θ.a_π, n)
    logλ = fill(θ.a_λ, n)
    if loss_duration
        logitπ = logitπ .+ θ.β_dur_π .* cov.log_duration
        logλ = logλ .+ θ.β_dur_λ .* cov.log_duration
    end
    if era === :decade || era === :regime
        idx = era === :decade ? cov.decade : cov.regime
        logitπ = logitπ .+ θ.τ_π_era .* sum_to_zero(θ.z_π_era)[idx]
        logλ = logλ .+ θ.τ_λ_era .* sum_to_zero(θ.z_λ_era)[idx]
    elseif era === :rw
        logitπ = logitπ .+ rw_path(θ.τ_π_rw .* θ.e_π_rw)[cov.season]
        logλ = logλ .+ rw_path(θ.τ_λ_rw .* θ.e_λ_rw)[cov.season]
    end
    if haskey(θ, :β_track_π)
        cov.circuits === nothing && throw(ArgumentError("track terms need circuit covariates (LossCovariates(g; circuits))"))
        logitπ = logitπ .+ cov.circuits.track * θ.β_track_π
        logλ = logλ .+ cov.circuits.track * θ.β_track_λ
    end
    return logistic.(logitπ), exp.(logλ)
end

"Names of the loss parameters for a model variant, in sampling order."
function loss_param_names(loss_duration::Bool, era::Symbol, track::Bool = false)
    names = (:a_π, :a_λ)
    loss_duration && (names = (names..., :β_dur_π, :β_dur_λ))
    era in (:decade, :regime) && (names = (names..., :τ_π_era, :τ_λ_era, :z_π_era, :z_λ_era))
    era === :rw && (names = (names..., :τ_π_rw, :τ_λ_rw, :e_π_rw, :e_λ_rw))
    track && (names = (names..., :β_track_π, :β_track_λ))
    return names
end

"""
    AgeCurveBasis(g::GapData)

Fixed matrices for the population career curve (#15 stage 2): `walk` maps
standardised steps to a random walk over one-year age bins (0 at the youngest
bin), and `proj` removes the constant and linear parts of a curve (weighted
least squares, weights = rows per bin).

Only the curve's shape up to a linear tilt is identifiable: with constant
driver effects and field-centred races, a linear age term
β·age = β·year - β·birth year is removed by the field centring (β·year) and
absorbed by the driver effect (β·birth year). This is the age–period–cohort
problem. So the curve is projected onto functions with no constant or linear
part in age; its curvature (e.g. peak then decline) is identified, but not
the absolute age of the peak.
"""
struct AgeCurveBasis
    walk::Matrix{Float64}
    proj::Matrix{Float64}
end
AgeCurveBasis(g::GapData) = AgeCurveBasis(g.age_years, g.age_rows)
# from the age bins (whole years) and the rows per bin; also used by the lap model (#12)
# The age walk from standardised steps to levels: `order = 1` a random walk of the level; `order = 2` (#124) of
# the slope, so the curve carries its trend into ages few drivers reach instead of bending freely there (the gaps
# between bins scale the level steps, slopes per year; the first slope is 0, the projection removing the linear trend)
function age_walk(age_years::AbstractVector, order::Int)
    order in (1, 2) || throw(ArgumentError("the age walk's order is 1 or 2"))
    n = length(age_years)
    L = tril(ones(n, n - 1), -1)
    return order == 1 ? L : L * Diagonal(Float64.(diff(age_years))) * tril(ones(n - 1, n - 2), -1)
end

# With `order = 2` the projected walk is rotated to its singular vectors, proj·walk = U·S·Vᵀ → walk = U·S: the same
# prior on the curve (Vᵀe ~ N(0, I) for e ~ N(0, I)), but each standardised coordinate moves the curve along its own
# orthogonal shape. In the plain steps the curve's directions are near-collinear ramps (singular values 0.25–34 on
# 2021–2026's ages), which a diagonal metric can't follow: full124f adapted to steps of 0.001–0.01 at tree depth 10.
function AgeCurveBasis(age_years::AbstractVector, age_rows::AbstractVector; order::Int = 1)
    n = length(age_years)
    walk = age_walk(age_years, order)
    X = hcat(ones(n), Float64.(age_years))
    W = Diagonal(Float64.(age_rows))
    proj = I - X * ((X' * W * X) \ (X' * W))
    if order == 2
        F = svd(proj * walk)
        walk = F.U * Diagonal(F.S)          # proj·(U·S) = U·S: its columns lie in proj's range
    end
    return AgeCurveBasis(walk, proj)
end

"Career curve per age bin from step scale `τ_age` and standardised steps `e_age`."
age_curve(τ_age, e_age, basis::AgeCurveBasis) = basis.proj * (basis.walk * (τ_age .* e_age))

"""
    CareerRows(g::GapData)

Per-row data for the career terms (#15), rows in GapData order (timed, then
lapped): the age bin (`bin`, with unknown ages pointing at bin 1 and masked out
by `known`), the driver (`comp`), and the row's age minus that driver's mean
age over their rows, in decades (`agec`; 0 when the age is unknown).

A per-driver slope s_d multiplies `agec`, so it is orthogonal to the driver's
constant effect. The slopes' mean is not identified (a common slope is the
linear age term of the age–period–cohort problem, see `AgeCurveBasis`), so the
slopes are centred to mean zero: they measure how a driver's career trajectory
differs from the average driver's, not whether drivers improve with age.
"""
struct CareerRows
    bin::Vector{Int}
    known::Vector{Float64}
    comp::Vector{Int}
    agec::Vector{Float64}
end
function CareerRows(g::GapData; train = nothing)     # driver mean ages over `train` rows only, if given
    bins = vcat(g.t_age, g.c_age)
    comp = vcat(g.t_comp, g.c_comp)
    known = Float64.(bins .> 0)
    yrs = [k == 0 ? 0.0 : Float64(g.age_years[k]) for k in bins]
    s, n = zeros(length(g.competitors)), zeros(length(g.competitors))
    for i in eachindex(bins)
        (train === nothing || train[i]) || continue
        s[comp[i]] += known[i] * yrs[i]; n[comp[i]] += known[i]
    end
    m = s ./ max.(n, 1)
    agec = [known[i] * (yrs[i] - m[comp[i]]) / 10 for i in eachindex(bins)]
    return CareerRows(max.(bins, 1), known, comp, agec)
end

"""
    driver_offsets(cr::CareerRows, fage, slope) -> per-row vector or `nothing`

Career terms added to each row's driver part (see `paceloss_loglik_cc`): the
age curve `fage` (per age bin, or `nothing`) and per-driver slopes `slope` (in
% per decade of age, or `nothing`).
"""
function driver_offsets(cr::CareerRows, fage, slope)
    h = fage === nothing ? nothing : fage[cr.bin] .* cr.known
    slope === nothing && return h
    hs = slope[cr.comp] .* cr.agec
    return h === nothing ? hs : h .+ hs
end
# Both terms: one pass with a hand-written rule (#102). Through ReverseDiff the
# indexing copied the per-row index vectors and allocated a tracked vector per
# operation on every gradient call.
function driver_offsets(cr::CareerRows, fage::AbstractVector, slope::AbstractVector)
    out = zeros(promote_type(eltype(fage), eltype(slope)), length(cr.bin))
    for i in eachindex(out); out[i] = fage[cr.bin[i]] * cr.known[i] + slope[cr.comp[i]] * cr.agec[i]; end
    return out
end
function ChainRulesCore.rrule(::typeof(driver_offsets), cr::CareerRows, fage::AbstractVector, slope::AbstractVector)
    function pullback(ȳ)
        ȳ = ChainRulesCore.unthunk(ȳ)
        ∂f, ∂s = zeros(length(fage)), zeros(length(slope))
        for i in eachindex(cr.bin)
            ∂f[cr.bin[i]] += ȳ[i] * cr.known[i]; ∂s[cr.comp[i]] += ȳ[i] * cr.agec[i]
        end
        return NoTangent(), NoTangent(), ∂f, ∂s
    end
    return driver_offsets(cr, fage, slope), pullback
end
ReverseDiff.@grad_from_chainrules driver_offsets(cr::CareerRows, fage::ReverseDiff.TrackedArray, slope::ReverseDiff.TrackedArray)

"Centred per-driver career slopes (% per decade) from scale `τ_slope` and standardised `u_slope`."
career_slopes(τ_slope, u_slope) = τ_slope .* (u_slope .- mean(u_slope))

"""
    center_by(u, group, counts)

`u` minus the mean of its group (`group[i]` in 1:length(counts), `counts` the
group sizes), as `sum_to_zero_by`, but with a hand-written adjoint (centring is
self-adjoint) so ReverseDiff keeps a tracked vector a TrackedArray.
"""
center_by(u::AbstractVector, group::Vector{Int}, counts::Vector{Int}) = sum_to_zero_by(u, group, counts)
function ChainRulesCore.rrule(::typeof(center_by), u::AbstractVector, group::Vector{Int}, counts::Vector{Int})
    pullback(ȳ) = (NoTangent(), sum_to_zero_by(collect(ChainRulesCore.unthunk(ȳ)), group, counts), NoTangent(), NoTangent())
    return center_by(u, group, counts), pullback
end
ReverseDiff.@grad_from_chainrules center_by(u::ReverseDiff.TrackedArray, group::Vector{Int}, counts::Vector{Int})

"""
    DevRows(g::GapData; train = nothing)

Per-row data for in-season car development (#14), rows in GapData order (timed,
then lapped): the machine level of each row (`mach`) and the race's position
in its season minus the mean position over that car's rows (`posc`). Position
runs from 0 at a season's first round in the data to 1 at its last.

A car's development trend t multiplies `posc`, so it is orthogonal to the
car-season effect. A trend shared by every car in a season is absorbed by the
race intercepts, so trends are centred within each season (see `dev_trends`):
they measure how a car's form over the season differed from the field's.
"""
struct DevRows
    mach::Vector{Int}
    posc::Vector{Float64}
end
function DevRows(g::GapData; train = nothing)     # car mean positions over `train` rows only, if given
    races = vcat(g.t_race, g.c_race)
    mach = vcat(g.t_mach, g.c_mach)
    # each race's round, then its position among its season's rounds
    round_of = Dict(r.race_key => r.round for r in eachrow(g.rows))
    rnd = [round_of[k] for k in g.races]
    pos = zeros(length(g.races))
    for s in unique(g.race_season)
        idx = findall(==(s), g.race_season)
        rounds = sort(unique(rnd[idx]))
        n = length(rounds)
        for r in idx
            pos[r] = n == 1 ? 0.0 : (searchsortedfirst(rounds, rnd[r]) - 1) / (n - 1)
        end
    end
    p = pos[races]
    s, n = zeros(length(g.machines)), zeros(length(g.machines))
    for i in eachindex(p)
        (train === nothing || train[i]) || continue
        s[mach[i]] += p[i]; n[mach[i]] += 1
    end
    return DevRows(mach, p .- (s ./ max.(n, 1))[mach])
end

"In-season development trends (% per season), centred within season, from scale `τ_dev` and standardised `u_dev`."
dev_trends(τ_dev, u_dev, g::GapData, season_counts) = τ_dev .* center_by(u_dev, g.mach_season, season_counts)

"""
    car_row_offsets(cx, mach, x, κs, season) -> Vector

Per-row car part Σ_k cx[(k - 1)·n_machines + mach[i]]·x[i, k] / κs[season[i]], for
terms that are not scaled by κ but enter the fused likelihood through the
κ-scaled driver offset (the development trends with `x = posc`, the circuit
slopes with `x = xc`). One pass with a hand-written rule: through ReverseDiff
the indexing, products and division allocated a tracked vector per step, and the
garbage collection that followed doubled the sampler's cost per step (#92).
"""
car_row_offsets(cx, mach::Vector{Int}, x::AbstractMatrix, κs, season::Vector{Int}) =
    _car_row_offsets(cx, (; mach, x, season), κs)
# The constant row data travel in a NamedTuple: ReverseDiff copies every plain
# array argument of a recorded instruction on each gradient call, ~9% of a
# gradient for the circuit-slope rows (#102).
function _car_row_offsets(cx, rows::NamedTuple, κs)
    (; mach, x, season) = rows
    nm = length(cx) ÷ size(x, 2)
    T = promote_type(eltype(cx), eltype(κs), eltype(x))
    out = zeros(T, length(mach))
    for k in axes(x, 2), i in eachindex(mach)
        out[i] += cx[(k - 1) * nm + mach[i]] * x[i, k]
    end
    for i in eachindex(out); out[i] /= κs[season[i]]; end
    return out
end
function ChainRulesCore.rrule(::typeof(_car_row_offsets), cx, rows::NamedTuple, κs)
    (; mach, x, season) = rows
    out = _car_row_offsets(cx, rows, κs)
    function pullback(ȳ)
        ȳ = ChainRulesCore.unthunk(ȳ)
        nm = length(cx) ÷ size(x, 2)
        ∂cx, ∂κ = zeros(length(cx)), zeros(length(κs))
        for i in eachindex(mach)
            w = ȳ[i] / κs[season[i]]
            for k in axes(x, 2); ∂cx[(k - 1) * nm + mach[i]] += w * x[i, k]; end
            ∂κ[season[i]] -= w * out[i]
        end
        return NoTangent(), ∂cx, NoTangent(), ∂κ
    end
    return out, pullback
end
ReverseDiff.@grad_from_chainrules _car_row_offsets(cx::ReverseDiff.TrackedArray, rows::NamedTuple, κs::ReverseDiff.TrackedArray)

# Per-row Σ_k cx[(k - 1)·n + idx[i]]·x[i, k], with a hand-written rule like `_car_row_offsets` but without the
# division by κ: for driver terms, which are scaled by κ in the likelihood (drivers' surface slopes, #82).
# Through ReverseDiff the indexing and products took most of the gradient's time (0.05 → ~0.35 s on WRC).
function _row_offsets(cx, rows::NamedTuple)
    (; idx, x) = rows
    n = length(cx) ÷ size(x, 2)
    out = zeros(promote_type(eltype(cx), eltype(x)), length(idx))
    for k in axes(x, 2), i in eachindex(idx)
        out[i] += cx[(k - 1) * n + idx[i]] * x[i, k]
    end
    return out
end
function ChainRulesCore.rrule(::typeof(_row_offsets), cx, rows::NamedTuple)
    (; idx, x) = rows
    out = _row_offsets(cx, rows)
    function pullback(ȳ)
        ȳ = ChainRulesCore.unthunk(ȳ)
        n = length(cx) ÷ size(x, 2)
        ∂cx = zeros(length(cx))
        for k in axes(x, 2), i in eachindex(idx)
            ∂cx[(k - 1) * n + idx[i]] += ȳ[i] * x[i, k]
        end
        return NoTangent(), ∂cx, NoTangent()
    end
    return out, pullback
end
ReverseDiff.@grad_from_chainrules _row_offsets(cx::ReverseDiff.TrackedArray, rows::NamedTuple)

"Names of the pace-scale parameters (#15), in sampling order (after the loss parameters)."
pace_param_names(pace_scale::Bool, ncres::Bool = false, kc::Bool = false, kst::Bool = false) =
    pace_scale ? (:τ_κ, kst ? :l_κ : kc ? :s_κ : :e_κ, ncres ? :z_res : :b_mach) : ()

"""
    car_residuals(θ, cov::LossCovariates) -> Vector

The car-season effects `b_mach` (before centring within season) of a pace-scale
draw θ: sampled directly (centred), or σ_mach·κ_season·z_res when the model
samples them non-centred (`_ncres`, #102).
"""
car_residuals(θ, cov) = haskey(θ, :z_res) ? θ.σ_mach .* season_pace_scale(θ)[cov.mach_season] .* θ.z_res : θ.b_mach

"Names of the age-curve parameters (#15 stage 2), in sampling order (after the pace scale)."
age_param_names(age::Bool) = age ? (:τ_age, :e_age) : ()

"Names of the big-loss parameters (#16), in sampling order (after the age curve)."
big_param_names(big::Bool) = big ? (:a_ρ, :δ_λ2) : ()

"Names of the career-slope parameters (#15 stage 2b), in sampling order (after the big-loss component)."
slope_param_names(slopes::Bool) = slopes ? (:τ_slope, :u_slope) : ()

"Names of the in-season development parameters (#14), in sampling order (after the career slopes)."
dev_param_names(dev::Bool) = dev ? (:τ_dev, :u_dev) : ()

"Names of the circuit-slope parameters (#81), in sampling order (after the development trends)."
circ_param_names(circ::Bool) = circ ? (:τ_cx, :u_cx) : ()

"Names of the chassis and engine walk parameters (#95), if the model has them."
function walk_param_names(walk::Bool, walk1::Bool = false, wlev::Bool = false, wst::Bool = false, wstc::Bool = false,
                          wstl::Bool = false, wlevn::Bool = false)
    walk || return ()
    zc, ze = wst ? (:xs_ch, :xs_en) : wstc ? (:xs_ch, :z_en) : wstl ? (:xs_ch, :zl_en) :
             wlev ? (:zl_ch, :zl_en) : wlevn ? (:zl_ch, :zn_en) : (:z_ch, :z_en)
    return (:τ_ch, :σ0_ch, zc, :τ_en, :σ0_en, ze, :δ_own, (walk1 ? (:δ_reg,) : (:δ_reg_ch, :δ_reg_en))...)
end

"Names of the works-term (#100) and per-driver incident (#101) parameters, in sampling order."
works_param_names(works::Bool) = works ? (:β_works,) : ()
dinc_param_names(dinc::Bool) = dinc ? (:τ_dinc, :u_dinc) : ()

"""
    race_pace_scale(θ, cov) -> Vector

Per-race pace scale κ (#15): `log κ_season` is a random walk over seasons with
Student-t(3) steps (step scale `τ_κ`, standardised steps `e_κ`), centred so the
geometric mean of κ over seasons is 1. Driver and car effects are then in
average-season units.
"""
race_pace_scale(θ, cov::LossCovariates) = season_pace_scale(θ)[cov.season]
"Per-season pace scale κ (see `race_pace_scale`)."
season_pace_scale(θ) = exp.(rw_path(kappa_steps(θ)))

"""
    kappa_steps(θ) -> Vector

The pace scale's steps on the log scale: τ_κ·e_κ (non-centred), s_κ sampled
directly (`_kc`), or the differences of the sampled log path l_κ (`_kst`, #102).
"""
kappa_steps(θ) = haskey(θ, :l_κ) ? diff(θ.l_κ) : haskey(θ, :s_κ) ? θ.s_κ : θ.τ_κ .* θ.e_κ

"""
    paceloss_effects(g::GapData; loss_duration = false, era = :none, pace_scale = false)

% gap to winner = race intercept + competitor effect + machine-season effect
+ pace noise + incident loss, with lapped finishers as interval-censored
observations. The pace structure is as in `gap_effects`. The noise is split
into two independent sources (see the file header):

- pace noise `σ` (half-normal(1), % units);
- incident probability `π_race = logistic(a_π [+ β_π·log duration] [+ era])`,
  with prior centred on ~18%;
- mean incident loss `λ_race = exp(a_λ [+ β_λ·log duration] [+ era])`, with
  prior centred on 2%.

`loss_duration` adds slopes on standardised log race duration to both the
incident probability and the loss size. `era` (`:none`, `:decade`, `:regime`,
`:rw`) adds era effects to both (see `race_loss`). Duration varies within
seasons as well as between them, so with both terms the era effects capture
only what duration does not.

`big_loss` (#16, needs `pace_scale`) splits incident losses into normal
incidents (mean λ) and big losses (share ρ, mean λ2 = λ_baseline·e^δ, δ > 0),
so extreme results (repairs, many laps down) don't have to be explained by λ
(see `pacebig_logpdf`).

`age` (#15 stage 2, needs `pace_scale`) adds a population career curve over
driver age, with only its shape up to a linear tilt identified (see
`AgeCurveBasis`). `slopes` (#15 stage 2b, needs `pace_scale`) adds a linear
career slope per driver, centred across drivers (see `CareerRows`). `dev` (#14,
needs `pace_scale`) adds a linear in-season development trend per car-season,
centred within season (see `DevRows`). `centred_drivers` (#28) samples driver
effects in % units, a ~ N(0, σ_comp), instead of a = σ_comp·z with z ~ N(0, 1):
it removes the funnel between σ_comp and the effects when most drivers are
data-rich. `driver_ν` (#28; `nothing` = Normal) gives driver effects a
Student-t(ν) prior instead (scale σ_comp), so an outlier driver can sit far from
the field without its results being explained as a string of incidents.
`race_hier` (#32) gives the race intercepts a learned common level and spread,
γ ~ N(μ_γ, τ_γ), instead of the fixed N(m, 4s). With fixed priors, shifting
every intercept together trades against the routine incident loss (σ vs π, λ)
at almost no likelihood cost, and the summed prior over ~1,000 races then
chose the split; a learned μ_γ removes that pull. Learning τ_γ as well
shrinks the intercepts (F1: sd 0.81 → 0.41, right tail from 7% to 2.3%), which
pushes race-level gaps into the loss component. `race_mean` (#32) learns only the
common level, γ ~ N(μ_γ, 4s), keeping the fixed spread; it is the default (#36),
and `race_mean = false` (with `race_hier = false`) restores the fixed N(m, 4s).

`track` (#81) gives the race's tight score (walls) and mixed and wet indicators
slopes on logit π and log λ (see `race_loss`). `circ` (#81, needs `pace_scale`)
adds car-season slopes on the race's speed, rough score (surface) and
temperature, standardised, centred per car-season over its races and within
season (see `CircuitRows`, `circuit_slopes`). Both read `circuits` (a table
like `circuit_table()`, the default).

`pace_scale` (#15) lets the spread of pace, in % terms, change by season
with κ_season (see `race_pace_scale`): driver differences are scaled by κ in
the likelihood, and car-effect spread through the car prior, with centred car
effects `b_mach ~ N(0, σ_mach·κ_season)` (see `paceloss_loglik_cc`). Driver
effects are then comparable across eras.
"""
@model function paceloss_effects(g::GapData, season_counts::Vector{Int}, cov::LossCovariates,
                                 loss_duration::Bool, era::Symbol, pace_scale::Bool, age_basis,
                                 big_loss::Bool, career_rows, dev_rows, centred_drivers::Bool, driver_ν,
                                 race_hier::Bool, race_mean::Bool, ps, circ_rows, track::Bool, ext)
    # priors on %-of-winner quantities are in units of the dataset's gap scale ps.s
    # (#30; see PriorScale); unitless ones (probabilities, log/logit steps) are not
    # `ext.drivers`: driver effects given from outside (the joint race + lap model, #128), in % of
    # race time (average-season units), in place of σ_comp and z_comp; the fused rules take
    # σ_comp·(z - z̄), so σ_comp = 1 and z = the given effects
    drv_ext = get(ext, :drivers, nothing)
    drv_ext === nothing && (σ_comp ~ truncated(Normal(0, 2ps.s); lower = 0))
    σ_mach ~ truncated(Normal(0, 2ps.s); lower = 0)
    σ ~ truncated(Normal(0, ps.s); lower = 0)
    if drv_ext !== nothing
        length(drv_ext) == length(g.competitors) ||
            throw(DimensionMismatch("ext.drivers has $(length(drv_ext)) drivers, the data $(length(g.competitors))"))
        # exactly 1, but typed like the sampled scales (a TrackedReal under ReverseDiff), as the
        # likelihood's ReverseDiff rules expect; its gradient into σ_mach is 0
        σ_comp = 1 + 0 * σ_mach
        z_comp = drv_ext
    elseif centred_drivers      # (#28) driver effects in % units: a ~ N(0, σ_comp), as option B did for cars
        if driver_ν === nothing
            a_comp ~ filldist(Normal(0, σ_comp), length(g.competitors))
        else                # heavy-tailed drivers: a ~ σ_comp·t(ν)
            a_comp ~ filldist(σ_comp * TDist(driver_ν), length(g.competitors))
        end
        z_comp = a_comp ./ σ_comp       # the fused rules form σ_comp·(z - z̄) = a - ā
    else
        z_comp ~ driver_ν === nothing ? StdNormalVec(length(g.competitors)) : StdTVec(driver_ν, length(g.competitors))
    end
    if !pace_scale
        z_mach ~ StdNormalVec(length(g.machines))
    end
    if get(ext, :rally, nothing) !== nothing    # (#82) stage intercepts nested in rallies (WRC)
        rix, nrally = ext.rally
        μ_γ ~ Normal(ps.m, 4ps.s)
        τ_r ~ truncated(Normal(0, 4ps.s); lower = 0)          # spread of the rallies' levels
        τ_γ ~ truncated(Normal(0, 4ps.s); lower = 0)          # spread of a rally's stages around its level
        μ_r ~ IsoNormalVec(μ_γ, τ_r, nrally)
        # centred: each stage's ~35 crews pin its intercept far tighter than τ_γ
        γ ~ FlatVec(length(g.races))
        @addlogprob! (; logprior = -sum(abs2.((γ .- μ_r[rix]) ./ τ_γ)) / 2 - length(γ) * (log(τ_γ) + log(2π) / 2))
    elseif race_hier            # (#32) hierarchical race intercepts: the common level is learned
        μ_γ ~ Normal(ps.m, 4ps.s)
        τ_γ ~ truncated(Normal(0, 4ps.s); lower = 0)
        γ ~ IsoNormalVec(μ_γ, τ_γ, length(g.races))
    elseif race_mean        # (#32) learned common level only, spread fixed as in the default prior
        μ_γ ~ Normal(ps.m, 4ps.s)
        γ ~ IsoNormalVec(μ_γ, 4ps.s, length(g.races))
    else
        γ ~ IsoNormalVec(ps.m, 4ps.s, length(g.races))
    end
    a_π ~ Normal(-1.5, 1)
    a_λ ~ Normal(log(2ps.s), 1)
    θ = (; a_π, a_λ)
    if loss_duration
        β_dur_π ~ Normal(0, 1)
        β_dur_λ ~ Normal(0, 1)
        θ = (; θ..., β_dur_π, β_dur_λ)
    end
    if era === :decade || era === :regime
        k = era === :decade ? cov.n_decades : cov.n_regimes
        τ_π_era ~ truncated(Normal(0, 0.5); lower = 0)
        τ_λ_era ~ truncated(Normal(0, 0.5); lower = 0)
        z_π_era ~ StdNormalVec(k)
        z_λ_era ~ StdNormalVec(k)
        θ = (; θ..., τ_π_era, τ_λ_era, z_π_era, z_λ_era)
    elseif era === :rw
        τ_π_rw ~ truncated(Normal(0, 0.25); lower = 0)
        τ_λ_rw ~ truncated(Normal(0, 0.25); lower = 0)
        e_π_rw ~ StdTVec(3, cov.n_seasons - 1)
        e_λ_rw ~ StdTVec(3, cov.n_seasons - 1)
        θ = (; θ..., τ_π_rw, τ_λ_rw, e_π_rw, e_λ_rw)
    end
    if track                # tight, mixed and wet on incidents (#81)
        nx = size(cov.circuits.track, 2)
        β_track_π ~ StdNormalVec(nx)
        β_track_λ ~ StdNormalVec(nx)
        θ = (; θ..., β_track_π, β_track_λ)
    end
    πr, λr = race_loss(θ, cov, loss_duration, era)
    if pace_scale
        τ_κ ~ truncated(Normal(0, 0.25); lower = 0)
        if ext.kst              # the log path itself (#102): each season's κ is pinned by its own races
            l_κ ~ FlatVec(cov.n_seasons)
            dκ = l_κ[2:end] .- l_κ[1:(end - 1)]
            @addlogprob! sum(logpdf.(LocationScale(0.0, τ_κ, TDist(3)), dκ))
            # the mean level is unidentified (κ uses the centred path): a tight proper prior, so
            # each coordinate's spread is its season's own and the mass matrix scales it well
            @addlogprob! logpdf(Normal(0, 0.05), mean(l_κ))
            κs = exp.(l_κ .- mean(l_κ))
        elseif ext.kc           # centred steps (#102): each season's step is well determined
            s_κ ~ filldist(LocationScale(0.0, τ_κ, TDist(3)), cov.n_seasons - 1)
            κs = season_pace_scale((; τ_κ, s_κ))
        else
            e_κ ~ StdTVec(3, cov.n_seasons - 1)
            κs = season_pace_scale((; τ_κ, e_κ))
        end
        if ext.ncres            # non-centred: small, weakly identified residuals funnel with σ_mach (#102)
            z_res ~ StdNormalVec(length(g.machines))
            b_mach = σ_mach .* κs[cov.mach_season] .* z_res
        else
            b_mach ~ IndepNormal(σ_mach .* κs[cov.mach_season])   # centred car effects (vectorised, #102)
        end
        fage = nothing
        if age_basis !== nothing && get(ext, :fage, nothing) !== nothing
            fage = ext.fage         # given from outside (the joint model's shared age curve, #128)
        elseif age_basis !== nothing
            τ_age ~ truncated(Normal(0, 0.2ps.s); lower = 0)
            e_age ~ StdNormalVec(length(g.age_years) - 1)
            fage = age_curve(τ_age, e_age, age_basis)
        end
        if big_loss       # two-component incident loss (#16)
            a_ρ ~ Normal(log(0.05 / 0.95), 1)                       # share of incidents that are big, ~5%
            δ_λ2 ~ truncated(Normal(log(10), 1); lower = 0)         # λ2 = λ_baseline·e^δ > λ_baseline
        end
        slope = nothing
        if career_rows !== nothing && career_rows.slopes && get(ext, :slopes, nothing) !== nothing
            slope = ext.slopes      # given from outside (the joint model's shared career slopes, #128)
        elseif career_rows !== nothing && career_rows.slopes     # per-driver career slopes (#15 stage 2b)
            τ_slope ~ truncated(Normal(0, 0.5ps.s); lower = 0)
            u_slope ~ StdNormalVec(length(g.competitors))
            slope = career_slopes(τ_slope, u_slope)
        end
        hdrv = career_rows === nothing ? nothing : driver_offsets(career_rows.rows, fage, slope)
        row_season = cov.season[vcat(g.t_race, g.c_race)]
        if dev_rows !== nothing     # in-season car development (#14)
            τ_dev ~ truncated(Normal(0, ps.s); lower = 0)
            u_dev ~ StdNormalVec(length(g.machines))
            # the car part is not scaled by κ, but hdrv is: pass the car offset as offset/κ
            hcar = car_row_offsets(dev_trends(τ_dev, u_dev, g, season_counts), dev_rows.mach,
                                   reshape(dev_rows.posc, :, 1), κs, row_season)
            hdrv = hdrv === nothing ? hcar : hdrv .+ hcar
        end
        if circ_rows !== nothing    # car-season circuit slopes (#81), a car part like dev: offset/κ
            nk = size(circ_rows.xc, 2)
            τ_cx ~ filldist(truncated(Normal(0, 0.5ps.s); lower = 0), nk)
            u_cx ~ StdNormalVec(length(g.machines) * nk)
            hcx = car_row_offsets(circuit_slopes(τ_cx, u_cx, g, season_counts), circ_rows.mach, circ_rows.xc, κs,
                                  row_season)
            hdrv = hdrv === nothing ? hcx : hdrv .+ hcx
        end
        if get(ext, :dsurf, nothing) !== nothing     # drivers' surface slopes (#82), scaled by κ like the drivers
            dsr = ext.dsurf
            nkd = size(dsr.xd, 2)
            τ_dx ~ filldist(truncated(Normal(0, 0.5ps.s); lower = 0), nkd)
            u_dx ~ StdNormalVec(length(g.competitors) * nkd)
            hds = driver_surface_offsets(driver_surface_slopes(τ_dx, u_dx, length(g.competitors)), dsr)
            hdrv = hdrv === nothing ? hds : hdrv .+ hds
        end
        if get(ext, :road, nothing) !== nothing      # road position by surface (#82), not scaled by κ: offset/κ
            rr = ext.road
            β_road ~ IndepNormal(fill(Float64(ps.s), 3))   # % per unit log road position: gravel, tarmac, snow
            hro = car_row_offsets(β_road, rr.surf, reshape(rr.z, :, 1), κs, row_season)   # fused rule
            hdrv = hdrv === nothing ? hro : hdrv .+ hro
        end
        if get(ext, :roadw, nothing) !== nothing     # road position as a walk over start-place bins by surface (#182)
            rb = ext.roadw
            τ_road ~ truncated(Normal(0, 0.5ps.s); lower = 0)      # step sd between neighbouring bins, all surfaces
            e_road ~ StdNormalVec(size(rb.L, 2))
            # not scaled by κ, as the road slope: offset/κ, through the fused rule
            hrw = car_row_offsets(road_walk_levels(τ_road, e_road, rb), rb.surf, rb.x, κs, row_season)
            hdrv = hdrv === nothing ? hrw : hdrv .+ hrw
        end
        if cov.cars !== nothing     # chassis and engine walks over seasons (#95), average-season units like hdrv
            cw = cov.cars
            τ_ch ~ truncated(Normal(0, ps.s); lower = 0)          # step sd per year
            σ0_ch ~ truncated(Normal(0, 2ps.s); lower = 0)        # spread of a works' first season
            if ext.wst || ext.wstc || ext.wstl  # states sampled directly (#102); prior below
                xs_ch ~ FlatVec(length(cw.chassis.prev))
            elseif ext.wlev || ext.wlevn    # level parametrisation (#102): see walk_level_path
                zl_ch ~ StdNormalVec(length(cw.chassis.prev))
            else
                z_ch ~ StdNormalVec(length(cw.chassis.prev))
            end
            τ_en ~ truncated(Normal(0, ps.s); lower = 0)
            σ0_en ~ truncated(Normal(0, 2ps.s); lower = 0)
            if ext.wst
                xs_en ~ FlatVec(length(cw.engine.prev))
            elseif ext.wlev || ext.wstl
                zl_en ~ StdNormalVec(length(cw.engine.prev))
            elseif ext.wlevn        # engine levels non-centred: σ0_en·z
                zn_en ~ StdNormalVec(length(cw.engine.prev))
            else
                z_en ~ StdNormalVec(length(cw.engine.prev))
            end
            δ_own ~ truncated(Normal(0, 1); lower = 0)            # larger steps: ownership, regulations
            θw = ext.wst ? (; τ_ch, σ0_ch, xs_ch, τ_en, σ0_en, xs_en, δ_own) :
                 ext.wstc ? (; τ_ch, σ0_ch, xs_ch, τ_en, σ0_en, z_en, δ_own) :
                 ext.wstl ? (; τ_ch, σ0_ch, xs_ch, τ_en, σ0_en, zl_en, δ_own) :
                 ext.wlev ? (; τ_ch, σ0_ch, zl_ch, τ_en, σ0_en, zl_en, δ_own) :
                 ext.wlevn ? (; τ_ch, σ0_ch, zl_ch, τ_en, σ0_en, zn_en, δ_own) :
                            (; τ_ch, σ0_ch, z_ch, τ_en, σ0_en, z_en, δ_own)
            if ext.walk1            # one for chassis and engine rules (#97)
                δ_reg ~ truncated(Normal(0, 1); lower = 0)
                θw = (; θw..., δ_reg)
            else                    # one per family, as in the #95 fit
                δ_reg_ch ~ truncated(Normal(0, 1); lower = 0)
                δ_reg_en ~ truncated(Normal(0, 1); lower = 0)
                θw = (; θw..., δ_reg_ch, δ_reg_en)
            end
            xcr, xer = car_walk_raw(θw, cw)
            (ext.wlev || ext.wlevn || ext.wstl) && @addlogprob! walk_level_prior(θw, xcr, xer, cw)
            if ext.wst || ext.wstc || ext.wstl
                δc, δe = haskey(θw, :δ_reg) ? (θw.δ_reg, θw.δ_reg) : (θw.δ_reg_ch, θw.δ_reg_en)
                @addlogprob! walk_state_prior(τ_ch, σ0_ch, δ_own, δc, xcr, cw.chassis)
                ext.wst && @addlogprob! walk_state_prior(τ_en, σ0_en, zero(δ_own), δe, xer, cw.engine)
            end
            xc, xe = center_by(xcr, cw.chassis.season, cw.chassis.counts), center_by(xer, cw.engine.season, cw.engine.counts)
            hw = walk_offsets(xc, cw.row_ch, xe, cw.row_en)
            if ext.works            # the engine builder's own team (#100), scaled by κ like the walks
                β_works ~ Normal(0, ps.s)
                hw = hw .+ β_works .* cw.row_works
            end
            hdrv = hdrv === nothing ? hw : hdrv .+ hw
        end
        πd, ρd = nothing, nothing
        if get(ext, :jdrv, false)
            # (#190) drivers' typical pace a, routine-loss offset o (logit π) and incident offset b (logit ρ),
            # with a joint prior: a as sampled (centred drivers), o and b non-centred given a's standardised
            # value z, through a correlation Cholesky with partial correlations c_ao, c_ab, c_ob
            τ_o ~ truncated(Normal(0, 0.5); lower = 0)             # spread of the routine offsets, as τ_dinc
            τ_b ~ truncated(Normal(0, 0.5); lower = 0)             # spread of the incident offsets
            c_ao ~ truncated(Normal(0, 0.5), -1.0, 1.0)
            c_ab ~ truncated(Normal(0, 0.5), -1.0, 1.0)
            c_ob ~ truncated(Normal(0, 0.5), -1.0, 1.0)
            u_o ~ StdNormalVec(length(g.competitors))
            u_b ~ StdNormalVec(length(g.competitors))
            πd, ρd = driver_joint_offsets(z_comp, τ_o, τ_b, c_ao, c_ab, c_ob, u_o, u_b)
        elseif ext.dinc && get(ext, :dinc_off, nothing) !== nothing
            πd = ext.dinc_off       # given from outside (the joint model's shared incident offsets, #128)
        elseif ext.dinc             # per-driver incident proneness on logit π (#101), centred across drivers
            τ_dinc ~ truncated(Normal(0, 0.5); lower = 0)
            u_dinc ~ StdNormalVec(length(g.competitors))
            πd = τ_dinc .* (u_dinc .- mean(u_dinc))
        end
        # each call matches a ReverseDiff binding of the fused rule (see paceloss_loglik_cc)
        if ρd !== nothing
            @addlogprob! paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κs[cov.season], hdrv,
                                            logistic(a_ρ), exp(a_λ + δ_λ2), πd, ρd, g, season_counts)
        elseif big_loss && πd !== nothing
            @addlogprob! paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κs[cov.season], hdrv,
                                            logistic(a_ρ), exp(a_λ + δ_λ2), πd, g, season_counts)
        elseif big_loss
            @addlogprob! paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κs[cov.season], hdrv,
                                            logistic(a_ρ), exp(a_λ + δ_λ2), g, season_counts)
        else
            @addlogprob! paceloss_loglik_cc(γ, z_comp, σ_comp, b_mach, σ, πr, λr, κs[cov.season], hdrv, g,
                                            season_counts)
        end
    else
        @addlogprob! paceloss_loglik(γ, z_comp, σ_comp, z_mach, σ_mach, σ, πr, λr, nothing, g, season_counts)
    end
end

function paceloss_effects(g::GapData; loss_duration::Bool = false, era::Symbol = :none,
                          pace_scale::Bool = false, age::Bool = false, big_loss::Bool = false,
                          slopes::Bool = false, dev::Bool = false, centred_drivers::Bool = false,
                          driver_ν = nothing, race_hier::Bool = false, race_mean::Bool = !race_hier,
                          circ::Bool = false, track::Bool = false, walk::Bool = false, walk1::Bool = false,
                          works::Bool = false, dinc::Bool = false, ncres::Bool = false, wlev::Bool = false,
                          kc::Bool = false, kst::Bool = false, wst::Bool = false, wstc::Bool = false, wstl::Bool = false,
                          wlevn::Bool = false, rgam::Bool = false, surf::Bool = false, road::Bool = false, km::Bool = false,
                          roadw::Bool = false, jdrv::Bool = false,
                          circuits = (circ || track) && !surf ? circuit_table() : nothing,
                          cars = walk ? car_table() : nothing, prior_scale = PriorScale(g), durc::Bool = false, drivers = nothing)
    era in ERA_TERMS || throw(ArgumentError("era must be one of $ERA_TERMS"))
    # WRC (#82): surfaces read through the circuit terms (car-season slopes, track terms on π and λ)
    if surf
        circuits isa RaceCircuits || (circuits = wrc_surface_circuits(g))   # built surfaces may be passed in (tests)
        circ = true; track = true
    end
    (road || roadw) && !surf && throw(ArgumentError("road position is by surface: it needs surf"))
    road && roadw && throw(ArgumentError("road (slope) and roadw (walk over start places) are alternatives"))
    jdrv && !(big_loss && centred_drivers) &&
        throw(ArgumentError("jdrv (drivers' pace, routine and incident offsets) needs big_loss and centred_drivers"))
    jdrv && dinc && throw(ArgumentError("jdrv replaces dinc: use one"))
    km && !loss_duration && throw(ArgumentError("km is the duration covariate's stage length: it needs loss_duration"))
    rgam && (race_hier || race_mean) && (race_hier = false; race_mean = false)
    race_hier && race_mean && throw(ArgumentError("race_hier and race_mean are alternatives"))
    (circ || track) && circuits === nothing && throw(ArgumentError("circ and track need a circuit table (circuits)"))
    walk && cars === nothing && throw(ArgumentError("walk needs the car tables (cars)"))
    durc && !loss_duration && throw(ArgumentError("durc centres the duration term: it needs loss_duration"))
    cov = LossCovariates(g; circuits = circ || track ? circuits : nothing, cars = walk ? cars : nothing, durc,
                         duration = km ? wrc_stage_km(g) : nothing)
    (era === :rw || pace_scale) && cov.n_seasons < 2 &&
        throw(ArgumentError("random walks over seasons need at least 2 seasons"))
    age && !pace_scale && throw(ArgumentError("the age curve is implemented for pace-scale models (pace_scale = true)"))
    big_loss && !pace_scale && throw(ArgumentError("the big-loss component is implemented for pace-scale models (pace_scale = true)"))
    slopes && !pace_scale && throw(ArgumentError("career slopes are implemented for pace-scale models (pace_scale = true)"))
    dev && !pace_scale && throw(ArgumentError("in-season development is implemented for pace-scale models (pace_scale = true)"))
    circ && !pace_scale && throw(ArgumentError("circuit slopes are implemented for pace-scale models (pace_scale = true)"))
    walk && !pace_scale && throw(ArgumentError("chassis and engine walks are implemented for pace-scale models (pace_scale = true)"))
    (walk1 || works || wlev || wlevn || wst || wstc || wstl) && !walk && throw(ArgumentError("walk1 and works need the chassis and engine walks (walk = true)"))
    dinc && !big_loss && throw(ArgumentError("per-driver incident proneness is implemented for big-loss models (big_loss = true)"))
    ncres && !pace_scale && throw(ArgumentError("non-centred car effects (ncres) are for pace-scale models (pace_scale = true)"))
    age && length(g.age_years) < 3 && throw(ArgumentError("the age curve needs ages spanning at least 3 years"))
    # without ages every career offset is zero and the slopes are fitted to nothing (#143: a source
    # without `event_date` or `competitor_birth` gives no ages)
    slopes && isempty(g.age_years) &&
        throw(ArgumentError("career slopes need driver ages: the results have no `event_date` or `competitor_birth`"))
    career_rows = (age || slopes) ? (; rows = CareerRows(g), slopes) : nothing
    return paceloss_effects(g, season_counts(g), cov, loss_duration, era, pace_scale,
                            age ? AgeCurveBasis(g) : nothing, big_loss, career_rows, dev ? DevRows(g) : nothing,
                            centred_drivers, driver_ν === nothing ? nothing : Float64(driver_ν), race_hier, race_mean, prior_scale,
                            circ ? CircuitRows(g, cov.circuits) : nothing, track,
                            (; walk1, works, dinc, ncres, wlev, kc, kst, wst, wstc, wstl, wlevn, drivers,
                             rally = rgam ? wrc_stage_rallies(g) : nothing,
                             dsurf = surf ? DriverSurfRows(g, cov.circuits) : nothing,
                             road = road ? RoadRows(g, cov.circuits) : nothing,
                             roadw = roadw ? RoadBinRows(g, cov.circuits) : nothing, jdrv))
end

"""
    paceloss_init_values(g, model; rng, <the model's options>) -> NamedTuple

Starting values for `paceloss_effects` near the prior centre, jittered per call so that R-hat
compares chains started apart: scales at 0.3–0.7 of the data's gap scale, race intercepts at
each race's mean gap, effects small. `fit_paceloss` starts from these; the joint model (#128)
uses them for its race part.
"""
function paceloss_init_values(g::GapData, model; rng = Random.default_rng(), loss_duration::Bool = false, era::Symbol = :none,
                              pace_scale::Bool = false, age::Bool = false, big_loss::Bool = false, slopes::Bool = false,
                              dev::Bool = false, centred_drivers::Bool = false, race_hier::Bool = false, race_mean::Bool = !race_hier,
                              circ::Bool = false, track::Bool = false, walk::Bool = false, walk1::Bool = false, works::Bool = false,
                              dinc::Bool = false, ncres::Bool = false, wlev::Bool = false, kc::Bool = false, kst::Bool = false,
                              wst::Bool = false, wstc::Bool = false, wstl::Bool = false, wlevn::Bool = false,
                              rgam::Bool = false, surf::Bool = false, road::Bool = false, roadw::Bool = false,
                              jdrv::Bool = false)
    cov = model.args.cov
    race_gap = [let ys = g.y[g.t_race .== r]; isempty(ys) ? 0.0 : mean(ys) end
                 for r in eachindex(g.races)]
    ps = model.args.ps
    scale() = (0.3 + 0.4 * rand(rng)) * ps.s          # start scales at the dataset's gap scale (#30)
    p = (; σ_comp = scale(), σ_mach = scale(), σ = scale(),
         z_comp = 0.1 .* randn(rng, length(g.competitors)),
         z_mach = 0.1 .* randn(rng, length(g.machines)),
         γ = race_gap .+ 0.1 .* randn(rng, length(race_gap)),
         a_π = -1.5 + 0.1 * randn(rng), a_λ = log(2ps.s) + 0.1 * randn(rng))
    loss_duration && (p = (; p..., β_dur_π = 0.1 * randn(rng), β_dur_λ = 0.1 * randn(rng)))
    if era === :decade || era === :regime
        k = era === :decade ? cov.n_decades : cov.n_regimes
        p = (; p..., τ_π_era = 0.1 + 0.1 * rand(rng), τ_λ_era = 0.1 + 0.1 * rand(rng),
             z_π_era = 0.1 .* randn(rng, k), z_λ_era = 0.1 .* randn(rng, k))
    elseif era === :rw
        p = (; p..., τ_π_rw = 0.05 + 0.05 * rand(rng), τ_λ_rw = 0.05 + 0.05 * rand(rng),
             e_π_rw = 0.1 .* randn(rng, cov.n_seasons - 1), e_λ_rw = 0.1 .* randn(rng, cov.n_seasons - 1))
    end
    if pace_scale      # centred car effects replace z_mach
        ns = cov.n_seasons
        kstart = kst ? (; l_κ = 0.01 .* randn(rng, ns)) : kc ? (; s_κ = 0.01 .* randn(rng, ns - 1)) :
                 (; e_κ = 0.1 .* randn(rng, ns - 1))
        cstart = ncres ? (; z_res = 0.1 .* randn(rng, length(g.machines))) : (; b_mach = 0.1 .* randn(rng, length(g.machines)))
        p = (; (k => v for (k, v) in pairs(p) if k !== :z_mach)..., τ_κ = 0.05 + 0.05 * rand(rng), kstart..., cstart...)
    end
    age && (p = (; p..., τ_age = 0.05 + 0.05 * rand(rng), e_age = 0.1 .* randn(rng, length(g.age_years) - 1)))
    big_loss && (p = (; p..., a_ρ = log(0.05 / 0.95) + 0.1 * randn(rng), δ_λ2 = log(10) + 0.1 * randn(rng)))
    slopes && (p = (; p..., τ_slope = 0.05 + 0.05 * rand(rng), u_slope = 0.1 .* randn(rng, length(g.competitors))))
    dev && (p = (; p..., τ_dev = 0.05 + 0.05 * rand(rng), u_dev = 0.1 .* randn(rng, length(g.machines))))
    if circ
        nk = size(cov.circuits.x, 2)
        p = (; p..., τ_cx = 0.05 .+ 0.05 .* rand(rng, nk), u_cx = 0.1 .* randn(rng, length(g.machines) * nk))
    end
    if track
        nx = size(cov.circuits.track, 2)
        p = (; p..., β_track_π = 0.1 .* randn(rng, nx), β_track_λ = 0.1 .* randn(rng, nx))
    end
    if walk
        cw = cov.cars
        zc, ze = wst ? (:xs_ch, :xs_en) : wstc ? (:xs_ch, :z_en) : wstl ? (:xs_ch, :zl_en) :
                 wlev ? (:zl_ch, :zl_en) : wlevn ? (:zl_ch, :zn_en) : (:z_ch, :z_en)
        p = (; p..., τ_ch = 0.05 + 0.05 * rand(rng), σ0_ch = scale(), zc => 0.1 .* randn(rng, length(cw.chassis.prev)),
             τ_en = 0.05 + 0.05 * rand(rng), σ0_en = scale(), ze => 0.1 .* randn(rng, length(cw.engine.prev)),
             δ_own = 0.1 + 0.1 * rand(rng),
             (walk1 ? (; δ_reg = 0.1 + 0.1 * rand(rng)) :
              (; δ_reg_ch = 0.1 + 0.1 * rand(rng), δ_reg_en = 0.1 + 0.1 * rand(rng)))...)
        works && (p = (; p..., β_works = 0.1 * randn(rng)))
    end
    dinc && (p = (; p..., τ_dinc = 0.05 + 0.05 * rand(rng), u_dinc = 0.1 .* randn(rng, length(g.competitors))))
    if rgam             # stages nested in rallies (#82): each rally's level at its stages' mean gap
        rix, nr = model.args.ext.rally
        lev = [mean(race_gap[rix .== k]) for k in 1:nr]
        p = (; p..., μ_γ = mean(lev) + 0.1 * randn(rng), τ_r = max(std(lev), 0.1) * (0.9 + 0.2 * rand(rng)),
             τ_γ = max(std(race_gap .- lev[rix]), 0.1) * (0.9 + 0.2 * rand(rng)), μ_r = lev .+ 0.1 .* randn(rng, nr))
    end
    if surf             # drivers' surface slopes (#82)
        nkd = size(model.args.ext.dsurf.xd, 2)
        p = (; p..., τ_dx = 0.05 .+ 0.05 .* rand(rng, nkd), u_dx = 0.1 .* randn(rng, length(g.competitors) * nkd))
    end
    road && (p = (; p..., β_road = 0.1 .* randn(rng, 3)))
    roadw && (p = (; p..., τ_road = 0.05 + 0.05 * rand(rng), e_road = 0.1 .* randn(rng, size(model.args.ext.roadw.L, 2))))
    jdrv && (p = (; p..., τ_o = 0.05 + 0.05 * rand(rng), τ_b = 0.05 + 0.05 * rand(rng), c_ao = 0.0, c_ab = 0.0,
                  c_ob = 0.0, u_o = 0.1 .* randn(rng, length(g.competitors)), u_b = 0.1 .* randn(rng, length(g.competitors))))
    race_hier && (p = (; p..., μ_γ = mean(race_gap) + 0.1 * randn(rng), τ_γ = std(race_gap) * (0.9 + 0.2 * rand(rng))))
    race_mean && (p = (; p..., μ_γ = mean(race_gap) + 0.1 * randn(rng)))
    centred_drivers && (p = (; (k => v for (k, v) in pairs(p) if k !== :z_comp)...,
                             a_comp = 0.05 .* randn(rng, length(g.competitors))))
    return p
end

"""
    fit_paceloss(g::GapData; loss_duration=false, era=:none, pace_scale=false, n_samples=1000, n_chains=1, ...)

Sample `paceloss_effects`, starting chains with race intercepts at each race's
mean timed gap and the loss parameters at their prior centres, era effects near
zero (jittered per chain). Sampler, progress and ensemble options as in `fit_gaps`.
With `checkpoint` (a path prefix), one chain is sampled in saved, resumable
blocks (see `run_nuts_checkpointed`; `seed` sets its RNGs).
"""
function fit_paceloss(g::GapData; loss_duration::Bool = false, era::Symbol = :none,
                      pace_scale::Bool = false, age::Bool = false, big_loss::Bool = false,
                      slopes::Bool = false, dev::Bool = false, centred_drivers::Bool = false, driver_ν = nothing,
                      race_hier::Bool = false, race_mean::Bool = !race_hier, circ::Bool = false, track::Bool = false,
                      walk::Bool = false, walk1::Bool = false, works::Bool = false, dinc::Bool = false, ncres::Bool = false,
                      wlev::Bool = false, kc::Bool = false, kst::Bool = false, wst::Bool = false, wstc::Bool = false, wstl::Bool = false,
                      wlevn::Bool = false, durc::Bool = false, rgam::Bool = false, surf::Bool = false, road::Bool = false,
                      roadw::Bool = false, jdrv::Bool = false,
                      km::Bool = false, init_override::NamedTuple = (;),
                      circuits = (circ || track) && !surf ? circuit_table() : nothing,
                      cars = walk ? car_table() : nothing, n_samples::Int = 1000, n_chains::Int = 1, ensemble = MCMCSerial(),
                      sampler = gap_sampler(), rng = Random.default_rng(), progress::Bool = true,
                      progress_log::Union{Nothing,IO} = nothing, log_every::Int = 100,
                      checkpoint::Union{Nothing,AbstractString} = nothing, seed::Int = 1, kwargs...)
    adtype = hasproperty(sampler, :adtype) ? sampler.adtype : nothing
    adtype isa AutoReverseDiff && adtype.compile &&
        throw(ArgumentError("paceloss_effects needs uncompiled ReverseDiff (see gap_sampler)"))
    checkpoint === nothing || n_chains == 1 || throw(ArgumentError("checkpointed fits run one chain per call"))
    model = paceloss_effects(g; loss_duration, era, pace_scale, age, big_loss, slopes, dev, centred_drivers, driver_ν,
                             race_hier, race_mean, circ, track, walk, walk1, works, dinc, ncres, wlev, kc, kst, wst, wstc, wstl, wlevn, circuits, cars, durc,
                             rgam, surf, road, km, roadw, jdrv)
    init() = InitFromParams(merge(paceloss_init_values(g, model; rng, loss_duration, era, pace_scale, age, big_loss, slopes, dev, centred_drivers,
                                                 race_hier = race_hier && !rgam, race_mean = race_mean && !rgam, circ = circ || surf,
                                                 track = track || surf, walk, walk1, works, dinc, ncres, wlev, kc, kst, wst, wstc, wstl, wlevn,
                                                 rgam, surf, road, roadw, jdrv), init_override))   # starting values given (#82)
    # one chain saved in blocks, resumable (see run_nuts_checkpointed)
    checkpoint === nothing ||
        return run_nuts_checkpointed(model, init(), checkpoint; n_samples, seed, progress_log, log_every, kwargs...)
    return run_nuts(model, [init() for _ in 1:n_chains]; n_samples, n_chains, ensemble, sampler,
                    rng, progress, progress_log, log_every, kwargs...)
end
