# Exact check of the lap part's driver-versus-car split (#210).
#
#   julia --project=. scripts/joint_split_check.jl        (needs output/sim1_truth.jls and sim2_truth.jls, from joint_sim.jl)
#
# Given each driver-race's pace and the spreads, the lap drivers a_l and the cars' drift x have an exact Gaussian posterior.
# H and gradients come from the model's own density functions; checked against the full model's log joint.
using Statistics, Printf, LinearAlgebra, Random, Serialization
src = read("scripts/joint_sim.jl", String); i = findfirst("\nif action in", src)[1]
empty!(ARGS); append!(ARGS, ["none", "1"]); include_string(Main, replace(src[1:i], "include(\"" => "include(\"" * @__DIR__() * "/"), joinpath(pwd(), "scripts/joint_sim.jl"))
const DP = Turing.DynamicPPL
sims = [deserialize("output/sim$(s)_truth.jls") for s in 1:2]
jm = sims[1].js; lm = jm.args.lm; jd = jm.args.jd; rwk = lm.args.rw.rwk; W = lm.args.rw.W; dr = lm.args.dr; d = lm.args.d
nc = length(d.competitors); n = length(rwk.prev); nr = length(jd.race_idx); cen(x) = x .- mean(x)
# x's states with race mean 0: orthonormal basis
B = zeros(n, 0); for r in eachindex(rwk.counts)
    global B; js = findall(==(r), rwk.race); Z = nullspace(ones(1, length(js))); M = zeros(n, size(Z, 2)); M[js, :] = Z; B = hcat(B, M)
end
nx = size(B, 2)
function F(v, θ)   # v = (a_l, coordinates of x)
    al = v[1:nc]; x = B * v[(nc + 1):end]; l = θ.lap; κL = D.season_pace_scale(θ.race)[end] * exp(θ.l_κ); both = jd.lap_idx .<= nr
    sd = both .* θ.τ_l .+ (.!both) .* (κL * θ.σ_a); θ2 = merge(θ, (; a_l = al, lap = merge(l, (; xt_cr = x .+ W * cen(al)))))
    s = D.race_walk_sd(l.τ_cr, l.τ_co, l.σ0_ch, l.δ_own, l.δ_reg, rwk); m, _ = lap_race_means(θ2, jm)
    return -sum(abs2, (al .- κL .* (jd.Sl[:, 1:nr] * θ.a)) ./ sd) / 2 + D.walk_states_logpdf(x, s, rwk.prev) + D.walk_mean_logpdf(x, s, rwk) + D.driver_race_logpdf(l.t_dr .- m, l.τ_dr, l.τ_cw, dr)
end
coord(θ) = vcat(θ.a_l, B' * (θ.lap.xt_cr .- W * cen(θ.a_l)))
withv(θ, v) = merge(θ, (; a_l = v[1:nc], lap = merge(θ.lap, (; xt_cr = B * v[(nc + 1):end] .+ W * cen(v[1:nc])))))
lj(θ, m) = DP.getlogjoint(last(DP.init!!(m, DP.VarInfo(m), Turing.InitFromParams(θ), DP.UnlinkAll())))
θ = sims[1].θ; v = coord(θ); rng0 = Xoshiro(99); println("n drivers $nc, states $n, free $nx")
for _ in 1:3
    u = 0.02 .* randn(rng0, length(v)); @printf("change in log density: model %.6f  my terms %.6f\n", lj(withv(θ, v .+ u), jm) - lj(θ, jm), F(v .+ u, θ) - F(v, θ))
end; flush(stdout)
N = nc + nx; h = 0.5; E = Matrix(h * I, N, N)
grad(θ, v) = [(F(v .+ E[:, i], θ) - F(v .- E[:, i], θ)) / (2h) for i in 1:N]
t = @elapsed g0 = grad(θ, v); println("gradient $(round(t; digits = 2)) s"); flush(stdout)
H = zeros(N, N); for i in 1:N
    H[:, i] = (grad(θ, v .+ E[:, i]) .- grad(θ, v .- E[:, i])) ./ (2h); i == 5&&(println("5 columns"); flush(stdout))
end
P = -(H + H') / 2; println("smallest eigenvalue ", minimum(eigvals(Symmetric(P)))); Σ = inv(cholesky(Symmetric(P)))
car = [argmax([count((d.comp .== c) .& (d.mach .== m)) for m in eachindex(d.machines)]) for c in 1:nc]; teams = sort(unique(car))
Cn = I - ones(nc, nc) / nc; Tm = [car[c] == k ? 1 / count(==(k), car) : 0.0 for k in teams, c in 1:nc] * Cn
Ld = hcat(Cn, zeros(nc, nx)); Lt = hcat(Tm, zeros(length(teams), nx)); Lx = hcat(zeros(n, nc), B)
function res(θ)
    v = coord(θ); e = Σ * grad(θ, v)
    return map((Ld, Lt, Lx)) do L
            z = (L * e) ./ sqrt.(diag(L * Σ * L')); (mean(abs2, z), mean(abs.(z) .< 1.6449))
    end, dot(e, P * e) / N, e
end
for s in 1:2
    r, q, _ = res(sims[s].θ); @printf("seed %d, exact given true paces and spreads: drivers z2 %.2f cover %.2f | team average z2 %.2f cover %.2f | cars z2 %.2f cover %.2f | all %.2f\n", s, r[1]..., r[2]..., r[3]..., q)
end; flush(stdout)
R = []; es = []; for k in 1:300
    θk = draw_truth(Xoshiro(1000 + k), sims[1].θ, jm); r, q, e = res(θk); push!(R, (r..., q)); push!(es, e)
end
for (j, nm) in enumerate(("drivers", "team average", "cars"))
    z = [r[j][1] for r in R]; c = [r[j][2] for r in R]; @printf("300 new data sets, %-13s mean z2 %.3f ± %.3f   mean cover %.3f ± %.3f   share with cover <= .70: %.2f\n", nm, mean(z), std(z) / sqrt(300), mean(c), std(c) / sqrt(300), mean(c .<= 0.7))
end
q = [r[4] for r in R]; @printf("all directions: %.3f ± %.3f (should be 1)\n", mean(q), std(q) / sqrt(300))
println("typical sd of a driver ", round(mean(sqrt.(diag(Ld * Σ * Ld'))); digits = 2), ", of a team average ", round(mean(sqrt.(diag(Lt * Σ * Lt'))); digits = 2))
