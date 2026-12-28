# Score races the joint race + lap model hasn't seen (#120).
#
#   julia --project scripts/heldout_score.jl folds [K=4] [tcirc=true] [skip=0]
#       the folds of scripts/heldout.jl; `skip` leaves out each chain's first draws
#   julia --project scripts/heldout_score.jl next <tag> <dir> <event,event>
#       races run after the fit <tag> was made: their own terms are drawn from the fit's priors (each car's form takes
#       a race-to-race step from its last race)
#
# Two questions per unseen race, both free of the race's own level:
# - Laps (2021 on): each driver's pace against the field, given the tyres, traffic and stints they had. `observed` is
#   the median over their clean laps of the lap time minus the model's non-driver, non-car terms.
# - Results (1950-2020): of two classified finishers with a time or a lapped gap, who finishes ahead, as a probability
#   from simulated races (pace, noise and incidents).
# Baselines, from the races the model did see: the driver's mean over the season (laps: observed pace; results: share of
# the classified field beaten), and their latest race before it. For `next`, only earlier races.
# Writes output/heldout_<name>_{laps,pairs}.csv.
using Diomedes, Statistics, Printf, Random, Serialization, DataFrames, CSV
using LogExpFunctions: logistic, logit
import Turing
include("gap_data.jl"); include("joint_setup.jl")
opt(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit = 2)[2]))
args = filter(a -> !occursin('=', a), ARGS)
D = Diomedes

function split_draw(θ)
    part(p) = NamedTuple(Symbol(string(k)[(length(p) + 1):end]) => v for (k, v) in pairs(θ) if startswith(string(k), p))
    top = NamedTuple(k => v for (k, v) in pairs(θ) if !occursin('.', string(k)))
    return top, part("race."), part("lap.")
end

"Per clean lap of the full data: the model's mean without the race's level (`h`), and its driver + car part (`dc`)."
function lap_means(top, θ, lm, lapage, jd, W, fage_all)
    a = lm.args
    d, ctx, cond, rwk = a.d, a.ctx, a.cond, a.rw.rwk
    nc, nm, nk = length(d.competitors), length(d.machines), size(d.race_x, 2)
    mc, ns = D.lap_mach_counts(d), length(d.seasons)
    al = jd.Sl * top.a .+ jd.Pl * top.δ_l
    al .-= mean(al)
    sl, fage = jd.Sl * D.career_slopes(top.τ_slope, top.u_slope), fage_all[lapage]
    xr = D.center_by(θ.xt_cr .- W * al, rwk.race, rwk.counts)
    cx = θ.τ_cx[repeat(1:nk; inner = nm)] .*
        D.center_by(θ.u_cx, reduce(vcat, [d.mach_season .+ (k - 1) * ns for k in 1:nk]), repeat(mc, nk))
    td, tm = D.career_slopes(θ.τ_td, θ.u_td), θ.τ_tm .* D.center_by(θ.u_tm, d.mach_season, mc)
    ηt = isempty(ctx.tcirc) ? θ.η_tr : vcat(θ.η_tr, D.traffic_circuit_devs(θ.τ_tc, θ.u_tc, length(ctx.tcirc)))
    φ = θ.β_fp .+ θ.τ_fp .* D.center_by(θ.u_fp, d.mach_season, mc)
    cv = vcat(D.cond_sd(ctx.short) .* θ.z_cond, θ.τ_rd .* (θ.u_rd .- mean(θ.u_rd)))
    gw, cwn = D.wet_car_groups(d, cond)
    wv = vcat(
        D.wet_scatter(θ.τ_wetc .* D.center_by(θ.u_wetc, gw, cwn), cond.wetcars, nm), θ.τ_wetd .* (θ.u_wetd .- mean(θ.u_wetd)),
        D.wet_scatter(θ.τ_wr .* (θ.u_wr .- mean(θ.u_wr)), cond.wetraces, length(d.races))
    )
    h, _ = D.lap_h(al, zeros(nm), θ.β, sl, zeros(nm), θ.η, td, tm, fage, cx, xr, ηt, φ, cv, wv, rwk, ctx, cond, d)
    dc = [
        al[d.comp[j]] + sl[d.comp[j]] * d.agec[j] + (d.abin[j] > 0 ? fage[d.abin[j]] : 0.0) + xr[rwk.lap[j]] +
            D.circuit_term(cx, d.race_x, d.mach[j], d.race[j], nm) for j in eachindex(d.y)
    ]
    return h, dc
end

"The race part's row means (timed, then lapped), up to the race's level, and each row's incident probability."
function race_means(top, θ, rm, jd, cov, spec, fage)
    g, rows = rm.args.g, rm.args.career_rows.rows
    ψ = merge(θ, (; a_comp = jd.Sr * top.a))
    ψ = NamedTuple(k => v for (k, v) in pairs(ψ) if k ∉ (:τ_age, :e_age, :τ_slope, :u_slope))
    μt, μc = D._row_means(ψ, g, D.season_counts(g), cov)
    κ, sl = D.race_pace_scale(θ, cov), jd.Sr * D.career_slopes(top.τ_slope, top.u_slope)
    races = vcat(g.t_race, g.c_race)
    μ = vcat(μt, μc) .+ κ[races] .* (sl[rows.comp] .* rows.agec .+ rows.known .* fage[rows.bin])
    πr, λr = D.race_loss(θ, cov, spec.loss_duration, spec.era)
    oi = jd.Sr * (top.τ_inc .* (top.u_inc .- mean(top.u_inc)))
    return μ, logistic.(logit.(πr[races]) .+ oi[rows.comp]), λr[races]
end

function spearman(x, y)
    rk(v) = (r = zeros(length(v)); r[sortperm(v)] = 1:length(v); r)
    return cor(rk(x), rk(y))
end

mode = args[1]
R, L0 = joint_race_model(), nothing
name = mode == "next" ? "next" : "K$(opt("K", "4"))$(opt("tcirc", "true") == "true" ? "_tcirc" : "")"
tcirc = mode == "folds" && opt("tcirc", "true") == "true"
L = joint_lap_model(; tcirc)
jd = JointDrivers(R.g, L.d)
full = joint_effects(R.rm, L.lm, jd; dev = :lap)
rm, lm, lapage = full.args.rm, full.args.lm, full.args.lapage
d, g, rwk = lm.args.d, rm.args.g, lm.args.rw.rwk
cov = D.LossCovariates(g, R.s)
rowev = vcat(g.rows.event_id[g.rows.kind .== :timed], g.rows.event_id[g.rows.kind .== :lapped])

# the draws, each with the races it hasn't seen
sets = if mode == "folds"
    K = parse(Int, opt("K", "4"))
    events = sort(unique(vcat(unique(g.rows.event_id), d.races)))
    fold = D.race_folds(events, K)
    map(filter(k -> isfile("output/heldout_$(name)_fold$(k)_block1.jls"), 1:K)) do k
        hidden = events[fold .== k]
        bs = [D.block_chain("output/heldout_$(name)_fold$(k)_block$j.jls") for j in 1:40 if isfile("output/heldout_$(name)_fold$(k)_block$j.jls")]
        ch = reduce(vcat, bs)
        n0 = parse(Int, opt("skip", "0"))
        W = D.hide_races(lm, intersect(hidden, d.races)).args.rw.W
        (; hidden, W, draws = [D.draw_params(ch, i) for i in (n0 + 1):size(ch[:σ_a], 1)])
    end
else
    tag, dir, new = args[2], args[3], String.(split(args[4], ","))
    isnew = in.(d.races, Ref(Set(new)))
    snew, wnew = isnew[rwk.race], isnew[L.cnd.wetraces]
    rng, W = Xoshiro(7), lm.args.rw.W
    fill_in(v, new, x) = (o = zeros(length(new)); o[.!new] .= v; o[new] .= x; o)
    draws = NamedTuple[]
    for k in 1:4
        ch = reduce(vcat, [D.block_chain(joinpath(dir, "$(tag)_chain$(k)_block$j.jls")) for j in 1:40 if isfile(joinpath(dir, "$(tag)_chain$(k)_block$j.jls"))])
        for i in 1:4:size(ch[:σ_a], 1)              # every fourth draw
            θ = Dict{Symbol, Any}(pairs(D.draw_params(ch, i)))
            al = jd.Sl * θ[:a] .+ jd.Pl * θ[:δ_l]
            al .-= mean(al)
            x = fill_in(θ[Symbol("lap.xt_cr")] .- W[.!snew, :] * al, snew, 0.0)
            for q in findall(snew)                  # in race order within a works, so the second new race follows the first
                x[q] = x[rwk.prev[q]] + θ[Symbol("lap.τ_cr")] * randn(rng)
            end
            θ[Symbol("lap.xt_cr")] = x .+ W * al
            for q in ("γ", "δ", "γ1")
                θ[Symbol("lap.", q)] = fill_in(θ[Symbol("lap.", q)], isnew, 0.0)
            end
            θ[Symbol("lap.u_rd")] = fill_in(θ[Symbol("lap.u_rd")], isnew, randn(rng, count(isnew)))
            any(wnew) && (θ[Symbol("lap.u_wr")] = fill_in(θ[Symbol("lap.u_wr")], wnew, randn(rng, count(wnew))))
            push!(draws, (; θ...))
        end
    end
    [(; hidden = new, W, draws)]
end

# ---- laps: predicted and observed pace per driver and race ----
"Each driver-race's observed pace: median over its laps of y - (h - dc) - level - slope·fracc, centred in the race."
function observed(y, rest, js)
    r = y[js] .- rest[js]
    c, f = d.comp[js], d.fracc[js]
    ids = unique(c)
    # the race's fuel and track slope, within drivers
    rc, fc = copy(r), copy(f)
    for i in ids
        q = c .== i
        rc[q] .-= mean(r[q]); fc[q] .-= mean(f[q])
    end
    keep = abs.(rc) .< 3
    r = r .- (sum(rc[keep] .* fc[keep]) / sum(abs2, fc[keep])) .* f
    n = [count(==(i), c) for i in ids]
    o = [median(r[c .== i]) for i in ids]
    ok = n .>= 10
    return ids[ok], o[ok] .- mean(o[ok]), n[ok]
end
lapsof = [findall(==(r), d.race) for r in eachindex(d.races)]
laprows, half = DataFrame(), Float64[]
for S in sets
    H, C = zeros(length(d.y)), zeros(length(d.y))
    hid = findall(in(Set(S.hidden)), d.races)
    P = Dict(r => Matrix{Float64}(undef, length(S.draws), 0) for r in hid)
    dcs = Vector{Vector{Float64}}()
    for θ in S.draws
        top, _, θl = split_draw(θ)
        h, dc = lap_means(top, θl, lm, lapage, jd, S.W, D.age_curve(top.τ_age, top.e_age, rm.args.age_basis))
        H .+= h; C .+= dc; push!(dcs, dc)
    end
    H ./= length(S.draws); C ./= length(S.draws)
    rest = H .- C
    obs = Dict(r => observed(d.y, rest, lapsof[r]) for r in eachindex(d.races))
    pace = Dict((r, i) => o for r in eachindex(d.races) for (i, o) in zip(obs[r][1], obs[r][2]))
    for r in hid
        ids, o, n = obs[r]
        one = [lapsof[r][findfirst(==(i), d.comp[lapsof[r]])] for i in ids]           # driver and car part: the same on every lap
        X = reduce(hcat, [dc[one] .- mean(dc[one]) for dc in dcs])
        seen = [q for q in eachindex(d.races) if d.race_season[q] == d.race_season[r] && q ∉ hid && (mode == "folds" || q < r)]
        avg = [(v = [pace[(q, i)] for q in seen if haskey(pace, (q, i))]; isempty(v) ? missing : mean(v)) for i in ids]
        last_ = [(q = filter(q -> q < r && haskey(pace, (q, i)), seen); isempty(q) ? missing : pace[(maximum(q), i)]) for i in ids]
        append!(
            laprows, DataFrame(
                event = d.races[r], driver = d.competitors[ids], laps = n, observed = o, model = vec(mean(X; dims = 2)),
                sd = vec(std(X; dims = 2)), q05 = [quantile(x, 0.05) for x in eachrow(X)], q95 = [quantile(x, 0.95) for x in eachrow(X)],
                season_avg = avg, last_race = last_, first_half = vec(mean(X[:, 1:(end ÷ 2)]; dims = 2)),
                second_half = vec(mean(X[:, (end ÷ 2 + 1):end]; dims = 2))
            )
        )
    end
end
CSV.write("output/heldout_$(name)_laps.csv", laprows)
both = dropmissing(laprows)
rmse(x) = sqrt(mean(abs2, x))
println("== Laps: $(length(unique(laprows.event))) unseen races, $(nrow(laprows)) driver-races ($(nrow(both)) with both baselines)")
@printf("spread of observed pace (sd) %.3f %%\n", std(laprows.observed))
for c in (:model, :season_avg, :last_race)
    s = [spearman(q[!, c], q.observed) for q in groupby(both, :event) if nrow(q) >= 6]
    @printf("  %-11s error (rms) %.3f %%, median abs %.3f %%; rank correlation per race: mean %.3f, worst %.2f\n", c, rmse(both[!, c] .- both.observed), median(abs.(both[!, c] .- both.observed)), mean(s), minimum(s))
end
e2 = combine(groupby(both, :event), [:model, :season_avg, :observed] => ((m, s, o) -> mean(abs2, s .- o) - mean(abs2, m .- o)) => :gain)
@printf("  model better than the season average in %d of %d races (mean gain in squared error %.4f ± %.4f)\n", count(>(0), e2.gain), nrow(e2), mean(e2.gain), std(e2.gain) / sqrt(nrow(e2)))
@printf("  90%% interval of the driver + car pace covers the observed pace in %.0f %%; needs %.2f × its sd plus %.3f %% race-day scatter\n", 100mean(laprows.q05 .<= laprows.observed .<= laprows.q95), 1.0, sqrt(max(rmse(laprows.model .- laprows.observed)^2 - mean(laprows.sd .^ 2), 0)))
@printf("  predictions from the first and second half of the draws differ by %.3f %% (rms)\n", rmse(laprows.first_half .- laprows.second_half))

# ---- results: who beats whom ----
mode == "next" && exit()
nt = length(g.y)
order_y = vcat(g.y, (g.lo .+ min.(g.hi, g.lo .+ 50)) ./ 2)               # gaps; a lapped car's interval midpoint, for ordering
partial = hasproperty(g.rows, :partial) ? vcat(g.rows.partial[g.rows.kind .== :timed], g.rows.partial[g.rows.kind .== :lapped]) : falses(length(order_y))
status = vcat(g.rows.classified[g.rows.kind .== :timed], g.rows.classified[g.rows.kind .== :lapped])
fin = coalesce.(status, false) .& .!coalesce.(partial, false)
races, comps = vcat(g.t_race, g.c_race), vcat(g.t_comp, g.c_comp)
byrace = [findall(==(r), races) for r in eachindex(g.races)]
beaten = Dict{Tuple{Int, Int}, Float64}()                                 # share of the classified field each driver beat
for r in eachindex(g.races)
    js = filter(j -> fin[j], byrace[r]); length(js) > 1 || continue
    for j in js
        beaten[(r, comps[j])] = mean(order_y[j] < order_y[i] for i in js if i != j)
    end
end
pairs_ = DataFrame()
rng = Xoshiro(11)
for S in sets
    hidr = [r for r in eachindex(g.races) if rowev[first(byrace[r])] in Set(S.hidden)]
    win = Dict{Int, Matrix{Float64}}(r => (js = filter(j -> fin[j], byrace[r]); zeros(length(js), length(js))) for r in hidr)
    for θ in S.draws
        top, θr, _ = split_draw(θ)
        μ, q, λ = race_means(top, θr, rm, jd, cov, R.s, D.age_curve(top.τ_age, top.e_age, rm.args.age_basis))
        ρ, λ2 = logistic(θr.a_ρ), exp(θr.a_λ + θr.δ_λ2)
        for r in hidr
            js = filter(j -> fin[j], byrace[r])
            z = [μ[j] + θr.σ * randn(rng) + (rand(rng) < q[j] ? randexp(rng) * (rand(rng) < ρ ? λ2 : λ[j]) : 0.0) for j in js]
            win[r] .+= z .< z'
        end
    end
    for r in hidr
        js = filter(j -> fin[j], byrace[r])
        n, seas = length(js), g.race_season[r]
        seen = [q for q in eachindex(g.races) if g.race_season[q] == seas && q ∉ hidr]
        avg(c) = (v = [beaten[(q, c)] for q in seen if haskey(beaten, (q, c))]; isempty(v) ? missing : mean(v))
        A = [avg(comps[j]) for j in js]
        for i in 1:n, k in (i + 1):n
            order_y[js[i]] == order_y[js[k]] && continue
            push!(pairs_, (; event = rowev[js[i]], a = g.competitors[comps[js[i]]], b = g.competitors[comps[js[k]]], p = win[r][i, k] / length(S.draws), a_ahead = order_y[js[i]] < order_y[js[k]], avg_a = A[i], avg_b = A[k]); promote = true)
        end
    end
end
CSV.write("output/heldout_$(name)_pairs.csv", pairs_)
pp = dropmissing(pairs_); pp = pp[pp.avg_a .!= pp.avg_b, :]
right(p, a) = (p > 0.5) == a
println("== Results: $(length(unique(pairs_.event))) unseen races, $(nrow(pairs_)) pairs of finishers ($(nrow(pp)) with a season average for both)")
@printf("  model picks the car ahead in %.1f %% of pairs, the season average in %.1f %%\n", 100mean(right.(pp.p, pp.a_ahead)), 100mean((pp.avg_a .> pp.avg_b) .== pp.a_ahead))
@printf("  Brier score %.3f (0.25 = guessing)\n", mean(abs2, pp.p .- pp.a_ahead))
q = [p > 0.5 ? (p, a) : (1 - p, !a) for (p, a) in zip(pairs_.p, pairs_.a_ahead)]
println("  calibration (predicted → happened): ", join([(b = [x for x in q if lo <= x[1] < lo + 0.1001]; @sprintf("%.0f%% → %.0f%% (%d)", 100mean(first.(b)), 100mean(last.(b)), length(b))) for lo in 0.5:0.1:0.9], ", "))
dec = combine(groupby(transform(pp, :event => ByRow(e -> parse(Int, e[1:3]) * 10) => :decade), :decade), [:p, :a_ahead] => ((p, a) -> 100mean(right.(p, a))) => :model, [:avg_a, :avg_b, :a_ahead] => ((x, y, a) -> 100mean((x .> y) .== a)) => :average, nrow => :pairs)
println("  by decade: ", join([@sprintf("%ds %.0f%% vs %.0f%%", r.decade, r.model, r.average) for r in eachrow(sort(dec, :decade))], ", "))
