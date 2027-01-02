# Scoring of held-out driver-races (#120), used by heldout_score.jl. No predictor sees the held-out results, all predict
# the same statistic of the raw data, and all give a sample from their predictive distribution.
using Statistics, Random, DataFrames, Printf

"""
    race_stat(y, S::StatRows) -> Vector

What is predicted, per driver-race: the median of the driver's rows `y` (their clean laps, in % of the race's median lap;
or their one finishing gap), less the mean over the race's drivers. Nothing in it comes from a model: tyres, traffic and
fuel are still in it.
"""
struct StatRows
    comp::Vector{Int}
    race::Vector{Int}
    rows::Vector{Vector{Int}}
    byrace::Vector{Vector{Int}}
end
function StatRows(comp, race; min_rows::Int = 1, min_drivers::Int = 5)
    D = Dict{Tuple{Int, Int}, Vector{Int}}()
    for j in eachindex(comp)
        push!(get!(D, (race[j], comp[j]), Int[]), j)
    end
    ks = sort!([k for (k, v) in D if length(v) >= min_rows])
    n = Dict{Int, Int}()
    foreach(k -> n[k[1]] = get(n, k[1], 0) + 1, ks)
    filter!(k -> n[k[1]] >= min_drivers, ks)
    rr = first.(ks)
    return StatRows(last.(ks), rr, [D[k] for k in ks], [findall(==(r), rr) for r in unique(rr)])
end
function race_stat(y, S::StatRows)
    s = [length(j) == 1 ? y[j[1]] : median(view(y, j)) for j in S.rows]
    for q in S.byrace
        s[q] .-= mean(view(s, q))
    end
    return s
end

"The continuous ranked probability score of a sample `x` for the outcome `y` (lower is better; in the outcome's units)."
function crps(x, y)
    z = sort(x)
    n = length(z)
    return mean(abs.(z .- y)) - sum((2i - n - 1) * z[i] for i in 1:n) / n^2
end

"""
    fit_groups(s, w, G, λ) -> Vector{Vector{Float64}}

Shrunken effects of the groupings `G` (each a vector of group ids, 0 for none) on `s`: the additive model
s = Σ_g effect + ε with ridge penalties λ, by backfitting. The strongest baseline: with drivers and car-seasons it splits
the two as the model does, from the same results.
"""
function fit_groups(s, G, λ; iters::Int = 200)
    E = [zeros(max(maximum(g; init = 0), 1)) for g in G]
    r = copy(s)
    for _ in 1:iters
        δ = 0.0
        for (g, e, l) in zip(G, E, λ)
            num, n = zeros(length(e)), zeros(length(e))
            for i in eachindex(r)
                g[i] > 0 && (num[g[i]] += r[i] + e[g[i]]; n[g[i]] += 1)
            end
            new = num ./ (n .+ l)
            δ = max(δ, maximum(abs, new .- e))
            for i in eachindex(r)
                g[i] > 0 && (r[i] += e[g[i]] - new[g[i]])
            end
            e .= new
        end
        δ < 1.0e-6 && break
    end
    return E
end
predict_groups(E, G) = [sum(g[i] > 0 && g[i] <= length(e) ? e[g[i]] : 0.0 for (g, e) in zip(G, E)) for i in eachindex(G[1])]

"""
    group_baseline(s, race, G, seen, new; λs) -> (point for `new`, residuals)

`fit_groups` on the rows `seen`, penalties chosen by 5-fold cross-validation over the seen races; the residuals are the
cross-validated ones, by which its predictions spread.
"""
function group_baseline(s, race, G, seen, new; λs = (0.3, 1.0, 3.0, 10.0, 30.0), rng = Xoshiro(9))
    sub(G, i) = [g[i] for g in G]
    rs = shuffle(rng, unique(race[seen])); fold = Dict(r => mod1(k, 5) for (k, r) in enumerate(rs))
    function cv(λ)
        e = zeros(length(seen))
        for f in 1:5
            out = findall(i -> fold[race[i]] == f, seen)
            isempty(out) && continue
            tr = seen[setdiff(eachindex(seen), out)]
            e[out] .= s[seen[out]] .- predict_groups(fit_groups(s[tr], sub(G, tr), λ), sub(G, seen[out]))
        end
        return e
    end
    λ = fill(3.0, length(G))
    for _ in 1:2, k in eachindex(G)             # one penalty at a time, twice over
        λ[k] = argmin(l -> mean(abs, cv([j == k ? l : λ[j] for j in eachindex(G)])), λs)
    end
    return predict_groups(fit_groups(s[seen], sub(G, seen), λ), sub(G, new)), cv(λ)
end

"One row per held-out driver-race and predictor from its predictive sample `X` (draws × driver-races)."
function score_rows(name, X, obs)
    q(p) = [quantile(view(X, :, j), p) for j in axes(X, 2)]
    return DataFrame(;
        predictor = name, row = eachindex(obs), mean = vec(mean(X; dims = 1)), median = q(0.5), lo90 = q(0.05), hi90 = q(0.95), lo50 = q(0.25), hi50 = q(0.75),
        crps = [crps(view(X, :, j), obs[j]) for j in eachindex(obs)], pit = [mean(view(X, :, j) .< obs[j]) for j in eachindex(obs)], observed = obs,
    )
end

"The predictors compared: each race's mean first, then over races, with the spread between races as the error."
function summarise(T; ref = "model")
    out = DataFrame()
    P = Dict(string(k.predictor) => DataFrame(g) for (k, g) in pairs(groupby(T, :predictor)))
    byrace(t, f) = DataFrame(v = [mean(f(q)) for q in groupby(t, :race)])
    for (name, t) in sort(collect(P); by = first)
        m(f) = byrace(t, f).v
        both = innerjoin(select(t, :race, :driver, :crps), select(P[ref], :race, :driver, :crps => :ref), on = [:race, :driver])
        d = combine(groupby(both, :race), [:crps, :ref] => ((a, b) -> mean(a .- b)) => :v).v
        push!(
            out, (;
                predictor = name, races = length(m(x -> x.crps)), rows = nrow(t), crps = mean(m(x -> x.crps)), mae = mean(m(x -> abs.(x.median .- x.observed))),
                rmse = sqrt(mean(m(x -> (x.mean .- x.observed) .^ 2))), cover90 = mean(m(x -> x.lo90 .<= x.observed .<= x.hi90)), cover50 = mean(m(x -> x.lo50 .<= x.observed .<= x.hi50)),
                crps_vs_model = mean(d), se = std(d) / sqrt(max(length(d), 1)), model_better = mean(d .> 0),
            )
        )
    end
    return out
end
