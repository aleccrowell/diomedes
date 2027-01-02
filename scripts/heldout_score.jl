# Score the held-out fits of the joint model (#120, heldout.jl).
#
#   julia --project scripts/heldout_score.jl <split> [K=4] [tcirc=true|false|both] [skip=0] [thin=1]
#
# What is predicted (`race_stat`) is the same raw number for the model and the baselines, per driver-race:
# - laps (2021 on): the median of the driver's clean laps, against the mean of the race's drivers;
# - results (1950-2020): the finisher's gap, against the race's finishers.
# For `pairs` also the driver against their team-mates in that race, which leaves the car out.
# The model's prediction is a simulated race per draw: driver, car and race-day scatter, tyres, traffic and stints as they
# were, lap noise and losses. Baselines, from the driver-races the fit saw:
# - `groups`: driver and car-season effects (and driver-season ones where the driver's season was seen), shrunken, with
#   penalties by cross-validation;
# - `season`: the driver's average over the season (races, forecast);
# - `last`: their latest race seen before it (races, forecast);
# - `field`: no difference between drivers.
# A baseline spreads by its own cross-validated errors. Scores are averaged within a race first: races are the evidence.
# Writes output/heldout_<split>_K<K>_{laps,results}.csv, a row per driver-race and predictor.
using Diomedes, Statistics, Printf, Random, Serialization, DataFrames, CSV
import Turing
include("gap_data.jl"); include("joint_setup.jl"); include("joint_terms.jl"); include("heldout_metrics.jl")
opt(k, d) = (i = findfirst(a -> startswith(a, k * "="), ARGS); i === nothing ? d : String(split(ARGS[i], "="; limit = 2)[2]))
what, K = ARGS[1], parse(Int, opt("K", "4"))
skip_, thin = parse(Int, opt("skip", "0")), parse(Int, opt("thin", "1"))
variants = opt("tcirc", "true") == "both" ? [true, false] : [opt("tcirc", "true") == "true"]

function fold_draws(tag)
    fs = filter(isfile, ["output/$(tag)_block$j.jls" for j in 1:60])
    isempty(fs) && return nothing
    ch = reduce(vcat, Diomedes.block_chain.(fs))
    return [nest_draw(Diomedes.draw_params(ch, i)) for i in (skip_ + 1):thin:size(ch[:σ_a], 1)]
end

"One simulated data set of a part, from a draw: its clean laps, or its results."
function simulate_part(rng, part, θ, full)
    part == "laps" || (r = race_row_terms(θ, full); return [r.μ[i] + r.σ * randn(rng) + (rand(rng) < r.q[i] ? randexp(rng) * (rand(rng) < r.ρ ? r.λ2 : r.λ[i]) : 0.0) for i in eachindex(r.μ)])
    c = lap_row_terms(θ, full).clean
    return [c.e[j] + c.σ[j] * randn(rng) + (rand(rng) < c.q[j] ? c.λ[j] * randexp(rng) : 0.0) for j in eachindex(c.e)]
end

R, Ls = joint_race_model(), Dict(tc => joint_lap_model(; tcirc = tc) for tc in variants)
fulls = Dict(tc => joint_effects(R.rm, Ls[tc].lm, JointDrivers(R.g, Ls[tc].d); dev = :scaled) for tc in variants)
g, d = R.g, Ls[variants[1]].d
raceteam, lapteam = entry_teams(R, Ls[variants[1]])
status = vcat(g.rows.classified[g.rows.kind .== :timed], g.rows.classified[g.rows.kind .== :lapped])
partial = hasproperty(g.rows, :partial) ? vcat(g.rows.partial[g.rows.kind .== :timed], g.rows.partial[g.rows.kind .== :lapped]) : falses(length(status))
finished = findall(coalesce.(status, false) .& .!coalesce.(partial, false))
parts = Dict(
    "laps" => (; y = d.y, use = eachindex(d.y), comp = d.comp, race = d.race, drivers = d.competitors, event = d.races, team = Dict((a, e) => t for (a, e, t) in lapteam), min_rows = 10),
    "results" => (;
        y = vcat(g.y, (g.lo .+ g.hi) ./ 2), use = finished, comp = vcat(g.t_comp, g.c_comp), race = vcat(g.t_race, g.c_race), drivers = g.competitors,
        event = [g.rows.event_id[i] for i in Diomedes.race_first_rows(g)], team = Dict((a, e) => t for (a, e, t) in raceteam), min_rows = 1,
    ),
)
ids(v) = (u = Dict(x => i for (i, x) in enumerate(unique(v))); [u[x] for x in v])

for part in (what == "forecast" ? ["laps"] : ["laps", "results"])
    P = parts[part]
    S = StatRows(P.comp[P.use], P.race[P.use]; P.min_rows)
    s = race_stat(P.y[P.use], S)
    who, ev = P.drivers[S.comp], P.event[S.race]
    team = [P.team[(a, e)] for (a, e) in zip(who, ev)]
    seas = first.(split.(ev, "-"))
    mates = [[j for j in q if j != i && team[j] == team[i]] for (i, q) in ((i, S.byrace[findfirst(b -> i in b, S.byrace)]) for i in eachindex(s))]
    out, halves = DataFrame(), Float64[]
    for k in 1:K
        H = heldout_entries(what, k, K, R, Ls[variants[1]])
        hidden, scored = Set(H.hidden), Set(H.scored)
        seen, new = findall(i -> (who[i], ev[i]) ∉ hidden, eachindex(s)), findall(i -> (who[i], ev[i]) in scored, eachindex(s))
        isempty(new) && continue
        rng = Xoshiro(100 + k)
        X = Dict{String, Matrix{Float64}}()                       # predictor => draws × all driver-races of the part
        for tc in variants
            dr = fold_draws(heldout_tag(what, k, K, tc))
            dr === nothing && (println("no draws of fold $k, tcirc = $tc"); continue)
            A = reduce(vcat, [race_stat(simulate_part(rng, part, θ, fulls[tc])[P.use], S)' for θ in dr])
            X[tc == variants[1] ? "model" : "model without traffic by circuit"] = A
            h = size(A, 1) ÷ 2
            tc == variants[1] && append!(halves, vec(mean(A[1:h, new]; dims = 1) .- mean(A[(h + 1):end, new]; dims = 1)) ./ vec(std(A[:, new]; dims = 1)))
        end
        isempty(X) && continue
        n = size(X["model"], 1)
        spread(point, res) = [point[j] + rand(rng, res) for _ in 1:n, j in eachindex(point)]
        carseason = ids(collect(zip(team, seas)))
        base(G) = group_baseline(s, S.race, G, seen, eachindex(s))
        X["groups"] = spread(base(what == "pairs" ? [S.comp, carseason] : [S.comp, carseason, ids(collect(zip(S.comp, seas)))])...)
        X["field"] = spread(zeros(length(s)), s[seen])
        if what != "pairs"
            X["season"] = spread(base([ids(collect(zip(S.comp, seas)))])...)
            isseen = falses(length(s)); isseen[seen] .= true
            last_(i) = (q = [j for j in findall(==(S.comp[i]), S.comp) if isseen[j] && S.race[j] < S.race[i]]; isempty(q) ? NaN : s[q[argmax(S.race[q])]])
            l = [last_(i) for i in eachindex(s)]
            res = filter(isfinite, s[seen] .- l[seen])
            X["last"] = spread(ifelse.(isnan.(l), 0.0, l), res)
        end
        for (name, A) in X, (against, T, y, use) in (
                    ("field", A, s, new),
                    (what == "pairs" ? (("team-mates", reduce(hcat, [A[:, i] .- (isempty(mates[i]) ? NaN : 1.0) .* vec(mean(A[:, isempty(mates[i]) ? [i] : mates[i]]; dims = 2)) for i in eachindex(s)]), [isempty(mates[i]) ? NaN : s[i] - mean(s[mates[i]]) for i in eachindex(s)], filter(i -> !isempty(mates[i]) && all(j -> (who[j], ev[j]) ∉ hidden, mates[i]), new)),) : ())...,
                )
            isempty(use) && continue
            t = score_rows(name, T[:, use], y[use])
            t.against .= against; t.fold .= k; t.driver = who[use][t.row]; t.race = ev[use][t.row]; t.team = team[use][t.row]
            append!(out, t)
        end
    end
    isempty(out) && continue
    CSV.write("output/heldout_$(what)_K$(K)_$(part).csv", select(out, Not(:row)))
    println("== $part, against the $(part == "laps" ? "median clean lap" : "gaps") of the race (lower CRPS, MAE and RMSE are better; coverage should be 0.90 and 0.50)")
    for q in groupby(out, :against)
        println("-- against the $(q.against[1])")
        show(summarise(DataFrame(q)); allcols = true, allrows = true); println()
    end
    @printf("the model's predictions from the first and second half of the draws differ by %.2f of their sd (rms)\n", sqrt(mean(abs2, halves)))
end
