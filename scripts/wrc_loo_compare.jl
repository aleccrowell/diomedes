# PSIS-LOO comparison of a new WRC fit with the published one on the stage times both fitted (#82).
#
#   julia --project scripts/wrc_loo_compare.jl [old model] [new model] [old fit dir]
#
# The published fit (wrc2018-2025) used every completed time, organiser-assigned ones and super specials
# included; the #82 fit (wrc2018-2026) uses driven times only and no super specials. The old data are rebuilt
# here without those filters, and the rows are joined on stage and driver. Each fit's own extra rows also
# inform its parameters, so the comparison is approximate. Writes output/wrc_loo_rows.csv.
using Diomedes, CSV, DataFrames, PosteriorStats, Serialization, Statistics, Printf

include("gap_data.jl")
old_model = get(ARGS, 1, "pl_dur_rw_kappa_cdrv_tdrv_fgam")
new_model = get(ARGS, 2, "pl_km_rw_kappa_big_cdrv_tdrv_dinc_rgam_surf_road")
olddir = get(ARGS, 3, "output")

# the published fit's data: every completed time in the top two tiers, 2018–2025
g_old = prepare_gaps(wrc_top_tiers(fetch_results(WRCTiming(), 2018:2025)); machine_key = wrc_machine_key)
println("old data: ", g_old, " (published fit: 54,494 times, 1,612 stages)")
_, g_new = gap_data("wrc2018-2026")
println("new data: ", g_new); flush(stdout)

old_chain = reduce(hcat, [rehash_chain!(deserialize(joinpath(olddir, "gap_wrc2018-2025_$(old_model)_chain$k.jls"))) for k in 1:4])
new_chain = gap_chains("wrc2018-2026", new_model)

rows(g) = DataFrame(race = g.races[vcat(g.t_race, g.c_race)], driver = g.competitors[vcat(g.t_comp, g.c_comp)],
                    season = g.race_season[vcat(g.t_race, g.c_race)])
function loo_rows(chain, g, model)
    t = @elapsed r = loo(pointwise_loglik(chain, g, model))
    d = rows(g)
    d.k, d.elpd = r.psis_result.pareto_shape, r.pointwise.elpd
    println("$model: elpd_loo $(round(sum(d.elpd); digits = 1)) on $(nrow(d)) rows; k > 0.7 in $(count(>(0.7), d.k)) ($(round(t / 60; digits = 1)) min)")
    flush(stdout)
    return d
end
a, b = loo_rows(old_chain, g_old, old_model), loo_rows(new_chain, g_new, new_model)
j = innerjoin(rename(a, :k => :k_a, :elpd => :elpd_a), select(rename(b, :k => :k_b, :elpd => :elpd_b), Not(:season));
              on = [:race, :driver])
CSV.write("output/wrc_loo_rows.csv", j)
d = j.elpd_b .- j.elpd_a
show_gain(lbl, m) = @printf("%-30s rows %6d  Δelpd (new − old) %8.1f  se %6.1f  per row %.4f\n", lbl, sum(m), sum(d[m]),
                            sqrt(sum(m)) * std(d[m]), mean(d[m]))
ok = (j.k_a .<= 0.7) .& (j.k_b .<= 0.7)
println("shared rows: $(nrow(j)) (old $(nrow(a)), new $(nrow(b)))")
show_gain("shared rows", trues(nrow(j)))
show_gain("k ≤ 0.7 in both", ok)
for s in sort(unique(j.season))
    show_gain("season $s, k ≤ 0.7 both", (j.season .== s) .& ok)
end
@printf("high-k (> 0.7) on shared rows: old %d, new %d\n", count(>(0.7), j.k_a), count(>(0.7), j.k_b))
