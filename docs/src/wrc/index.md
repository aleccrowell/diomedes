# Rallying (WRC)

Who was fast in the World Rally Championship, and how much of it was the car?
These pages fit the same question as the F1 pages to WRC stage times, with a
model of its own: the pace + loss model with terms for what rallying has and
circuit racing doesn't (the surface, the place on the road, rallies of many
stages).

- **Data:** every driven stage time in the top two tiers, 2018–2026: Rally1
  (including the WRC cars before 2022) and Rally2 (including R5 before 2020),
  from the timing API behind wrc.com.
- **Each special stage is a "race".** Cars are grouped by manufacturer × tier ×
  season.
- **Effects** are in % of stage time, on a log scale; negative is faster.

```@raw html
<div id="manifest-wrc"></div>
<script>
fetch(documenterBaseURL + "/assets/data/wrc/manifest.json").then(r => r.json()).then(m => {
  const r = m.rows || {}, cv = m.convergence || {};
  const grow = Object.entries(cv.groups || {}).map(([k, v]) =>
    `<tr><td>${k}</td><td>${v.max_rhat}</td><td>${v.min_ess}</td></tr>`).join("");
  document.getElementById("manifest-wrc").innerHTML =
    `<table><tbody>
       <tr><th>Model</th><td><code>${m.model}</code></td></tr>
       <tr><th>Data</th><td>${m.data}</td></tr>
       <tr><th>Size</th><td>${r.stage_times} stage times, ${r.drivers} drivers, ${r.car_seasons} car-seasons,
         ${r.stages} stages, ${r.rallies} rallies</td></tr>
       <tr><th>Posterior</th><td>${m.chains} chains × ${m.draws_per_chain} draws, ${cv.divergences} divergence(s)</td></tr>
       <tr><th>Convergence</th><td>identified quantities: worst R-hat ${cv.max_rhat}, min bulk ESS ${cv.min_ess}; by group:
         <table><thead><tr><th>group</th><th>R-hat</th><th>ESS</th></tr></thead><tbody>${grow}</tbody></table></td></tr>
       <tr><th>Exported</th><td>${m.date} by <code>${m.exported_by}</code> at commit <code>${m.export_commit}</code></td></tr>
     </tbody></table>`;
});
</script>
```

The convergence groups are described in [The WRC model](@ref).

## Reading the numbers

- **Drivers** are relative to the average driver in the data, most of whom are
  amateurs in Rally2 cars: the fastest professionals sit about 8% from the
  average on typical pace (routine slips included), and further on race pace,
  which adds the time their low proneness to big losses saves. Drivers are in average-season units
  (the pace scale κ stretches or shrinks every gap in a season).
- **Car-seasons** are relative to the other car-seasons of the same season, in
  both tiers together: the gap between a Rally1 and a Rally2 car of the same
  season is measured, a car's pace in 2019 against 2024 is not.
- **Surface slopes** are each driver's or car-season's pace on a surface against
  its own pace elsewhere, relative to the field.
- **Intervals** are 90% posterior intervals.

## Pages

- [Results](results.md): drivers, cars by season, surfaces, road position, and
  what the time losses mean on rally stages.
- [The WRC model](@ref): its terms, how it was fitted, and how it compares with
  the previous WRC fit.
- [Data and limitations](@ref "WRC data and limitations"): which stage times are
  used, the surface and road-position data, and what the model leaves out.
- [Data downloads](downloads.md): the tables behind the charts.
