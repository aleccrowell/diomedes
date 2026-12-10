# Findings

Every F1 result on these pages comes from one model fit: the joint race + lap
model, fitted to every F1 race from 1950 to 2026 (2026 through the races run
when it was fitted). It has two parts, fitted together:

- **The race part**, 1950–2020: the pace + loss model on finishing gaps from the
  Jolpica API, with every classified finisher, lapped cars as intervals, and
  retirements from 1996 as partial gaps.
- **The lap part**, 2021–2026: the lap-time model on every lap (Jolpica lap
  times with reconciled pit stops), with the tyres, starts and track conditions
  on each lap from FastF1 and OpenF1.

The parts cover different seasons, so no race is counted twice. What joins
them is the drivers: each driver has **one ability**, one career slope and one
incident-proneness offset, shared by both parts, and the population age curve
is shared too. Drivers who raced both before and after the end of 2020 have a
lap deviation on top, the difference between their pace on laps from 2021 and
their ability (see [Drivers in both parts](@ref)). Seasons and car-seasons to
2020 come from the race part, from 2021 from the lap part.

```@raw html
<div id="manifest-table"></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/manifest.json").then(r => r.json()).then(m => {
  const dr = m.drivers || {};
  const cv = m.convergence || {};
  const groups = cv.groups || {};
  const grow = Object.entries(groups).map(([k, v]) =>
    `<tr><td>${k}</td><td>${v.n}</td><td>${v.max_rhat}</td><td>${v.min_ess}</td><td>${v.over_105}</td></tr>`).join("");
  const lj = (m.mean_logjoint_by_chain || []).join(", ");
  document.getElementById("manifest-table").innerHTML =
    `<table><tbody>
       <tr><th>Model</th><td>${m.model}</td></tr>
       <tr><th>Fit</th><td><code>${m.fit}</code></td></tr>
       <tr><th>Race data</th><td>${m.race_data}</td></tr>
       <tr><th>Lap data</th><td>${m.lap_data}</td></tr>
       <tr><th>Drivers</th><td>${dr.total}: ${dr.race} in the race part, ${dr.lap} in the lap part, ${dr.both} in both</td></tr>
       <tr><th>Posterior</th><td>${m.chains} chains × ${m.draws_per_chain} draws, ${cv.divergences} divergence(s)${lj ? `; mean log density by chain ${lj}` : ""}</td></tr>
       <tr><th>Convergence</th><td>identified quantities: worst R-hat ${cv.max_rhat}, min bulk ESS ${cv.min_ess}; by group (number of quantities, worst R-hat, min ESS, how many with R-hat over 1.05):
         <table><thead><tr><th>group</th><th>n</th><th>R-hat</th><th>ESS</th><th>&gt; 1.05</th></tr></thead><tbody>${grow}</tbody></table></td></tr>
       <tr><th>Exported</th><td>${m.date} by <code>${m.exported_by}</code> at commit <code>${m.export_commit}</code></td></tr>
     </tbody></table>`;
});
</script>
```

The race part is the pace + loss model with race-duration and random-walk era
terms for incidents, a pace scale by season, big incident losses, in-season car
development, car-season circuit slopes, walls and rain on incidents, and
chassis and engine walks over seasons with a works-team term (see
[Which pace model to use](@ref)). The lap part is the lap-time model, with
driver and car effects on every lap so that both parts measure a share of total
time and no scale factor links them. The model is [`joint_effects`](@ref).

## Reading the numbers

- **Units.** Effects are in % of race time, on a log scale. Negative is
  faster: a driver effect of −2 means about 2% quicker than the average driver
  in the data over a race distance, all else equal.
- **Drivers** are in average-season units: in the race part the pace scale κ
  stretches or shrinks every gap in a season, and driver abilities are
  expressed at κ = 1. Rankings use **race pace**: open-track pace (the
  ability) plus the time a driver's incident proneness adds or saves in a
  reference race of the race part.
- **2021–2026 drivers** are on the same scale as earlier ones through the
  shared ability, but the link is short: the lap part covers six seasons, the
  race part ends in 2020, and drivers who started from 2021 are tied to the past
  only through the drivers who raced on both sides.
- **Car-season effects** are relative to the other cars in the same season
  only. Comparing cars across seasons needs the drivers that link them, and
  isn't what these numbers measure.
- **Intervals** are 90% posterior intervals.

## Pages

- [Drivers](drivers.md): rankings with uncertainty, every driver in one
  explorable chart, the lap deviations of drivers in both parts, and speed
  against incident proneness.
- [Driver vs car](explorer.md): every driver-season split into the driver's
  part and the car's part.
- [Cars](cars.md): each season's field, dominant cars, and in-season
  development.
- [Careers](careers.md): the shared age curve, and drivers whose
  trajectories differed most.
- [Eras](eras.md): how spread out results were, and time lost to
  incidents, season by season.
- [Lap times](laps.md): the lap part, 2021–2026, with the tyres and weather on
  each lap.
- [Data downloads](data.md): every table behind the charts, with its columns
  and units.

[Rallying (WRC)](wrc.md) is separate: drivers and cars from WRC stage times,
2018–2025, from its own model, not part of the joint fit.
