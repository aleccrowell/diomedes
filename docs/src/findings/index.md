# Formula 1

Every F1 result on these pages comes from one model fit: the joint race + lap
model, fitted to every F1 race from 1950 to 2026.

## Two parts, one fit

The fit has two parts, fitted together, and each covers its own seasons:

- **The race part**, 1950–2020: the pace + loss model on finishing gaps from the
  Jolpica API, with every classified finisher (lapped cars as intervals before 1996) and
  retirements from 1996 as partial gaps.
- **The lap part**, 2021–2026: the lap-time model on every lap (Jolpica lap
  times with reconciled pit stops), with the tyres, starts and track conditions
  on each lap from FastF1 and OpenF1.

**Why the switch is at 2021.** The lap part needs to know, for each lap, which
tyre compound was on the car, the track temperature and whether rain was
falling, and it needs pit stops checked against the timing data. The timing
data give those from 2021. Earlier races have no laps of that kind, so they
enter through their finishing gaps.

**No race is counted twice.** Each race enters through one kind of data, never
both. A finishing gap is the sum of a driver's laps, so using the gap and the
laps of the same race would count it twice. "Both parts" never means both
kinds of data on the same race.

```@raw html
<p><b>What links the parts.</b> Each driver has <b>one ability</b>, shared by
both parts.
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-filter="race_rows>=1 & lap_races>=1" data-format="int">…</span>
drivers raced before and after 2021, so they have race results to 2020 and laps
from 2021. They tie the two parts together: their ability is measured mostly
from their results, and a <b>lap deviation</b> δ<sub>l</sub> takes up how their
pace on laps differs from it. The lap part has its own <b>pace scale</b>, because the
same ability is worth fewer % of a lap today than of an average season's race. Drivers who started in 2021 or later are placed
on the historical scale through them. The population age curve, each driver's
career slope and each driver's incident-proneness offset are shared by both
parts as well. The other
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-filter="lap_races==0" data-format="int">…</span>
drivers have race results only, and
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-filter="race_rows==0" data-format="int">…</span>
laps only.</p>
```

The lap deviations are on the Drivers page, under
[Drivers who raced before and after 2021](@ref).

**What doesn't carry across.** The season paths (the pace scale κ, and the
probability π and size λ of routine losses) are terms of the race part, so they
end in 2020. Car-seasons to 2020 come from the race part, split into chassis,
engine, works-team and residual parts, with in-season trends and circuit
slopes. Car-seasons from 2021 come from the lap part: each team's form, drifting
from race to race, with no split. Because the data and the terms change at
2021, a step between 2020 and 2021 in a driver's or a car's line can be the
change of method as much as a change on track.

### How the figures show it

```@raw html
<p>Figures that show drivers or seasons from both parts colour each result by
what measured it, under the legend title <i>Measured by</i>:</p>
<ul>
<li><span style="color:#4c78a8">&#9632;</span> <b>race results (1950–2020)</b>: the race part;</li>
<li><span style="color:#f58518">&#9632;</span> <b>laps (2021–2026)</b>: the lap part;</li>
<li><span style="color:#54a24b">&#9632;</span> <b>raced before and after 2021</b>: drivers with race results to 2020 and laps from 2021.</li>
</ul>
<p>On a season axis that crosses 2020/21, a dashed line between 2020 and 2021,
labelled <i>results → laps</i>, marks the switch. A figure that comes from one
part only says so beside it: <i>Race part, 1950–2020</i> or <i>Lap part,
2021–2026</i>.</p>
```

## The fit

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
       <tr><th>Drivers</th><td>${dr.total}: ${dr.race} with race results to 2020, ${dr.lap} with laps from 2021, ${dr.both} of them raced before and after 2021</td></tr>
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
one pace per driver and race on all its laps, and a pace scale of its own that puts
the shared abilities in % of today's laps. The model is [`joint_effects`](@ref).

## Reading the numbers

- **Units.** Effects are in % of race time, on a log scale. Negative is
  faster: a driver effect of −2 means about 2% quicker than the average driver
  in the data over a race distance, all else equal.
- **Drivers** are in average-season units: in the race part the pace scale κ
  stretches or shrinks every gap in a season, and driver abilities are
  expressed at κ = 1. The lap part has one such scale for 2021–2026, so a driver's
  **lap effect**, in % of a lap, is smaller than their ability. Rankings use **race pace**: open-track pace (the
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

- [Drivers](drivers.md): rankings with uncertainty and if generations differ, every driver in one
  explorable chart, the lap deviations of drivers who raced before and after
  2021, and speed against incident proneness.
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
- [Methodology](@ref): how the model answers the question, what it can and
  can't identify, and its limitations.
- [Data downloads](data.md): every table behind the charts, with its columns
  and units.
