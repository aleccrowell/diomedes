# Rallying (WRC)

The pace + loss model fitted to World Rally Championship stage times,
2018–2026, top two tiers (Rally1, including WRC cars, and Rally2, including R5).
Each special stage is a "race". Cars are grouped by manufacturer × tier ×
season. Only driven times are used: times the organisers assigned (to crews who
missed a stage or were stopped by a red flag) and super specials are left out.
The model has rally terms the F1 model doesn't
([#82](https://github.com/aleccrowell/diomedes/issues/82)):
- each stage's level is drawn around its rally's;
- the stage's surface (gravel, tarmac, snow, and Monte Carlo's snow and ice on
  tarmac) shifts each car-season's and each driver's pace, and the chance and
  size of time losses;
- each crew's place on the road that day, by surface;
- the stage's length in km sets how likely and how large time losses are.

See [Data handling](@ref) for how rally data differs from F1.

```@raw html
<div id="manifest-wrc"></div>
<script>
fetch(documenterBaseURL + "/assets/data/wrc/manifest.json").then(r => r.json()).then(m => {
  document.getElementById("manifest-wrc").innerHTML =
    `<p><small>Model <code>${m.model}</code>. Data: ${m.data}. Convergence: ${m.convergence.replace(/(https:\S+)/, '<a href="$1">#82</a>')}.
     Exported ${m.date}.</small></p>`;
});
</script>
```

```@raw html
<div class="admonition is-info"><header class="admonition-header">Relative to whom?</header>
<div class="admonition-body"><p>Driver effects are relative to the average of the
<span class="diomedes-stat" data-path="assets/data/wrc/drivers.csv" data-stat="count" data-format="int">…</span>
drivers in the data, most of them amateurs in Rally2 cars. That's why the fastest
driver sits
<span class="diomedes-stat" data-path="assets/data/wrc/drivers.csv" data-stat="min" data-x="mean" data-format="1">…</span>%
from the average. Stage results are much noisier than F1 races.</p></div></div>
```

## Drivers

```@raw html
<div id="fig-wrc-drivers" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-wrc-drivers", {
  data: { url: "assets/data/wrc/drivers.csv",
          format: { type: "csv", parse: { mean: "number", sd: "number", q05: "number", q95: "number", stages: "number" } } },
  params: [
    { name: "top", value: 25, bind: { input: "range", min: 10, max: 60, step: 5, name: "Drivers shown " } },
    { name: "minstages", value: 300, bind: { input: "range", min: 20, max: 1000, step: 20, name: "Minimum stages " } }
  ],
  transform: [
    { filter: "datum.stages >= minstages" },
    { window: [{ op: "row_number", as: "rank" }], sort: [{ field: "mean", order: "ascending" }] },
    { filter: "datum.rank <= top" }
  ],
  width: "container", height: { step: 16 },
  encoding: {
    y: { field: "name", type: "nominal", sort: { field: "mean", order: "ascending" }, title: null },
    tooltip: [{ field: "name", title: "Driver" }, { field: "stages", title: "Stage times" },
              { field: "mean", title: "Effect (%)", format: ".2f" },
              { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "q05", type: "quantitative", title: "Driver effect, % of stage time (negative = faster)", scale: { zero: false } },
                  x2: { field: "q95" } } },
    { mark: { type: "point", filled: true, size: 45 }, encoding: { x: { field: "mean", type: "quantitative" } } }
  ]
});
</script>
```

## Cars by season

Manufacturer × tier effects within each season (negative = faster). Rally1
cars are about 4–5% faster than Rally2 cars, and the model separates the tiers'
car advantage from their drivers'.

```@raw html
<div id="fig-wrc-cars" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-wrc-cars", {
  data: { url: "assets/data/wrc/cars.csv",
          format: { type: "csv", parse: { season: "number", mean: "number", sd: "number", q05: "number", q95: "number",
                                          stage_times: "number" } } },
  transform: [{ filter: "datum.stage_times >= 50" }],
  width: "container", height: 360,
  encoding: {
    x: { field: "season", type: "ordinal", title: "Season" },
    y: { field: "mean", type: "quantitative", title: "Car effect within season, % (negative = faster)", scale: { reverse: true } },
    color: { field: "manufacturer", type: "nominal", title: "Manufacturer" },
    shape: { field: "tier", type: "nominal", title: "Tier" },
    tooltip: [{ field: "manufacturer", title: "Manufacturer" }, { field: "tier", title: "Tier" },
              { field: "season", title: "Season" }, { field: "stage_times", title: "Stage times" },
              { field: "mean", title: "Effect (%)", format: ".2f" },
              { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" }]
  },
  mark: { type: "point", filled: true, size: 80 }
});
</script>
```

Levels with at least 50 stage times. The vertical axis is reversed, so faster is
higher.

## Surfaces

Each driver's pace on tarmac, on snow, and in Monte Carlo's winter conditions
(on top of tarmac), against their own pace elsewhere, in % of stage time:
negative means relatively faster on that surface. Slopes are relative to the
field: a driver at 0 changes between surfaces as much as the average driver
does. A slope is only informed by stage times on and off the surface, so
drivers who ran only one surface are left out.

```@raw html
<div id="fig-wrc-surface" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-wrc-surface", {
  data: { url: "assets/data/wrc/surface.csv",
          format: { type: "csv", parse: { mean: "number", sd: "number", q05: "number", q95: "number", stage_times: "number" } } },
  params: [
    { name: "surf", value: "tarmac", bind: { input: "select", options: ["tarmac", "snow", "winter"], name: "Surface " } },
    { name: "top", value: 15, bind: { input: "range", min: 5, max: 30, step: 5, name: "Drivers at each end " } },
    { name: "minstages", value: 100, bind: { input: "range", min: 20, max: 500, step: 20, name: "Minimum stages on the surface " } }
  ],
  transform: [
    { filter: "datum.kind === 'driver' && datum.surface === surf && datum.stage_times >= minstages" },
    { window: [{ op: "row_number", as: "fast" }], sort: [{ field: "mean", order: "ascending" }] },
    { window: [{ op: "row_number", as: "slow" }], sort: [{ field: "mean", order: "descending" }] },
    { filter: "datum.fast <= top || datum.slow <= top" }
  ],
  width: "container", height: { step: 14 },
  encoding: {
    y: { field: "name", type: "nominal", sort: { field: "mean", order: "ascending" }, title: null },
    tooltip: [{ field: "name", title: "Driver" }, { field: "surface", title: "Surface" },
              { field: "stage_times", title: "Stage times on it" },
              { field: "mean", title: "Slope (%)", format: ".2f" },
              { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "q05", type: "quantitative", title: "Pace on the surface vs elsewhere, % (negative = relatively faster)" },
                  x2: { field: "q95" } } },
    { mark: { type: "point", filled: true, size: 45 }, encoding: { x: { field: "mean", type: "quantitative" } } }
  ]
});
</script>
```

The fastest and slowest drivers on the chosen surface, among those with at least
the minimum number of stage times on it. Car-seasons have the same slopes, in
`surface.csv` (`kind` = car).

## Road position

On gravel the first cars on the road sweep away loose stones, so the later
starters run on a cleaner line. The model has a slope on the log of each crew's
place in the day's start list, centred within the stage, for each surface:

```@raw html
<table>
<thead><tr><th>Surface</th><th>Per unit log place, %</th><th>10th car vs 1st, %</th></tr></thead>
<tbody>
<tr><td>Gravel</td><td><span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==gravel" data-x="mean" data-format="2">…</span></td>
<td><span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==gravel" data-x="per_10x" data-format="2">…</span></td></tr>
<tr><td>Tarmac</td><td><span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==tarmac" data-x="mean" data-format="2">…</span></td>
<td><span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==tarmac" data-x="per_10x" data-format="2">…</span></td></tr>
<tr><td>Snow</td><td><span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==snow" data-x="mean" data-format="2">…</span></td>
<td><span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==snow" data-x="per_10x" data-format="2">…</span></td></tr>
</tbody></table>
```

Negative means later starters are faster. On gravel the 10th car on the road is
about 0.65% faster than the 1st, as sweeping predicts. On tarmac the effect
reverses: later cars are slower, plausibly because earlier cars cutting corners
drag gravel and dirt onto the road. On snow there is no clear effect.

## Time losses

The loss part of the model was written for incidents in F1: a small chance of a
large loss. On rally stages it takes up most stage times, with a typical loss
of a few percent. It captures the general right skew of stage
times (small mistakes, a cautious line, a slow section) as well as real
incidents, so it shouldn't be read as an incident rate.

## Download the data

```@raw html
<p><a class="diomedes-data" data-path="assets/data/wrc/drivers.csv"><code>drivers.csv</code></a>, <a class="diomedes-data" data-path="assets/data/wrc/cars.csv"><code>cars.csv</code></a>, <a class="diomedes-data" data-path="assets/data/wrc/surface.csv"><code>surface.csv</code></a>, <a class="diomedes-data" data-path="assets/data/wrc/road.csv"><code>road.csv</code></a>. Columns are described in <a href="../data/">Data downloads</a>.</p>
```
