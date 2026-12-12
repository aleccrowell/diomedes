# Results

Drivers, cars, surfaces and road position from the WRC model, fitted to stage
times of 2018–2026 (see the [overview](@ref "Rallying (WRC)") for the data and the fit,
and [The WRC model](@ref) for its terms). Effects are in % of stage time;
negative is faster. Points are posterior means and lines 90% intervals.

```@raw html
<div class="admonition is-info"><header class="admonition-header">Relative to whom?</header>
<div class="admonition-body"><p>Driver effects are relative to the average of the
<span class="diomedes-stat" data-path="assets/data/wrc/drivers.csv" data-stat="count" data-format="int">…</span>
drivers in the data, most of them amateurs in Rally2 cars. That's why the fastest
driver sits
<span class="diomedes-stat" data-path="assets/data/wrc/drivers.csv" data-stat="min" data-x="overall_mean" data-filter="stages>=300" data-format="1">…</span>%
from the average on race pace (among drivers with at least 300 stage times). Stage results are much noisier than F1 races.</p></div></div>
```

## Drivers

Drivers are ranked on **race pace**, as on the F1 pages: their **incident-free
pace** (how fast they are on a stage without losing time) plus the time their
proneness to losing time adds or saves, both in the same reference stage, one
with the average chance and size of time losses
([#188](https://github.com/aleccrowell/diomedes/issues/188)). Losing less time
than others is part of being fast on a rally. Incident-free pace alone is one
click away.

```@raw html
<div id="fig-wrc-drivers" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-wrc-drivers", {
  data: { url: "assets/data/wrc/drivers.csv",
          format: { type: "csv", parse: { mean: "number", sd: "number", q05: "number", q95: "number", stages: "number",
                                          overall_mean: "number", overall_q05: "number", overall_q95: "number",
                                          incident_part_mean: "number" } } },
  params: [
    { name: "top", value: 25, bind: { input: "range", min: 10, max: 60, step: 5, name: "Drivers shown " } },
    { name: "minstages", value: 300, bind: { input: "range", min: 20, max: 1000, step: 20, name: "Minimum stages " } },
    { name: "measure", value: "race pace",
      bind: { input: "radio", options: ["race pace", "incident-free pace"], name: "Measure " } }
  ],
  transform: [
    { filter: "datum.stages >= minstages" },
    { calculate: "measure == 'race pace' ? datum.overall_mean : datum.mean", as: "m" },
    { calculate: "measure == 'race pace' ? datum.overall_q05 : datum.q05", as: "lo" },
    { calculate: "measure == 'race pace' ? datum.overall_q95 : datum.q95", as: "hi" },
    { window: [{ op: "row_number", as: "rank" }], sort: [{ field: "m", order: "ascending" }] },
    { filter: "datum.rank <= top" }
  ],
  width: "container", height: { step: 16 },
  encoding: {
    y: { field: "name", type: "nominal", sort: { field: "m", order: "ascending" }, title: null },
    tooltip: [{ field: "name", title: "Driver" }, { field: "stages", title: "Stage times" },
              { field: "overall_mean", title: "Race pace (%)", format: ".2f" },
              { field: "overall_q05", title: "Race pace 5%", format: ".2f" }, { field: "overall_q95", title: "Race pace 95%", format: ".2f" },
              { field: "mean", title: "Incident-free pace (%)", format: ".2f" },
              { field: "incident_part_mean", title: "Time-loss part (%)", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6, color: "@driver" },
      encoding: { x: { field: "lo", type: "quantitative", title: "% of stage time (negative = faster)", scale: { zero: false } },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 45, color: "@driver" }, encoding: { x: { field: "m", type: "quantitative" } } }
  ]
});
</script>
```

Race pace sits further from the average than incident-free pace: on a rally
stage a crew loses some time more often than not, so a professional's low
proneness to losing time saves a lot against the average driver, most of whom
are amateurs.

## Pace and time losses

The model gives each driver an offset on the log-odds of losing time on a stage
([#188](https://github.com/aleccrowell/diomedes/issues/188)). On rally stages
the loss part takes up much of the routine spread of stage times (a small
mistake, a cautious line), as well as real incidents (see
[Time losses](@ref "Time losses")), so the offset measures how often a driver
loses time, not only how often they crash. To compare it with pace, each
driver gets:

- **incident-free pace:** the driver effect, as in the ranking above;
- **time-loss part:** the time their proneness would add or save in the same
  reference stage, with the average chance and size of losses. This is the
  change in that stage's loss probability from their offset, times the
  expected cost of a loss.

Both are % of stage time, so they add up to race pace. Negative is faster.

```@raw html
<div id="fig-wrc-losses" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-wrc-losses", {
  data: { url: "assets/data/wrc/drivers.csv",
          format: { type: "csv", parse: { stages: "number", pace_part_mean: "number", incident_part_mean: "number",
                                          overall_mean: "number", overall_q05: "number", overall_q95: "number",
                                          incident_mean: "number" } } },
  params: [
    { name: "minstages", value: 300, bind: { input: "range", min: 20, max: 1000, step: 20, name: "Minimum stages " } },
    { name: "search", value: "", bind: { input: "text", placeholder: "e.g. Ogier", name: "Highlight driver " } }
  ],
  transform: [
    { filter: "datum.stages >= minstages" },
    { calculate: "search != '' && indexof(lower(datum.name), lower(search)) >= 0", as: "match" }
  ],
  width: "container",
  height: 420,
  layer: [
    { mark: { type: "rule", strokeDash: [4, 4], opacity: 0.4 }, encoding: { x: { datum: 0 } } },
    { mark: { type: "rule", strokeDash: [4, 4], opacity: 0.4 }, encoding: { y: { datum: 0 } } },
    { mark: { type: "circle" },
      params: [{ name: "zoom", select: "interval", bind: "scales" }],
      encoding: {
        x: { field: "pace_part_mean", type: "quantitative", title: "Incident-free pace, % of stage time (negative = faster)" },
        y: { field: "incident_part_mean", type: "quantitative",
             title: "Time-loss part, % of stage time (negative = loses less time)" },
        size: { field: "stages", type: "quantitative", title: "Stage times", scale: { range: [15, 300] } },
        color: { condition: { test: "datum.match", value: "@car" }, value: "@driver" },
        opacity: { condition: { test: "search == '' || datum.match", value: 0.8 }, value: 0.15 },
        tooltip: [
          { field: "name", title: "Driver" }, { field: "stages", title: "Stage times" },
          { field: "pace_part_mean", title: "Incident-free pace (%)", format: ".2f" },
          { field: "incident_part_mean", title: "Time-loss part (%)", format: ".2f" },
          { field: "overall_mean", title: "Race pace (%)", format: ".2f" },
          { field: "overall_q05", title: "Race pace 5%", format: ".2f" }, { field: "overall_q95", title: "Race pace 95%", format: ".2f" },
          { field: "incident_mean", title: "Loss log-odds offset", format: ".2f" }
        ] } }
  ]
});
</script>
```

```@raw html
<ul>
<li><b>The two go together closely.</b> Among drivers with at least 300 stage times, incident-free pace and the
  time-loss part correlate with r = <span class="diomedes-stat" data-path="assets/data/wrc/drivers.csv" data-stat="corr" data-x="pace_part_mean" data-y="incident_part_mean" data-filter="stages>=300">…</span>:
  the fastest drivers also lose the least time, much more so than in F1.</li>
<li><b>Rarely losing time is worth up to
  <span class="diomedes-stat" data-path="assets/data/wrc/drivers.csv" data-stat="min" data-x="incident_part_mean" data-filter="stages>=300">…</span>%</b>
  of stage time against the average driver; the most loss-prone drivers with at least 300 stage times lose up to
  <span class="diomedes-stat" data-path="assets/data/wrc/drivers.csv" data-stat="max" data-x="incident_part_mean" data-filter="stages>=300">…</span>%.</li>
</ul>
```

```@raw html
<div id="fig-wrc-overall" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-wrc-overall", {
  data: { url: "assets/data/wrc/drivers.csv",
          format: { type: "csv", parse: { stages: "number", pace_part_mean: "number", incident_part_mean: "number",
                                          overall_mean: "number", overall_q05: "number", overall_q95: "number" } } },
  params: [{ name: "minstages", value: 300, bind: { input: "range", min: 20, max: 1000, step: 20, name: "Minimum stages " } }],
  transform: [
    { filter: "datum.stages >= minstages" },
    { window: [{ op: "row_number", as: "rank" }], sort: [{ field: "overall_mean", order: "ascending" }] },
    { filter: "datum.rank <= 25" },
    { fold: ["pace_part_mean", "incident_part_mean"], as: ["component", "value"] },
    { calculate: "datum.component == 'pace_part_mean' ? 'incident-free pace' : 'time losses'", as: "component" }
  ],
  width: "container",
  height: { step: 16 },
  mark: { type: "bar" },
  encoding: {
    y: { field: "name", type: "nominal", title: null, sort: { field: "overall_mean", order: "ascending" } },
    x: { field: "value", type: "quantitative", stack: "zero", title: "% of stage time (negative = faster)" },
    color: { field: "component", type: "nominal", title: "Component", sort: ["incident-free pace", "time losses"],
             scale: { domain: ["incident-free pace", "time losses"], range: ["@driver", "@total"] } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "component", title: "Component" },
              { field: "value", title: "% of stage time", format: ".2f" },
              { field: "overall_mean", title: "Race pace (%)", format: ".2f" },
              { field: "overall_q05", title: "Race pace 5%", format: ".2f" }, { field: "overall_q95", title: "Race pace 95%", format: ".2f" }]
  }
});
</script>
```

The 25 fastest on race pace, each bar split into incident-free pace and the
time-loss part.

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
    { mark: { type: "rule", opacity: 0.6, color: "@driver" },
      encoding: { x: { field: "q05", type: "quantitative", title: "Pace on the surface vs elsewhere, % (negative = relatively faster)" },
                  x2: { field: "q95" } } },
    { mark: { type: "point", filled: true, size: 45, color: "@driver" }, encoding: { x: { field: "mean", type: "quantitative" } } }
  ]
});
</script>
```

The fastest and slowest drivers on the chosen surface, among those with at least
the minimum number of stage times on it. Car-seasons have the same slopes, in
`surface.csv` (`kind` = car).

## Road position

Each crew's place on the road that day matters, and how it matters depends on
the surface. The model has a level for each band of start places (1st, 2nd,
3rd, 4th–5th, 6th–8th, 9th–12th, 13th–20th, 21st–30th, 31st–50th, 51st on) on
each surface, a random walk over the bands, centred within each stage
([#182](https://github.com/aleccrowell/diomedes/issues/182)). The levels are
relative to the surface's average place, in % of stage time: negative is faster.

```@raw html
<div id="fig-wrc-road" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-wrc-road", {
  data: { url: "assets/data/wrc/road.csv",
          format: { type: "csv", parse: { bin: "number", rows: "number", mean: "number", sd: "number",
                                          q05: "number", q95: "number" } } },
  width: "container", height: 320,
  encoding: {
    x: { field: "places", type: "ordinal", sort: { field: "bin" }, title: "Place in the day's start list",
         axis: { labelAngle: 0 } },
    color: { field: "surface", type: "nominal", title: "Surface", sort: ["gravel", "tarmac", "snow"],
             scale: { domain: ["gravel", "tarmac", "snow"], range: ["@gravel", "@tarmac", "@snow"] } }
  },
  layer: [
    { mark: { type: "area", opacity: 0.15 },
      encoding: { y: { field: "q05", type: "quantitative", title: "% of stage time vs the surface's average place (negative = faster)" },
                  y2: { field: "q95" } } },
    { mark: { type: "line", strokeWidth: 2, point: { filled: true, size: 50 } },
      encoding: { y: { field: "mean", type: "quantitative" },
                  tooltip: [{ field: "surface", title: "Surface" }, { field: "places", title: "Start places" },
                            { field: "rows", title: "Stage times" },
                            { field: "mean", title: "Level (%)", format: ".2f" },
                            { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" }] } },
    { transform: [{ filter: "datum.bin == 10" }],
      mark: { type: "text", align: "left", dx: 8, fontWeight: "bold" },
      encoding: { y: { field: "mean", type: "quantitative" }, text: { field: "surface" } } }
  ]
});
</script>
```

Lines are posterior means, bands 90% intervals.

```@raw html
<ul>
<li><b>Gravel:</b> the first car on the road is <span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==gravel & bin==1" data-x="mean" data-format="2">…</span>% from the average place, the best places are
9th–20th (<span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==gravel & bin==7" data-x="mean" data-format="2">…</span>%), and the last starters lose time again (<span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==gravel & bin==10" data-x="mean" data-format="2">…</span>% from 51st on).
The first cars sweep loose stones off the line; once it is clean, the cars that follow wear it into ruts and throw
stones back onto it.</li>
<li><b>Tarmac:</b> the first car is fastest (<span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==tarmac & bin==1" data-x="mean" data-format="2">…</span>%), and the road gets slower through the field
(<span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==tarmac & bin==10" data-x="mean" data-format="2">…</span>% from 51st on), plausibly as cars cutting corners drag gravel and dirt onto the road.</li>
<li><b>Snow:</b> the road improves through the first cars, to its best around 6th–8th
(<span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==snow & bin==5" data-x="mean" data-format="2">…</span>%), then degrades sharply: from 51st on it is <span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==snow & bin==10" data-x="mean" data-format="2">…</span>% from the average
(90% interval <span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==snow & bin==10" data-x="q05" data-format="2">…</span> to <span class="diomedes-stat" data-path="assets/data/wrc/road.csv" data-stat="mean" data-filter="surface==snow & bin==10" data-x="q95" data-format="2">…</span>%). A single slope on the log place, as the
previous model had, averaged the two and found almost no effect on snow.</li>
</ul>
```

## Time losses

The loss part of the model was written for incidents in F1: a small chance of a
large loss. On rally stages it takes up most stage times, with a typical loss
of a few percent. It captures the general right skew of stage
times (small mistakes, a cautious line, a slow section) as well as real
incidents, so it shouldn't be read as an incident rate.
