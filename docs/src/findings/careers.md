# Careers

Results to 2020 come from finishing gaps and from 2021 from laps; see
[Two parts, one fit](@ref). The age curve and the career slopes on this page
are shared by the two parts.

## The shape of a career

The population age curve: how pace changes with age for the average driver, in
% of race time (negative = faster), with a 90% band. One curve is shared by both
parts of the fit, so it is learned from race results to 2020 and laps from 2021
together. Only its **shape** is identified, not its overall tilt or the age of
its minimum (see [The question and what is identifiable](@ref)). Read the
bends, not the slope.

```@raw html
<div id="fig-age-curve" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-age-curve", {
  data: { url: "assets/data/joint/age_curve.csv",
          format: { type: "csv", parse: { age: "number", race_rows: "number", lap_races: "number",
                                          mean: "number", q05: "number", q95: "number" } } },
  width: "container", height: 300,
  encoding: { x: { field: "age", type: "quantitative", title: "Age", scale: { zero: false } } },
  layer: [
    { mark: { type: "area", opacity: 0.25 },
      encoding: { y: { field: "q05", type: "quantitative", title: "Pace relative to the curve's average (%)", scale: { reverse: true } },
                  y2: { field: "q95" } } },
    { mark: { type: "line", point: true },
      encoding: { y: { field: "mean", type: "quantitative" },
                  tooltip: [{ field: "age", title: "Age" },
                            { field: "race_rows", title: "Race results at this age (to 2020)" },
                            { field: "lap_races", title: "Lap-part races at this age (from 2021)" },
                            { field: "mean", title: "Curve (%)", format: ".2f" },
                            { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" }] } }
  ]
});
</script>
```

```@raw html
<p>The curve is shared by both parts of the fit: the count at each age (in the
tooltip) adds race results to 2020 and races driven in the lap part from 2021.
The vertical axis is reversed, so faster is higher. Most of the curve rests on
the race part:
<span class="diomedes-stat" data-path="assets/data/joint/age_curve.csv" data-stat="count" data-filter="lap_races>=1" data-format="int">…</span>
of its
<span class="diomedes-stat" data-path="assets/data/joint/age_curve.csv" data-stat="count" data-format="int">…</span>
ages have races in the lap part, all between
<span class="diomedes-stat" data-path="assets/data/joint/age_curve.csv" data-stat="min" data-x="age" data-filter="lap_races>=1" data-format="int">…</span>
and
<span class="diomedes-stat" data-path="assets/data/joint/age_curve.csv" data-stat="max" data-x="age" data-filter="lap_races>=1" data-format="int">…</span>.
Ages above about 42 have few results, which is why the band widens there.</p>
```

## Individual trajectories

On top of the shared curve, each driver has a linear career slope, also shared
by both parts: how much faster or slower they got per decade of age **relative
to the average driver's trajectory**. Negative means they improved more than
the average driver did. The 15 largest in each direction, among drivers with at
least 40 races:

```@raw html
<div id="fig-career-slopes" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-career-slopes", {
  data: { url: "assets/data/joint/drivers.csv",
          format: { type: "csv", parse: { race_rows: "number", lap_races: "number", rows: "number",
                                          first_season: "number", last_season: "number",
                                          slope_mean: "number", slope_sd: "number" } } },
  params: [{ name: "minseasons", value: 1,
             bind: { input: "range", min: 1, max: 10, step: 1, name: "Minimum career span (seasons) " } }],
  transform: [
    { filter: "datum.rows >= 40" },
    { filter: "datum.last_season - datum.first_season + 1 >= minseasons" },
    { calculate: "datum.name + ' (' + datum.first_season + '–' + datum.last_season + ')'", as: "label" },
    { calculate: "datum.slope_mean - 1.645 * datum.slope_sd", as: "lo" },
    { calculate: "datum.slope_mean + 1.645 * datum.slope_sd", as: "hi" },
    { window: [{ op: "row_number", as: "up" }], sort: [{ field: "slope_mean", order: "ascending" }] },
    { window: [{ op: "row_number", as: "down" }], sort: [{ field: "slope_mean", order: "descending" }] },
    { filter: "datum.up <= 15 || datum.down <= 15" },
    { calculate: "datum.slope_mean < 0 ? 'improved' : 'declined'", as: "direction" },
    { calculate: "datum.lap_races == 0 ? 'race results (1950–2020)' : datum.race_rows == 0 ? 'laps (2021–2026)' : 'raced before and after 2021'", as: "measured" }
  ],
  width: "container", height: { step: 15 },
  encoding: {
    y: { field: "label", type: "nominal", sort: { field: "slope_mean", order: "ascending" }, title: null,
         axis: { labelLimit: 260 } },
    color: { field: "measured", type: "nominal", title: "Measured by",
             scale: { domain: ["race results (1950–2020)", "laps (2021–2026)", "raced before and after 2021"],
                      range: ["#4c78a8", "#f58518", "#54a24b"] } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "measured", title: "Measured by" },
              { field: "direction", title: "Relative to the average driver" },
              { field: "race_rows", title: "Race results (to 2020)" }, { field: "lap_races", title: "Lap-part races (from 2021)" },
              { field: "slope_mean", title: "Slope (% per decade)", format: ".2f" },
              { field: "slope_sd", title: "sd", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", strokeDash: [4, 4], opacity: 0.4 }, encoding: { x: { datum: 0 }, color: { value: "#888" } } },
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative", title: "Career slope relative to the average driver, % per decade" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 45 }, encoding: { x: { field: "slope_mean", type: "quantitative" } } }
  ]
});
</script>
```

Colour shows what measured each driver; left of the dashed line at zero they
improved more than the average driver, right of it less. Intervals are ±1.645
sd (about 90%). A slope is a trend over the seasons a
driver raced, put in units of a decade. Several of the largest belong to
drivers who started in 2021 or later, such as Antonelli and Colapinto: over
two or three seasons the slope is how they changed in that time, not the shape
of a career. Raise the minimum career span to leave them out.

## Download the data

```@raw html
<p><a class="diomedes-data" data-path="assets/data/joint/age_curve.csv"><code>age_curve.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/drivers.csv"><code>drivers.csv (career slopes)</code></a>. Columns are described in <a href="../data/">Data downloads</a>.</p>
```
