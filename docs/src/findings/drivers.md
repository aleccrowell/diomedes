# Drivers

Driver abilities from the joint race + lap model (see [Formula 1](@ref "Formula 1") for what
was fitted and how to read the units). Negative is faster.

Results to 2020 come from finishing gaps and from 2021 from laps; see
[Two parts, one fit](@ref). Every driver has one ability across the two parts, and the
drivers who raced before and after 2021 tie them together (see
[Drivers who raced before and after 2021](@ref)). "Races" below counts race
results to 2020 and races driven in the lap part from 2021.

!!! warning "Comparing eras"
    Drivers from different decades are compared through chains of team-mates
    and shared fields, and the pace scale κ removes era-wide changes in how
    spread out results are. These links are real but long. Treat differences
    between eras as less certain than the intervals suggest, because they rest on
    the model's assumptions about how pace and incidents changed over time.
    Drivers who started in 2021 or later are linked to everyone before them
    through one more step: the drivers who raced before and after 2021, and the shared
    age curve and career slopes. They have at most six seasons, measured on
    laps rather than results.

## Fastest drivers

Drivers are ranked on **race pace**: their ability on open track plus the time
their incident proneness adds or saves, both in the same reference race of
average incident rate and loss size (see
[Speed and incident proneness](@ref)). Avoiding time lost to spins, stops
and other incidents is part of being fast in a race. **Open-track pace**, the
ability alone, is one click away.

Posterior means (points) and 90% intervals (lines), coloured by what measured
each driver. Use the sliders to change how many drivers are shown and the
minimum number of races a driver needs.
Drivers with few races get wide intervals and are shrunk towards the average.

```@raw html
<div id="fig-driver-ranking" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-driver-ranking", {
  data: { url: "assets/data/joint/drivers.csv",
          format: { type: "csv", parse: { race_rows: "number", lap_races: "number", rows: "number",
                                          first_season: "number", last_season: "number",
                                          mean: "number", sd: "number", q05: "number", q95: "number",
                                          overall_mean: "number", overall_q05: "number", overall_q95: "number",
                                          incident_part_mean: "number" } } },
  params: [
    { name: "top", value: 30, bind: { input: "range", min: 10, max: 80, step: 5, name: "Drivers shown " } },
    { name: "minrows", value: 20, bind: { input: "range", min: 1, max: 100, step: 1, name: "Minimum races " } },
    { name: "measure", value: "race pace",
      bind: { input: "radio", options: ["race pace", "open-track pace"], name: "Measure " } }
  ],
  transform: [
    { filter: "datum.rows >= minrows" },
    { calculate: "measure == 'race pace' ? datum.overall_mean : datum.mean", as: "m" },
    { calculate: "measure == 'race pace' ? datum.overall_q05 : datum.q05", as: "lo" },
    { calculate: "measure == 'race pace' ? datum.overall_q95 : datum.q95", as: "hi" },
    { window: [{ op: "row_number", as: "rank" }], sort: [{ field: "m", order: "ascending" }] },
    { filter: "datum.rank <= top" },
    { calculate: "datum.name + ' (' + datum.first_season + '–' + datum.last_season + ')'", as: "label" },
    { calculate: "datum.lap_races == 0 ? 'race results (1950–2020)' : datum.race_rows == 0 ? 'laps (2021–2026)' : 'raced before and after 2021'", as: "measured" }
  ],
  height: { step: 16 },
  width: "container",
  encoding: {
    y: { field: "label", type: "nominal", sort: { field: "m", order: "ascending" }, title: null,
         axis: { labelLimit: 260 } },
    color: { field: "measured", type: "nominal", title: "Measured by",
             scale: { domain: ["race results (1950–2020)", "laps (2021–2026)", "raced before and after 2021"],
                      range: ["#4c78a8", "#f58518", "#54a24b"] } },
    tooltip: [
      { field: "name", title: "Driver" },
      { field: "measured", title: "Measured by" },
      { field: "first_season", title: "First season" },
      { field: "last_season", title: "Last season" },
      { field: "race_rows", title: "Race results (to 2020)" },
      { field: "lap_races", title: "Lap-part races (from 2021)" },
      { field: "overall_mean", title: "Race pace (%)", format: ".2f" },
      { field: "overall_q05", title: "Race pace 5%", format: ".2f" }, { field: "overall_q95", title: "Race pace 95%", format: ".2f" },
      { field: "mean", title: "Open-track pace (%)", format: ".2f" },
      { field: "incident_part_mean", title: "Incident part (%)", format: ".2f" }
    ]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative", title: "% of race time, average-season units (negative = faster)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 45 },
      encoding: { x: { field: "m", type: "quantitative" } } }
  ]
});
</script>
```

## How sure is the ranking?

```@raw html
<p>Intervals on effects don't directly answer "who is the fastest?". Ranking the
drivers with at least 20 races in every posterior draw does: the bars show how
often each driver ranks first, in the top 3 and in the top 10, on race pace (or
on open-track pace with the toggle). No driver is a clear leader: on race pace
the most likely fastest driver, Fangio, is first in only
<span class="diomedes-stat" data-path="assets/data/joint/ranks.csv" data-stat="max" data-x="p_top1" data-format="pct">…</span>
of the draws. Hunt and Verstappen
(<span class="diomedes-stat" data-path="assets/data/joint/ranks.csv" data-stat="max" data-x="p_top1" data-filter="id==max_verstappen" data-format="pct">…</span>)
come next, then Stewart and Senna. On open-track pace Verstappen is first in
<span class="diomedes-stat" data-path="assets/data/joint/ranks.csv" data-stat="max" data-x="p_top1_pace" data-filter="id==max_verstappen" data-format="pct">…</span>
of the draws; his incident part is smaller than the others', so on race pace he
leads less often.</p>
```

```@raw html
<div id="fig-driver-ranks" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-driver-ranks", {
  data: { url: "assets/data/joint/ranks.csv",
          format: { type: "csv", parse: { rows: "number", p_top1: "number", p_top3: "number", p_top10: "number",
                                          rank_median: "number", rank_q05: "number", rank_q95: "number",
                                          p_top1_pace: "number", p_top3_pace: "number", p_top10_pace: "number",
                                          rank_median_pace: "number" } } },
  params: [{ name: "measure", value: "race pace",
      bind: { input: "radio", options: ["race pace", "open-track pace"], name: "Measure " } }],
  transform: [
    { calculate: "measure == 'race pace' ? datum.p_top1 : datum.p_top1_pace", as: "t1" },
    { calculate: "measure == 'race pace' ? datum.p_top3 : datum.p_top3_pace", as: "t3" },
    { calculate: "measure == 'race pace' ? datum.p_top10 : datum.p_top10_pace", as: "t10" },
    { calculate: "measure == 'race pace' ? datum.rank_median : datum.rank_median_pace", as: "rmed" },
    { window: [{ op: "row_number", as: "order" }], sort: [{ field: "t10", order: "descending" }, { field: "t1", order: "descending" }] },
    { filter: "datum.order <= 25" },
    { fold: ["t10", "t3", "t1"], as: ["level", "p"] },
    { calculate: "{t1: 'fastest', t3: 'top 3', t10: 'top 10'}[datum.level]", as: "which" }
  ],
  width: "container", height: { step: 16 },
  mark: { type: "bar", height: { band: 0.8 } },
  encoding: {
    y: { field: "name", type: "nominal", sort: { field: "order", op: "min", order: "ascending" }, title: null,
         axis: { labelLimit: 200 } },
    x: { field: "p", type: "quantitative", title: "Posterior probability", axis: { format: ".0%" },
         scale: { domain: [0, 1] }, stack: null },
    color: { field: "which", type: "nominal", title: "Rank",
             scale: { domain: ["top 10", "top 3", "fastest"], range: ["#c6dbef", "#6baed6", "#08519c"] } },
    order: { field: "p", sort: "descending" },
    tooltip: [{ field: "name", title: "Driver" }, { field: "rows", title: "Races" },
              { field: "which", title: "Rank" }, { field: "p", title: "Probability", format: ".1%" },
              { field: "rmed", title: "Median rank" }]
  }
});
</script>
```

```@raw html
<p>The 25 drivers most often in the top 10 are shown. All
<span class="diomedes-stat" data-path="assets/data/joint/ranks.csv" data-stat="count" data-format="int">…</span>
drivers with at least 20 races are in
<a class="diomedes-data" data-path="assets/data/joint/ranks.csv"><code>ranks.csv</code></a>.</p>
```

### If generations differ

The ranking rests on an assumption no data can test. Add the same small amount to every
driver's ability for each year later they raced, take it out of the career slopes, and
every result is predicted exactly as before. The model settles this by assuming that
each generation is equally good on average. The table shows each driver's median rank
on race pace if newer generations were slower or faster instead, by 0.05 or 0.1 % of
race time per decade.

```@raw html
<div id="era-ranks"><p>(Table: loading.)</p></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/era_ranks.csv").then(r => r.text()).then(t => {
  const [head, ...rows] = t.trim().split("\n").map(l => l.split(","));
  const k = Object.fromEntries(head.map((h, i) => [h, i])), n = x => Math.round(+x);
  const cols = ["rank_newer_slower_10", "rank_newer_slower_05", "rank_equal", "rank_newer_faster_05", "rank_newer_faster_10"];
  document.getElementById("era-ranks").innerHTML =
    `<table><thead><tr><th>Driver</th><th>Newer slower by 0.1 %</th><th>by 0.05 %</th><th>Equal (the model)</th>
     <th>Newer faster by 0.05 %</th><th>by 0.1 %</th></tr></thead><tbody>` +
    rows.slice(0, 15).map(r => `<tr><td>${r[k.name]}</td>` + cols.map(c => `<td>${n(r[k[c]])}</td>`).join("") + "</tr>").join("") +
    "</tbody></table>";
}).catch(() => {});
</script>
<p>Verstappen's rank runs from <span class="diomedes-stat" data-path="assets/data/joint/era_ranks.csv" data-stat="max" data-x="rank_newer_faster_10" data-filter="id==max_verstappen" data-format="int">…</span> to
<span class="diomedes-stat" data-path="assets/data/joint/era_ranks.csv" data-stat="max" data-x="rank_newer_slower_10" data-filter="id==max_verstappen" data-format="int">…</span> and Fangio's from
<span class="diomedes-stat" data-path="assets/data/joint/era_ranks.csv" data-stat="max" data-x="rank_newer_slower_10" data-filter="id==fangio" data-format="int">…</span> to
<span class="diomedes-stat" data-path="assets/data/joint/era_ranks.csv" data-stat="max" data-x="rank_newer_faster_10" data-filter="id==fangio" data-format="int">…</span> across the table. All the drivers ranked are in
<a class="diomedes-data" data-path="assets/data/joint/era_ranks.csv"><code>era_ranks.csv</code></a>.</p>
```

## Every driver

```@raw html
<p>All <span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-format="int">…</span>
drivers, by the middle of their career. Point size is the number of races, and
colour shows what measured them: race results to 2020, laps from 2021, or
results and laps for the drivers who raced before and after 2021. The dashed line marks the
switch from results to laps. Drag to pan, scroll to zoom, and type a name to
highlight it.</p>
```

```@raw html
<div id="fig-driver-scatter" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-driver-scatter", {
  data: { url: "assets/data/joint/drivers.csv",
          format: { type: "csv", parse: { race_rows: "number", lap_races: "number", rows: "number",
                                          first_season: "number", last_season: "number",
                                          mean: "number", sd: "number", q05: "number", q95: "number",
                                          overall_mean: "number", incident_part_mean: "number" } } },
  params: [
    { name: "search", value: "", bind: { input: "text", placeholder: "e.g. Prost", name: "Highlight driver " } },
    { name: "measure", value: "race pace",
      bind: { input: "radio", options: ["race pace", "open-track pace"], name: "Measure " } }
  ],
  transform: [
    { calculate: "(datum.first_season + datum.last_season) / 2", as: "mid" },
    { calculate: "measure == 'race pace' ? datum.overall_mean : datum.mean", as: "m" },
    { calculate: "datum.lap_races == 0 ? 'race results (1950–2020)' : datum.race_rows == 0 ? 'laps (2021–2026)' : 'raced before and after 2021'", as: "measured" },
    { calculate: "search != '' && indexof(lower(datum.name), lower(search)) >= 0", as: "match" }
  ],
  width: "container",
  height: 420,
  layer: [
    { mark: { type: "circle" },
      params: [{ name: "zoom", select: "interval", bind: "scales" }],
      encoding: {
        x: { field: "mid", type: "quantitative", title: "Middle of career (season)", scale: { zero: false },
             axis: { format: "d" } },
        y: { field: "m", type: "quantitative", title: "% of race time, average-season units (negative = faster)",
             scale: { reverse: true } },
        size: { field: "rows", type: "quantitative", title: "Races", scale: { range: [10, 300] } },
        color: { condition: { test: "datum.match", value: "#e45756" },
                 field: "measured", type: "nominal", title: "Measured by",
                 scale: { domain: ["race results (1950–2020)", "laps (2021–2026)", "raced before and after 2021"],
                          range: ["#4c78a8", "#f58518", "#54a24b"] } },
        opacity: { condition: { test: "search == '' || datum.match", value: 0.75 }, value: 0.15 },
        tooltip: [
          { field: "name", title: "Driver" },
          { field: "measured", title: "Measured by" },
          { field: "first_season", title: "First season" },
          { field: "last_season", title: "Last season" },
          { field: "race_rows", title: "Race results (to 2020)" },
          { field: "lap_races", title: "Lap-part races (from 2021)" },
          { field: "overall_mean", title: "Race pace (%)", format: ".2f" },
          { field: "mean", title: "Open-track pace (%)", format: ".2f" },
          { field: "incident_part_mean", title: "Incident part (%)", format: ".2f" }
        ] } },
    // the switch from results to laps; one row, from the chart's own data
    { transform: [{ aggregate: [{ op: "count", as: "n" }] }],
      mark: { type: "rule", strokeDash: [4, 4], opacity: 0.6, color: "#888" },
      encoding: { x: { datum: 2020.5 } } },
    { transform: [{ aggregate: [{ op: "count", as: "n" }] }],
      mark: { type: "text", text: "results → laps", align: "left", baseline: "top", dx: 4, dy: 2,
              fontSize: 10, color: "#888" },
      encoding: { x: { datum: 2020.5 }, y: { value: 0 } } }
  ]
});
</script>
```

The vertical axis is reversed, so faster drivers are higher.

## Drivers who raced before and after 2021

```@raw html
<p><span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-filter="race_rows>=1 & lap_races>=1" data-format="int">…</span>
drivers raced both before and after the end of 2020, from Räikkönen and Alonso
to Norris and Russell. For them the shared ability is their effect in the race
part. On laps from 2021 their effect is that ability times the lap part's own pace
scale (a given ability is worth fewer % of a lap today than of an average season's
race), plus a <b>lap deviation</b> δ<sub>l</sub>. The deviations are drawn around
zero (their mean here is
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="mean" data-x="lap_dev_mean" data-filter="race_rows>=1 & lap_races>=1">…</span>%),
so as a group these drivers are as fast on laps as their results to 2020 say,
after the shared age curve and each driver's career slope. That is what puts
the lap part on the historical scale: a driver who raced only from 2021, such
as Piastri, is measured on laps against these drivers and his team-mates, and
through them against everyone before.</p>
```

The deviations, with 90% intervals, for the drivers who raced before and after
2021 only. Positive means slower on laps from 2021 than the ability and career
terms predict, negative faster.

```@raw html
<div id="fig-lap-deviation" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-lap-deviation", {
  data: { url: "assets/data/joint/drivers.csv",
          format: { type: "csv", parse: { race_rows: "number", lap_races: "number", first_season: "number",
                                          last_season: "number", mean: "number", lap_mean: "number",
                                          lap_dev_mean: "number", lap_dev_q05: "number", lap_dev_q95: "number" } } },
  transform: [
    { filter: "datum.race_rows > 0 && datum.lap_races > 0" },
    { calculate: "datum.name + ' (' + datum.first_season + '–' + datum.last_season + ')'", as: "label" }
  ],
  width: "container", height: { step: 18 },
  encoding: {
    y: { field: "label", type: "nominal", sort: { field: "lap_dev_mean", order: "ascending" }, title: null,
         axis: { labelLimit: 260 } },
    tooltip: [{ field: "name", title: "Driver" },
              { field: "race_rows", title: "Race results (to 2020)" }, { field: "lap_races", title: "Lap-part races (from 2021)" },
              { field: "mean", title: "Ability a (%)", format: ".2f" },
              { field: "lap_mean", title: "Lap effect a + δ (%)", format: ".2f" },
              { field: "lap_dev_mean", title: "Deviation δ (%)", format: ".2f" },
              { field: "lap_dev_q05", title: "5%", format: ".2f" }, { field: "lap_dev_q95", title: "95%", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", strokeDash: [4, 4], opacity: 0.4 }, encoding: { x: { datum: 0 } } },
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lap_dev_q05", type: "quantitative",
                       title: "Lap deviation δ, % of race time (negative = faster on laps from 2021)" },
                  x2: { field: "lap_dev_q95" } } },
    { mark: { type: "point", filled: true, size: 45, color: "#54a24b" },
      encoding: { x: { field: "lap_dev_mean", type: "quantitative" } } }
  ]
});
</script>
```

```@raw html
<p>Most deviations are small, and most intervals include zero: for
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-filter="race_rows>=1 & lap_races>=1 & lap_dev_q05<=0 & lap_dev_q95>=0" data-format="int">…</span>
of the drivers, the laps from 2021 agree with their results to 2020. The
exceptions are Bottas
(<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="lap_dev_mean" data-filter="id==bottas">…</span>%)
and Ricciardo
(<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="lap_dev_mean" data-filter="id==ricciardo">…</span>%),
both slower on laps than their earlier results suggest. Norris
(<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="lap_dev_mean" data-filter="id==norris">…</span>%)
is the furthest the other way, with an interval that only just reaches zero.</p>
```

A deviation isn't only a change in the driver. It also takes up whatever the
age curve and career slope miss about their later seasons, and the difference
between what the two parts measure: the race part a race's finishing gap, the
lap part the time of each lap, with its own terms for tyres, starts, pit stops
and track conditions. And the link has limits. The race part ends in
2020 and the lap part covers six seasons, so a driver who started in 2021 or
later is placed on the historical scale only through the drivers who crossed
2020, and if those drivers as a group were faster or slower on laps than their
results imply, the newer drivers would move with them.

## Speed and incident proneness

Drivers differ in how often they lose time to incidents (a spin, a stop, a
problem that costs time but still ends in a classified result), as well as in
pace ([#101](https://github.com/aleccrowell/diomedes/issues/101)). The model gives each driver an offset on the
log-odds of an incident in a race, one offset shared by both parts: the race
part from finishing gaps, the lap part from laps on which a driver lost time.

```@raw html
<p>The spread is large: among drivers with at least 40 races, the offsets run
from <span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="min" data-x="incident_mean" data-filter="rows>=40">…</span>
to <span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="incident_mean" data-filter="rows>=40">…</span>
on the log-odds scale.</p>
```

To compare the two on one scale, each driver gets:

- **pace part:** the ability, as in the rankings above (average-season
  units);
- **incident part:** the time their proneness would add or save in the same
  reference race, one with the average incident rate and loss size of the race
  part, 1950–2020. This is the change in that race's incident probability from
  their offset, times the expected cost of an incident.

Both are % of race time in average-season units, so they add up to an
**overall** figure. Negative is faster. Using one reference race for everyone
keeps the comparison about the drivers. Measured in each driver's own races,
both would mostly reflect their era: 1950s fields were several times more
spread out, and incidents cost more.

```@raw html
<div id="fig-driver-incidents" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-driver-incidents", {
  data: { url: "assets/data/joint/drivers.csv",
          format: { type: "csv", parse: { race_rows: "number", lap_races: "number", rows: "number",
                                          first_season: "number", last_season: "number",
                                          pace_part_mean: "number", incident_part_mean: "number",
                                          incident_part_q05: "number", incident_part_q95: "number",
                                          overall_mean: "number", overall_q05: "number", overall_q95: "number",
                                          incident_mean: "number" } } },
  params: [
    { name: "minrows", value: 40, bind: { input: "range", min: 10, max: 150, step: 10, name: "Minimum races " } },
    { name: "search", value: "", bind: { input: "text", placeholder: "e.g. Prost", name: "Highlight driver " } }
  ],
  transform: [
    { filter: "datum.rows >= minrows" },
    { calculate: "(datum.first_season + datum.last_season) / 2", as: "mid" },
    { calculate: "datum.lap_races == 0 ? 'race results (1950–2020)' : datum.race_rows == 0 ? 'laps (2021–2026)' : 'raced before and after 2021'", as: "measured" },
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
        x: { field: "pace_part_mean", type: "quantitative", title: "Pace part, % of race time (negative = faster)" },
        y: { field: "incident_part_mean", type: "quantitative",
             title: "Incident part, % of race time (negative = fewer incidents)" },
        size: { field: "rows", type: "quantitative", title: "Races", scale: { range: [15, 300] } },
        color: { condition: { test: "datum.match", value: "#e45756" },
                 field: "measured", type: "nominal", title: "Measured by",
                 scale: { domain: ["race results (1950–2020)", "laps (2021–2026)", "raced before and after 2021"],
                          range: ["#4c78a8", "#f58518", "#54a24b"] } },
        opacity: { condition: { test: "search == '' || datum.match", value: 0.8 }, value: 0.15 },
        tooltip: [
          { field: "name", title: "Driver" }, { field: "measured", title: "Measured by" },
          { field: "first_season", title: "First season" }, { field: "last_season", title: "Last season" },
          { field: "race_rows", title: "Race results (to 2020)" },
          { field: "lap_races", title: "Lap-part races (from 2021)" },
          { field: "pace_part_mean", title: "Pace part (%)", format: ".2f" },
          { field: "incident_part_mean", title: "Incident part (%)", format: ".2f" },
          { field: "overall_mean", title: "Overall (%)", format: ".2f" },
          { field: "overall_q05", title: "Overall 5%", format: ".2f" }, { field: "overall_q95", title: "Overall 95%", format: ".2f" },
          { field: "incident_mean", title: "Incident log-odds offset", format: ".2f" }
        ] } }
  ]
});
</script>
```

Colour shows what measured each driver, as in the chart of every driver above.
Drivers in the lower left were fast and rarely lost time; those in the upper
right were slower and lost more. What stands out:

```@raw html
<ul>
<li><b>The two are related, but loosely.</b> Among drivers with at least 40 races,
  the pace and incident parts correlate with
  r = <span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="corr" data-x="pace_part_mean" data-y="incident_part_mean" data-filter="rows>=40">…</span>.</li>
<li><b>Rarely losing time is worth a lot.</b> Fangio,
  Piquet, Frentzen, Bruce McLaren, Lauda, Prost and Stewart gain the most from it, up to
  <span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="min" data-x="incident_part_mean" data-filter="rows>=40">…</span>%.
  Verstappen's pace part
  (<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="pace_part_mean" data-filter="id==max_verstappen">…</span>%)
  is the fastest, but his incident part is smaller
  (<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="incident_part_mean" data-filter="id==max_verstappen">…</span>%).</li>
<li><b>Overall, the top five are close:</b> Fangio
  (<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="overall_mean" data-filter="id==fangio">…</span>%),
  Hunt, Verstappen, Stewart and Senna
  (<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="overall_mean" data-filter="id==senna">…</span>%),
  with heavily overlapping intervals.</li>
<li><b>The most incident-prone,</b> among drivers with at least 40 races, are
  Karthikeyan, Glock, Sato, Katayama and Alliot: their proneness costs up to
  <span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="incident_part_mean" data-filter="rows>=40">…</span>%.</li>
</ul>
```

The overall figure is the race time a driver would take relative to an
average driver in the same reference race, pace and incidents together. Only
time lost and still finishing counts (classified results, retirements from
1996 as partial gaps, and laps from 2021), so this is proneness to losing time,
not to retiring.

```@raw html
<div id="fig-driver-overall" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-driver-overall", {
  data: { url: "assets/data/joint/drivers.csv",
          format: { type: "csv", parse: { rows: "number", pace_part_mean: "number", incident_part_mean: "number",
                                          overall_mean: "number", overall_q05: "number", overall_q95: "number" } } },
  params: [{ name: "minrows", value: 40, bind: { input: "range", min: 10, max: 150, step: 10, name: "Minimum races " } }],
  transform: [
    { filter: "datum.rows >= minrows" },
    { window: [{ op: "row_number", as: "rank" }], sort: [{ field: "overall_mean", order: "ascending" }] },
    { filter: "datum.rank <= 25" },
    { fold: ["pace_part_mean", "incident_part_mean"], as: ["component", "value"] },
    { calculate: "datum.component == 'pace_part_mean' ? 'pace' : 'incidents'", as: "component" }
  ],
  width: "container",
  height: { step: 16 },
  mark: { type: "bar" },
  encoding: {
    y: { field: "name", type: "nominal", title: null, sort: { field: "overall_mean", order: "ascending" } },
    x: { field: "value", type: "quantitative", stack: "zero", title: "% of race time (negative = faster)" },
    // not the part colours: these are the two components of race pace, not the parts of the fit
    color: { field: "component", type: "nominal", title: "Component", scale: { domain: ["pace", "incidents"], range: ["#72b7b2", "#e45756"] } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "component", title: "Component" },
              { field: "value", title: "% of race time", format: ".2f" },
              { field: "overall_mean", title: "Overall (%)", format: ".2f" },
              { field: "overall_q05", title: "Overall 5%", format: ".2f" }, { field: "overall_q95", title: "Overall 95%", format: ".2f" }]
  }
});
</script>
```

The 25 fastest overall, each bar split into its pace and incident parts.

## Download the data

```@raw html
<p>The tables behind these charts are
<a class="diomedes-data" data-path="assets/data/joint/drivers.csv"><code>drivers.csv</code></a> and
<a class="diomedes-data" data-path="assets/data/joint/ranks.csv"><code>ranks.csv</code></a>
(columns described on the <a href="../data/">data page</a>).</p>
```

`drivers.csv` has one row per driver with the posterior mean, sd and 90%
interval of the shared ability, the race results (to 2020) and lap-part races
(from 2021), the first and last season, the career slope (% per decade of age,
relative to the average driver's trajectory), the incident log-odds offset, the
pace, incident and overall parts above, and for drivers with laps the lap
deviation and lap effect.
