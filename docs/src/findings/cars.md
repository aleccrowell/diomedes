# Cars

Car-season effects from the joint race + lap model. Each is relative to the
other cars **in the same season**: the model can't compare cars across seasons
(see [The question and what is identifiable](@ref)). Negative is faster.

Results to 2020 come from finishing gaps and from 2021 from laps; see
[Two parts, one fit](@ref). For the cars that means:

- **1950–2020, the race part:** finishing gaps, in % of race time. Each
  car-season is split into chassis, engine, works-team and residual parts (see
  [Chassis and engines](#Chassis-and-engines)), with an in-season trend and
  circuit slopes.
- **2021–2026, the lap part:** every lap, in % of lap time. Each car follows a
  slow drift from race to race, and its season effect is that drift's mean over the
  car's laps, centred within the season. What a car gained or lost on one race day
  only is a separate term, and isn't in the season effect. There's no chassis/engine split, no
  works-team term and no in-season trend in the same form.

Both are a share of the time the cars took, so their scales roughly match, but
they come from different data and different models. A jump between 2020 and 2021
can be the change of method as much as the change of cars (2021 also had new
floor rules, and 2022 new cars). The charts colour each car-season by what
measured it, race results (1950–2020) or laps (2021–2026), and mark the switch
with a dashed line labelled "results → laps".

A car effect is what's left of a team's pace once its drivers' abilities are
taken out, so a team with a very strong driver gets less of the credit. The
clearest case is Red Bull with Max Verstappen. The model rates Verstappen the
fastest driver since 2021, and in 2023, the season Red Bull won all but one
race, it puts the Red Bull car level with the Mercedes:

```@raw html
<p>Mercedes 2023 <span class="diomedes-stat" data-path="assets/data/joint/cars.csv" data-stat="max" data-x="mean" data-filter="id==mercedes_2023">…</span>%,
Red Bull 2023 <span class="diomedes-stat" data-path="assets/data/joint/cars.csv" data-stat="max" data-x="mean" data-filter="id==red_bull_2023">…</span>%
(negative is faster), with Verstappen's lap effect at
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="lap_mean" data-filter="id==max_verstappen">…</span>%
against his team-mate Sergio Pérez's
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="lap_mean" data-filter="id==perez">…</span>%.</p>
```

The split between a dominant driver and his car rests on how the car does with
his team-mates, and over a few seasons that is weakly measured. Read the car
effects of a team with one standout driver with that in mind.

## One season's field

Choose a season to see its cars with 90% intervals. For seasons to 2020 the
tooltip splits each effect into its chassis, engine, works-team and residual
parts; from 2021 those fields are empty.

```@raw html
<p>2026 has the
<span class="diomedes-stat" data-path="assets/data/joint/cars.csv" data-stat="max" data-x="rows" data-filter="season==2026 & part==lap" data-format="int">…</span>
races, the whole season.</p>
<div id="fig-car-season" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-car-season", {
  data: { url: "assets/data/joint/cars.csv",
          format: { type: "csv", parse: { season: "number", rows: "number", mean: "number", sd: "number",
                                          q05: "number", q95: "number", dev_mean: "number", dev_sd: "number",
                                          speed_mean: "number", rough_mean: "number", temp_mean: "number",
                                          chassis_mean: "number", engine_mean: "number", residual_mean: "number",
                                          works_mean: "number" } } },
  params: [{ name: "chosen", value: 1988,
             bind: { input: "range", min: 1950, max: 2026, step: 1, name: "Season " } }],
  // "constructor" can't be a sort field (it collides with Object.prototype.constructor
  // in Vega's parser), so the chart uses a copy named "team"
  transform: [{ filter: "datum.season == chosen" }, { calculate: "datum.constructor", as: "team" },
              { calculate: "datum.part == 'race' ? 'race results (1950–2020)' : 'laps (2021–2026)'", as: "source" },
              { calculate: "datum.part == 'race' ? datum.rows + ' results' : datum.rows + ' races'", as: "basis" }],
  width: "container",
  height: { step: 18 },
  encoding: {
    y: { field: "team", type: "nominal", sort: { field: "mean", order: "ascending" }, title: null },
    color: { field: "source", type: "nominal", title: "Measured by",
             scale: { domain: ["race results (1950–2020)", "laps (2021–2026)"], range: ["#4c78a8", "#f58518"] } },
    tooltip: [
      { field: "team", title: "Constructor" }, { field: "season", title: "Season" },
      { field: "source", title: "Measured by" }, { field: "basis", title: "Data" },
      { field: "mean", title: "Effect (%)", format: ".2f" },
      { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" },
      { field: "chassis_mean", title: "Chassis part (%)", format: ".2f" },
      { field: "engine_mean", title: "Engine part (%)", format: ".2f" },
      { field: "works_mean", title: "Works-team part (%)", format: ".2f" },
      { field: "residual_mean", title: "Residual (%)", format: ".2f" },
      { field: "dev_mean", title: "Development trend (% per season)", format: ".2f" },
      { field: "speed_mean", title: "Speed slope (% per sd)", format: ".2f" },
      { field: "rough_mean", title: "Roughness slope (% per sd)", format: ".2f" },
      { field: "temp_mean", title: "Temperature slope (% per sd)", format: ".2f" }
    ]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "q05", type: "quantitative", title: "Car effect within season, % of time (negative = faster)" },
                  x2: { field: "q95" } } },
    { mark: { type: "point", filled: true, size: 50 },
      encoding: { x: { field: "mean", type: "quantitative" } } }
  ]
});
</script>
```

## One constructor across the seasons

Choose a constructor to see its car-season effects from its first season to its
last, with 90% intervals. Each point is relative to that season's field, so the
line shows where the car stood among its rivals, not how fast it was in
absolute terms. The dashed line marks the switch from results to laps.

```@raw html
<div id="fig-car-team" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-car-team", {
  data: { url: "assets/data/joint/cars.csv",
          format: { type: "csv", parse: { season: "number", rows: "number", mean: "number", q05: "number", q95: "number" } } },
  params: [{ name: "team", value: "mclaren",
             bind: { input: "select",
                     options: ["ferrari", "mclaren", "williams", "brackley", "milton-keynes", "enstone", "silverstone", "hinwil", "faenza", "haas"],
                     labels: ["Ferrari", "McLaren", "Williams", "Brackley (BAR, Honda, Brawn, Mercedes)",
                              "Milton Keynes (Stewart, Jaguar, Red Bull)", "Enstone (Toleman, Benetton, Renault, Lotus, Alpine)",
                              "Silverstone (Jordan, Force India, Racing Point, Aston Martin)", "Hinwil (Sauber, BMW Sauber, Alfa Romeo, Audi)",
                              "Faenza (Minardi, Toro Rosso, AlphaTauri, RB)", "Haas"],
                     name: "Team " } }],
  transform: [{ filter: "datum.works == team" },
              { calculate: "datum.part == 'race' ? 'race results (1950–2020)' : 'laps (2021–2026)'", as: "source" }],
  width: "container", height: 280,
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "season", type: "quantitative", title: "Season", axis: { format: "d" }, scale: { zero: false } },
                  y: { field: "q05", type: "quantitative", title: "Car effect within season, % of time (negative = faster)" },
                  y2: { field: "q95" },
                  color: { field: "source", type: "nominal", title: "Measured by",
                           scale: { domain: ["race results (1950–2020)", "laps (2021–2026)"], range: ["#4c78a8", "#f58518"] } } } },
    { mark: { type: "point", filled: true, size: 40 },
      encoding: { x: { field: "season", type: "quantitative" }, y: { field: "mean", type: "quantitative" },
                  color: { field: "source", type: "nominal" },
                  tooltip: [{ field: "id", title: "Car" }, { field: "source", title: "Measured by" },
                            { field: "mean", title: "Effect (%)", format: ".2f" },
                            { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" }] } },
    { mark: { type: "rule", opacity: 0.3 }, encoding: { y: { datum: 0 } } },
    // the switch from results to laps; one row, from the chart's own data (no separate data in a chart with params)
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

Each team is followed by its works, the base that built the cars, so it stays one
line through renames: Brackley runs from BAR through Honda and Brawn to Mercedes,
and Milton Keynes from Stewart through Jaguar to Red Bull. The lap part uses the
same works, so the line carries on across the switch in 2021.

## Dominance: the fastest car's margin

For each season, the gap between the fastest and second-fastest car (posterior
means). A large margin is a dominant car. The race part's margins are in each
season's own units of race time, and the lap part's in lap time, so compare
their shape more than their exact size across eras, and especially across the
switch.

```@raw html
<div id="fig-car-margin" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-car-margin", {
  data: { url: "assets/data/joint/cars.csv",
          format: { type: "csv", parse: { season: "number", rows: "number", mean: "number" } } },
  transform: [
    { filter: "datum.rows >= 10" },
    { window: [{ op: "row_number", as: "rank" }], groupby: ["season"], sort: [{ field: "mean", order: "ascending" }] },
    { filter: "datum.rank <= 2" },
    { pivot: "rank", value: "mean", groupby: ["season", "part"] },
    { calculate: "datum['2'] - datum['1']", as: "margin" },
    { calculate: "datum.part == 'race' ? 'race results (1950–2020)' : 'laps (2021–2026)'", as: "source" },
    { calculate: "datum.season - 0.4", as: "x1" },
    { calculate: "datum.season + 0.4", as: "x2" }
  ],
  width: "container", height: 260,
  layer: [
    { mark: { type: "rect", opacity: 0.85 },
      encoding: { x: { field: "x1", type: "quantitative", title: "Season", axis: { format: "d" }, scale: { zero: false } },
                  x2: { field: "x2" },
                  y: { field: "margin", type: "quantitative", title: "Fastest car's margin over the next (%)" },
                  y2: { datum: 0 },
                  color: { field: "source", type: "nominal", title: "Measured by",
                           scale: { domain: ["race results (1950–2020)", "laps (2021–2026)"], range: ["#4c78a8", "#f58518"] } },
                  tooltip: [{ field: "season", title: "Season" }, { field: "source", title: "Measured by" },
                            { field: "margin", title: "Margin (%)", format: ".2f" }] } },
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

Race-part cars with fewer than 10 results in a season are left out of this
chart; every lap-part car ran at least 10 races.

## In-season development

How each car's form changed **during** its season, relative to the field: the
change in its effect from the first round to the last. Negative means it got
faster than the field did. This trend is a term of the race part, so the chart
covers 1950–2020. (The lap part follows each car race by race with its chassis
walk, but has no single trend per season.) The 20 largest trends in each
direction (cars with at least 20 results):

```@raw html
<div id="fig-car-dev" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-car-dev", {
  data: { url: "assets/data/joint/cars.csv",
          format: { type: "csv", parse: { season: "number", rows: "number", dev_mean: "number", dev_sd: "number" } } },
  transform: [
    { filter: "datum.part == 'race' && datum.rows >= 20" },
    { calculate: "datum.constructor + ' ' + datum.season", as: "car" },
    { calculate: "datum.dev_mean - 1.645 * datum.dev_sd", as: "lo" },
    { calculate: "datum.dev_mean + 1.645 * datum.dev_sd", as: "hi" },
    { window: [{ op: "row_number", as: "up" }], sort: [{ field: "dev_mean", order: "ascending" }] },
    { window: [{ op: "row_number", as: "down" }], sort: [{ field: "dev_mean", order: "descending" }] },
    { filter: "datum.up <= 20 || datum.down <= 20" },
    { calculate: "datum.dev_mean < 0 ? 'improved' : 'faded'", as: "direction" }
  ],
  width: "container", height: { step: 14 },
  encoding: {
    y: { field: "car", type: "nominal", sort: { field: "dev_mean", order: "ascending" }, title: null },
    color: { field: "direction", type: "nominal", title: null,
             scale: { domain: ["improved", "faded"], range: ["#4c78a8", "#e45756"] } },
    tooltip: [{ field: "car", title: "Car" }, { field: "rows", title: "Results" },
              { field: "dev_mean", title: "Trend (% per season)", format: ".2f" },
              { field: "dev_sd", title: "sd", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative", title: "Development trend, % per season (negative = improved)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 45 }, encoding: { x: { field: "dev_mean", type: "quantitative" } } }
  ]
});
</script>
```

Race part, 1950–2020. Intervals are ±1.645 sd (about 90%). The trend term is described in
[#27](https://github.com/aleccrowell/diomedes/issues/27). Several
of the largest match known histories, such as Force India's 2015 B-spec car and
Renault's strong start and fade in 2011.

## Circuit slopes

Which conditions suited a car, relative to its field: each car-season in the
race part (1950–2020) has a slope on three properties of the races it ran
([#81](https://github.com/aleccrowell/diomedes/issues/81)):

- **average speed** (layout length × laps ÷ the winner's time, averaged over the
  circuit's dry races; one sd is 27 km/h);
- **roughness**, the road-surface score from the
  [circuit tables](https://github.com/aleccrowell/diomedes/tree/master/reference/circuits)
  (0 a racing surface, 2 public-road bumps, crowns and drains; one sd is 0.77);
- **air temperature** at race time (one sd is 5 °C).

A slope is the change in the car's effect, in % of race time, at a race one
standard deviation above the average. Positive means relatively **slower** there.
Slopes measure only how a car's form changed between circuits, not its overall
level: they average to zero over each car's own races, and over each season's
cars. The 15 steepest in each direction, per dimension (cars with at least 20
results):

```@raw html
<div id="fig-car-circuits" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-car-circuits", {
  data: { url: "assets/data/joint/cars.csv",
          format: { type: "csv", parse: { season: "number", rows: "number", speed_mean: "number", speed_sd: "number",
                                          rough_mean: "number", rough_sd: "number", temp_mean: "number", temp_sd: "number" } } },
  params: [{ name: "dim", value: "temp",
             bind: { input: "select", options: ["speed", "rough", "temp"],
                     labels: ["Speed", "Roughness", "Temperature"], name: "Dimension " } }],
  transform: [
    { filter: "datum.part == 'race' && datum.rows >= 20" },
    { calculate: "datum.constructor + ' ' + datum.season", as: "car" },
    { calculate: "datum[dim + '_mean']", as: "slope" },
    { calculate: "datum[dim + '_sd']", as: "slope_sd" },
    { calculate: "datum.slope - 1.645 * datum.slope_sd", as: "lo" },
    { calculate: "datum.slope + 1.645 * datum.slope_sd", as: "hi" },
    { window: [{ op: "row_number", as: "up" }], sort: [{ field: "slope", order: "ascending" }] },
    { window: [{ op: "row_number", as: "down" }], sort: [{ field: "slope", order: "descending" }] },
    { filter: "datum.up <= 15 || datum.down <= 15" },
    { calculate: "datum.slope < 0 ? 'relatively faster' : 'relatively slower'", as: "direction" }
  ],
  width: "container", height: { step: 14 },
  encoding: {
    y: { field: "car", type: "nominal", sort: { field: "slope", order: "ascending" }, title: null },
    color: { field: "direction", type: "nominal", title: "As the dimension rises",
             scale: { domain: ["relatively faster", "relatively slower"], range: ["#4c78a8", "#e45756"] } },
    tooltip: [{ field: "car", title: "Car" }, { field: "rows", title: "Results" },
              { field: "slope", title: "Slope (% per sd)", format: ".2f" }, { field: "slope_sd", title: "sd", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative", title: "Slope, % of race time per sd (negative = relatively faster as it rises)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 45 }, encoding: { x: { field: "slope", type: "quantitative" } } }
  ]
});
</script>
```

Race part, 1950–2020. Intervals are ±1.645 sd (about 90%). Most slopes are small next to their
uncertainty. The clearest are from 1996 on, when cars ran more races per
season; earlier slopes shrink towards zero. The lap part has its own car slopes
from 2021, on speed, street circuits and temperature, with tyre and start terms
(`lap_cars.csv` below).

## Chassis and engines

In the race part (1950–2020) each car-season's effect combines four parts
([#95](https://github.com/aleccrowell/diomedes/issues/95), [#100](https://github.com/aleccrowell/diomedes/issues/100)):

- **chassis:** the works that built the car, followed across its seasons as a
  random walk. A rename keeps the works: Toleman → Benetton → Renault → Lotus →
  Alpine is one walk (Enstone), as is Jordan → … → Racing Point (Silverstone).
- **engine:** the works that built the engine, also a random walk. Rebadged
  engines go to their builder: TAG Heuer is Renault, Petronas is Ferrari.
- **works team:** a shift for cars whose engine builder also owns the chassis
  works (Ferrari, Mercedes from 2010, Renault's own team, and so on), against
  customers of the same engine.
- **residual:** what's left for that car-season.

A walk moves a little each season, and may take a larger step after a change of
ownership or a major rule change. The walks carry most of the variation between
cars. The lap part, from 2021, has a chassis walk per works that drifts race by
race, with a scatter for each race day, and nothing else: no engine walk, works-team term or residual. Beside a
chassis walk that already takes each season's change, only the customer engines
could tell an engine walk apart, and in trials its scale went to zero
([#108](https://github.com/aleccrowell/diomedes/issues/108)). So from 2021 a
car's effect is its chassis walk, and isn't split.

Choose a walk to see its path to 2020, relative to each season's field
(negative = faster), with 90% intervals:

```@raw html
<div id="fig-car-walks" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-car-walks", {
  data: { url: "assets/data/joint/walks.csv",
          format: { type: "csv", parse: { season: "number", mean: "number", q05: "number", q95: "number" } } },
  params: [{ name: "pick", value: "chassis: brackley",
             bind: { input: "select", options: ["chassis: brackley", "chassis: milton-keynes", "chassis: enstone", "chassis: silverstone", "chassis: hinwil", "chassis: faenza", "chassis: ferrari", "chassis: mclaren", "chassis: williams", "chassis: lotus", "chassis: brabham", "chassis: tyrrell", "chassis: ligier", "chassis: arrows", "chassis: march", "chassis: cooper", "chassis: brm", "chassis: maserati", "chassis: lola", "chassis: ensign", "chassis: osella", "chassis: haas", "engine: ferrari", "engine: mercedes", "engine: renault", "engine: honda", "engine: cosworth", "engine: bmw", "engine: porsche", "engine: climax", "engine: brm", "engine: maserati", "engine: alfa-romeo", "engine: hart"], name: "Walk " } }],
  transform: [{ calculate: "datum.family + ': ' + datum.walk", as: "key" }, { filter: "datum.key == pick" },
              { calculate: "datum.own_change == 'true' ? 'change of ownership' : datum.reg_change == 'true' ? 'rule change' : 'none'", as: "change" }],
  width: "container", height: 280,
  encoding: { x: { field: "season", type: "quantitative", title: "Season", axis: { format: "d" } } },
  layer: [
    { mark: { type: "area", opacity: 0.25 },
      encoding: { y: { field: "q05", type: "quantitative", title: "Walk state, % of race time (negative = faster)" }, y2: { field: "q95" } } },
    { mark: { type: "line", point: true },
      encoding: { y: { field: "mean", type: "quantitative" },
                  tooltip: [{ field: "walk", title: "Walk" }, { field: "season", title: "Season" },
                            { field: "mean", title: "State (%)", format: ".2f" },
                            { field: "q05", title: "5%", format: ".2f" }, { field: "q95", title: "95%", format: ".2f" },
                            { field: "change", title: "Larger step into this season" }] } },
    { mark: { type: "point", shape: "diamond", size: 90, filled: true, color: "#e45756" },
      transform: [{ filter: "datum.change != 'none'" }],
      encoding: { y: { field: "mean", type: "quantitative" } } }
  ]
});
</script>
```

Race part, 1950–2020. Red diamonds mark seasons entered across a change of ownership or a major rule
change, where the walk may take a larger step. Gaps in a line are seasons the
works or builder didn't race. Engine levels partly reflect their customers:
Ferrari's engine sits slightly slow throughout, likely because its customers were
slower teams. Read engine levels as the engine and its customers together.

## Download the data

```@raw html
<p><a class="diomedes-data" data-path="assets/data/joint/cars.csv"><code>cars.csv</code></a> (every car-season, with <code>part</code> race or lap),
<a class="diomedes-data" data-path="assets/data/joint/walks.csv"><code>walks.csv</code></a> (race part, to 2020),
<a class="diomedes-data" data-path="assets/data/joint/lap_cars.csv"><code>lap_cars.csv</code></a> (lap part, from 2021, with tyre, start and circuit slopes).
Columns are described in <a href="../data/">Data downloads</a>.</p>
```
