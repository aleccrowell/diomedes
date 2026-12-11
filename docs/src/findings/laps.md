# Lap times

Results of the lap part of the joint race + lap model (see the
[Joint race + lap model](../models/joint.md) and [The lap-time model](@ref)).
Results to 2020 come from finishing gaps and from 2021 from laps; see
[Two parts, one fit](@ref). This page is the lap part: every lap of 2021 to the
2026 races run when it was fitted (Jolpica lap times, pit stops checked against
the timing data). Every figure on it is from the lap part, 2021–2026.

The two parts share:
- **each driver's ability** a. A driver who raced before and after 2021 gets a **lap deviation** δ<sub>l</sub>
  on top of it, so their lap effect is a + δ<sub>l</sub>; a driver with laps only has
  lap effect a ([below](#Lap-deviations));
- the **age curve** and each driver's **career slope**;
- each driver's **incident offset**, through the race model's incident process: at most
  one incident per driver per race, on any of its laps, with its probability shifted by
  the driver's offset.

The lap part keeps its own terms:
- each team's form as a walk from race to race (the chassis walk), in place of a fixed
  car-season effect;
- each driver's **peak pace** and how often and how far their laps fall short of
  it ([#113](https://github.com/aleccrowell/diomedes/issues/113), [below](#Peak-pace-and-consistency));
- traffic around each lap (dirty air, blue flags, lapped cars, a car close
  behind or a big lead), and the field's pace on each lap of a race, with a
  slope per car-season ([#113](https://github.com/aleccrowell/diomedes/issues/113));
- a stint-age curve, with driver and car-season deviations from it (tyre management);
- lap 1 as its own term, with the grid slot and car-season start effects
  ([#66](https://github.com/aleccrowell/diomedes/issues/66));
- car-season slopes on three circuit dimensions: average lap speed, street score
  and race-time air temperature ([#14](https://github.com/aleccrowell/diomedes/issues/14));
- the track conditions on each lap ([#116](https://github.com/aleccrowell/diomedes/issues/116),
  [#124](https://github.com/aleccrowell/diomedes/issues/124), [below](#Track-conditions)):
  the tyre compound, each race's own rate of tyre wear, each stint's true tyre age,
  track temperature, rain, and wet-weather skill of drivers, cars and races;
- the laps the clean-lap terms leave out: pit-stop in- and out-laps, safety-car and
  other neutralised laps, and restart laps, each with a shift for its group. The driver
  and car effects apply to these laps too, as the race model's apply to the whole race
  time. Laps that hold a red-flag suspension are left out
  ([#170](https://github.com/aleccrowell/diomedes/issues/170)).

```@raw html
<div id="manifest-laps"></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/manifest.json").then(r => r.json()).then(m => {
  const dr = m.drivers;
  document.getElementById("manifest-laps").innerHTML =
    `<p><small>Fit <code>${m.fit}</code>: ${m.chains} chains × ${m.draws_per_chain} draws. Race part: ${m.race_data}.
     Lap part: ${m.lap_data}. Drivers: ${dr.total} in all, ${dr.lap} with laps, ${dr.both} of them raced before and after 2021.
     Convergence: max R-hat ${m.convergence.max_rhat}, min bulk ESS ${m.convergence.min_ess},
     ${m.convergence.divergences} divergence(s). Exported ${m.date}.</small></p>`;
});
</script>
```

!!! note "What these numbers measure"
    A driver's lap effect is their pace over the laps of 2021–2026, in % of the race's
    median clean lap, against the average driver. It is on the same scale as the shared
    ability a, which is centred over every driver since 1950, so the average of today's
    drivers needn't be zero. Traffic, the tyre compound and its age, and the weather are
    terms of their own, and pit-stop and safety-car laps have their own group shifts.
    The tyre, fuel and engine management drivers do when they don't need to push stays
    in, apart from what the lead and big-lead terms take. So the lap effects still
    **underrate drivers who win comfortably** (they manage their pace).

## Drivers on laps

```@raw html
<p>Each driver's lap effect, a + δ<sub>l</sub> for the drivers who raced before and
after 2021 and a for the others. Over the
<span class="diomedes-stat" data-path="assets/data/joint/lap_drivers.csv" data-stat="count" data-filter="laps>=500" data-format="int">…</span>
drivers with at least 500 clean laps, they run from
<span class="diomedes-stat" data-path="assets/data/joint/lap_drivers.csv" data-stat="min" data-x="mean" data-filter="laps>=500">…</span> %
(Max Verstappen) to
<span class="diomedes-stat" data-path="assets/data/joint/lap_drivers.csv" data-stat="max" data-x="mean" data-filter="laps>=500">…</span> %
(Nikita Mazepin).</p>
```

```@raw html
<div id="fig-laps-drivers" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-drivers", {
  data: { url: "assets/data/joint/lap_drivers.csv",
          format: { type: "csv", parse: { laps: "number", races: "number", mean: "number", sd: "number" } } },
  transform: [{ filter: "datum.laps >= 500" },
              { calculate: "datum.mean - 1.645 * datum.sd", as: "lo" },
              { calculate: "datum.mean + 1.645 * datum.sd", as: "hi" },
              { calculate: "datum.in_race == 'true' ? 'raced before and after 2021' : 'laps (2021–2026)'", as: "measured" }],
  width: "container", height: { step: 16 },
  encoding: {
    y: { field: "name", type: "nominal", title: null, sort: { field: "mean", order: "ascending" } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "laps", title: "Clean laps" }, { field: "races", title: "Races" },
              { field: "mean", title: "Lap effect (%)", format: ".2f" }, { field: "sd", title: "sd", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative", title: "Lap effect, % of lap time (negative = faster)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 50 },
      encoding: { x: { field: "mean", type: "quantitative" },
                  color: { field: "measured", type: "nominal", title: "Measured by",
                           scale: { domain: ["laps (2021–2026)", "raced before and after 2021"], range: ["#f58518", "#54a24b"] } } } }
  ]
});
</script>
```

Lap part, 2021–2026. Drivers with at least 500 clean laps: posterior mean and ±1.645 sd (about
a 90 % interval).

## Lap deviations

```@raw html
<p>For the
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-filter="race_rows>=1 & lap_races>=1" data-format="int">…</span>
drivers with race results before 2021 and laps from 2021, the lap deviation δ<sub>l</sub>
is how far their lap effect departs from the shared ability a. The ability is anchored to
the race part, so for these drivers it comes mostly from their results up to 2020, and
δ<sub>l</sub> is what their laps say on top. Positive means slower on laps than a says.
The deviations run from
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="min" data-x="lap_dev_mean" data-filter="race_rows>=1 & lap_races>=1">…</span> %
(Sergio Pérez) to
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="max" data-x="lap_dev_mean" data-filter="race_rows>=1 & lap_races>=1">…</span> %
(Valtteri Bottas), and the lap effect correlates
<span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="corr" data-x="mean" data-y="lap_mean" data-filter="race_rows>=1 & lap_races>=1">…</span>
with the shared ability over these drivers. For 6 of them the 90 % interval
excludes zero: Pérez and Alexander Albon faster on laps, Bottas, Alonso, Daniel Ricciardo
and, only just, Lewis Hamilton slower.</p>
<p>A deviation mixes two things. The race part and the lap part cover different seasons,
so it takes up any change in the driver after 2020 beyond the shared age curve and
their career slope: the long careers (Alonso, Lewis Hamilton, Bottas, Ricciardo) mostly
come out slower on laps than their earlier results suggest. And it takes up what the
two measures see differently: a finishing gap includes strategy and the pit-stop and
safety-car time the laps give to group shifts.</p>
```

```@raw html
<div id="fig-laps-dev" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-dev", {
  data: { url: "assets/data/joint/drivers.csv",
          format: { type: "csv", parse: { race_rows: "number", lap_races: "number", mean: "number",
                                          lap_dev_mean: "number", lap_dev_q05: "number", lap_dev_q95: "number",
                                          lap_mean: "number" } } },
  transform: [{ filter: "datum.race_rows > 0 && datum.lap_races > 0" }],
  width: "container", height: { step: 18 },
  encoding: {
    y: { field: "name", type: "nominal", title: null, sort: { field: "lap_dev_mean", order: "ascending" } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "race_rows", title: "Race results, 1950–2020" },
              { field: "lap_races", title: "Races with laps, 2021–2026" },
              { field: "mean", title: "Shared ability a (%)", format: ".2f" },
              { field: "lap_dev_mean", title: "Lap deviation (%)", format: ".2f" },
              { field: "lap_mean", title: "Lap effect (%)", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lap_dev_q05", type: "quantitative",
                       title: "Lap deviation δ_l, % of time (positive = slower on laps than the shared ability)" },
                  x2: { field: "lap_dev_q95" } } },
    { mark: { type: "point", filled: true, size: 50, color: "#54a24b" },
      encoding: { x: { field: "lap_dev_mean", type: "quantitative" } } }
  ]
});
</script>
```

Lap part, 2021–2026: the drivers who raced before and after 2021, posterior mean
and 90 % interval.

## Cars on laps

```@raw html
<p>Each car-season's lap effect is its team's race-to-race walk averaged over its laps,
centred within the season. Over the
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="count" data-format="int">…</span>
car-seasons they run from
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="min" data-x="mean">…</span> % to
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="max" data-x="mean">…</span> %
of lap time.</p>
```

```@raw html
<div id="fig-laps-cars" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-cars", {
  data: { url: "assets/data/joint/lap_cars.csv",
          format: { type: "csv", parse: { laps: "number", mean: "number", sd: "number", season: "number" } } },
  // "constructor" can't be used as a field name in Vega (Object.prototype); use a copy
  transform: [{ calculate: "datum.constructor", as: "team" }],
  width: "container", height: 380,
  mark: { type: "circle", size: 80, opacity: 0.8 },
  encoding: {
    x: { field: "season", type: "ordinal", title: "Season" },
    y: { field: "mean", type: "quantitative", title: "Car effect, % of lap time (negative = faster)" },
    color: { field: "team", type: "nominal", title: "Constructor", legend: null },
    tooltip: [{ field: "team", title: "Constructor" }, { field: "season", title: "Season" },
              { field: "mean", title: "Car effect (%)", format: ".2f" }, { field: "sd", title: "sd", format: ".2f" },
              { field: "laps", title: "Clean laps" }]
  }
});
</script>
```

Lap part, 2021–2026: each car-season's lap effect, one colour per constructor.

## Peak pace and consistency

The model splits each driver's clean laps in two
([#113](https://github.com/aleccrowell/diomedes/issues/113)). The **peak** is
their pace on the car's limit. On other laps they **fall short** of it.
How often, and by how much, varies by driver and by car-season, because a hard
car to drive shouldn't read as inconsistent drivers. Mean pace is the peak plus
the expected shortfall (how often × how far). All three are in % of lap time
against the average of the drivers with laps, lower = better. The shortfall is net
of the traffic, lead and big-lead terms, of the field's pace on the lap, and of
incidents, which have their own losses.

```@raw html
<p>Most of the difference between drivers is peak pace. Over the
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="count" data-filter="laps>=2000" data-format="int">…</span>
drivers with at least 2,000 clean laps, the peaks run from
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="min" data-x="peak" data-filter="laps>=2000">…</span> % to
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="max" data-x="peak" data-filter="laps>=2000">…</span> %,
and the expected shortfalls only from
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="min" data-x="short_mean" data-filter="laps>=2000" data-format="3">…</span> % to
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="max" data-x="short_mean" data-filter="laps>=2000" data-format="3">…</span> %.
The two are unrelated (correlation
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="corr" data-x="peak" data-y="short_mean" data-filter="laps>=2000">…</span>),
and peak and mean pace correlate
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="corr" data-x="peak" data-y="mean_pace" data-filter="laps>=2000">…</span>.
Max Verstappen has both the fastest peak and the smallest expected shortfall: he falls
short on
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="min" data-x="short_freq" data-filter="laps>=2000" data-format="pct">…</span>
of laps, where the most is
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="max" data-x="short_freq" data-filter="laps>=2000" data-format="pct">…</span>.
Drivers differ mostly in how often they fall short, not how far: the mean size of a
shortfall stays between
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="min" data-x="short_size" data-filter="laps>=2000" data-format="1">…</span> % and
<span class="diomedes-stat" data-path="assets/data/joint/peak.csv" data-stat="max" data-x="short_size" data-filter="laps>=2000" data-format="1">…</span> %.</p>
<p>A caveat: a shortfall the driver chose and one they couldn't avoid look the same.
Beyond the traffic and lead terms, a car managing its pace (holding a position,
saving tyres or fuel) reads as falling short. Wet laps are read through the wet
tyres' own offsets, each race's wetness and each driver's and car's wet skill
(<a href="#Track-conditions">below</a>), so a wet race doesn't make a driver look
inconsistent; rain falling still goes mostly to the shortfall.</p>
```

```@raw html
<div id="fig-laps-peak" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-peak", {
  data: { url: "assets/data/joint/peak.csv",
          format: { type: "csv", parse: { laps: "number", peak: "number", peak_sd: "number", mean_pace: "number",
                                          short_mean: "number", short_mean_sd: "number", short_sd: "number",
                                          short_freq: "number", short_size: "number" } } },
  transform: [{ filter: "datum.laps >= 2000" }],
  params: [{ name: "zoom", select: "interval", bind: "scales" }],
  width: "container", height: 420,
  mark: { type: "circle", opacity: 0.8 },
  encoding: {
    x: { field: "peak", type: "quantitative", title: "Peak pace (%, lower = faster)", scale: { zero: false } },
    y: { field: "short_mean", type: "quantitative", title: "Expected shortfall (%, lower = more consistent)",
         scale: { zero: false } },
    size: { field: "laps", type: "quantitative", title: "Clean laps", scale: { range: [20, 300] } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "laps", title: "Clean laps" },
              { field: "peak", title: "Peak (%)", format: ".2f" },
              { field: "mean_pace", title: "Mean pace (%)", format: ".2f" },
              { field: "short_mean", title: "Expected shortfall (%)", format: ".3f" },
              { field: "short_freq", title: "Share of laps short", format: ".0%" },
              { field: "short_size", title: "Mean shortfall when short (%)", format: ".2f" }]
  }
});
</script>
```

Lap part, 2021–2026. Drivers with at least 2,000 clean laps, at the base rates: a dry race, with a car
whose own shortfall offsets are zero.

## Track conditions

From 2021 the F1 timing data says which tyre compound each lap was run on, the
track temperature and whether rain was falling
([#116](https://github.com/aleccrowell/diomedes/issues/116)). The model uses them
on the clean laps through these terms:
- an offset for each compound against the SOFT, and a stint slope per compound on
  top of the shared stint curve;
- a slope on track temperature, against the race's mean;
- rain on the peak, and wet tyres and rain on how often and how far laps fall
  short;
- on wet-tyre laps (intermediates and wets): each driver's deviation from their dry
  pace, each car-season's, and an offset for each race run partly or fully on wet tyres;
- a stint slope for each race, around the shared tyre curve
  ([#124](https://github.com/aleccrowell/diomedes/issues/124), [below](#How-fast-tyres-wore-at-each-race));
- each stint's true tyre age: a set used earlier in the weekend starts older, from
  the timing data's tyre ages;
- pit stops checked against the timing data's tyre changes
  ([#151](https://github.com/aleccrowell/diomedes/issues/151)): stops it shows are
  added, and stops it doesn't confirm under a safety car or red flag (mostly double
  records) are dropped. The in- and out-laps of a stop between slicks and wet tyres
  form groups of their own ([#170](https://github.com/aleccrowell/diomedes/issues/170)).

```@raw html
<div id="manifest-laps-conditions"></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/manifest.json").then(r => r.json()).then(m => {
  const g = m.convergence.groups, f = x => x ? `max R-hat ${x.max_rhat} (min bulk ESS ${x.min_ess})` : "–";
  document.getElementById("manifest-laps-conditions").innerHTML =
    `<p><small>Convergence: conditions terms ${f(g.conditions)}; wet deviations of drivers, car-seasons and races
     ${f(g.wet)}; races' stint slopes ${f(g.race_degradation)}; tyre management and starts ${f(g.lap_tyres_starts)}.</small></p>`;
});
</script>
```

```@raw html
<p><b>Compounds.</b> Against the SOFT, a MEDIUM lap is
<span class="diomedes-stat" data-path="assets/data/joint/conditions.csv" data-stat="min" data-x="mean" data-filter="group==compound & mean<1">…</span> %
slower and a HARD lap
<span class="diomedes-stat" data-path="assets/data/joint/conditions.csv" data-stat="max" data-x="mean" data-filter="group==compound & mean<1">…</span> %
slower, at the same tyre age. Through a stint they lose pace at much the same rate as
the SOFT (the compound stint slopes in the table below). In the average wet race, an
INTERMEDIATE lap is
<span class="diomedes-stat" data-path="assets/data/joint/conditions.csv" data-stat="min" data-x="mean" data-filter="group==compound & mean>1" data-format="1">…</span> %
slower than a dry SOFT lap and a WET lap
<span class="diomedes-stat" data-path="assets/data/joint/conditions.csv" data-stat="max" data-x="mean" data-filter="group==compound & mean>1" data-format="1">…</span> %
slower. On those tyres laps get faster through the stint. That is probably mostly the
track drying or the rain easing, not the tyres.</p>
<p><b>Temperature and rain.</b> A track 10 °C hotter than the race's mean makes the lap
<span class="diomedes-stat" data-path="assets/data/joint/conditions.csv" data-stat="mean" data-x="mean" data-filter="group==pace & mean>0">…</span> %
slower. Rain falling barely moves the peak beyond the tyres (−0.22 %); it goes to the
shortfall instead. In rain, laps fall short of the peak far more often (logit +2.1)
and by more (log +0.46). On wet tyres laps fall short by less (log −0.66), as the
tyres' own offsets already carry the slower limit; how often they fall short on them
(logit +1.1 ± 0.4) is less well measured.</p>
<p><b>The field's pace.</b> A lap moves with the field's pace on that lap by the
field-pace slope in the table, well below 1: conditions don't explain why the field's
pace moves a driver's limit only weakly.</p>
```

```@raw html
<div id="laps-conditions-table"></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/conditions.csv").then(r => r.text()).then(t => {
  const rows = t.trim().split("\n").slice(1).map(l => {
    const c = l.match(/("[^"]*"|[^,]+)/g).map(x => x.replace(/^"|"$/g, ""));
    return { group: c[1], label: c[2], unit: c[3], mean: Number(c[4]), sd: Number(c[5]) };
  });
  let h = "<table><thead><tr><th>Term</th><th>Mean</th><th>sd</th><th>Unit</th></tr></thead><tbody>";
  for (const r of rows) h += `<tr><td>${r.label}</td><td>${r.mean.toFixed(3)}</td><td>${r.sd.toFixed(3)}</td><td>${r.unit}</td></tr>`;
  document.getElementById("laps-conditions-table").innerHTML = h + "</tbody></table>";
});
</script>
```

### How fast tyres wore at each race

```@raw html
<p>Track surface, temperature and the compounds Pirelli brings change how quickly every
tyre loses pace at a race. So each race has its own stint slope, around the shared
tyre curve and centred over the races, measured against each stint's age relative
to the race's average. 116 of the
<span class="diomedes-stat" data-path="assets/data/joint/race_degradation.csv" data-stat="count" data-format="int">…</span>
races' slopes differ from zero by more than 1.645 sd. Japan 2022 wore fastest, at
+<span class="diomedes-stat" data-path="assets/data/joint/race_degradation.csv" data-stat="max" data-x="mean" data-format="1">…</span> %
per 10 laps against the average race, and Canada 2024 slowest, at
<span class="diomedes-stat" data-path="assets/data/joint/race_degradation.csv" data-stat="min" data-x="mean" data-format="1">…</span> %.
Japan 2022 was run entirely on wet tyres and Canada 2024 partly, so their slopes
probably include the track drying or getting wetter as well.</p>
```

A per-compound slope keyed to Pirelli's C-numbers (C1, the hardest, to C6) didn't do
this job ([#124](https://github.com/aleccrowell/diomedes/issues/124)). Once each
race's own level is taken out, the compounds wear alike, and what varies is the race.

```@raw html
<div id="fig-laps-race-deg" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-race-deg", {
  data: { url: "assets/data/joint/race_degradation.csv",
          format: { type: "csv", parse: { laps: "number", mean: "number", sd: "number" } } },
  transform: [{ calculate: "substring(datum.id, 0, 4) + ' ' + replace(datum.name, ' Grand Prix', '')", as: "race" },
              { calculate: "datum.mean - 1.645 * datum.sd", as: "lo" },
              { calculate: "datum.mean + 1.645 * datum.sd", as: "hi" }],
  width: "container", height: { step: 9 },
  encoding: {
    y: { field: "race", type: "nominal", title: null, sort: { field: "mean", order: "ascending" },
         axis: { labelFontSize: 8 } },
    tooltip: [{ field: "race", title: "Race" }, { field: "laps", title: "Clean laps" },
              { field: "mean", title: "Stint slope (% per 10 laps)", format: ".2f" },
              { field: "sd", title: "sd", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative",
                       title: "Race's stint slope against the average race, % per 10 laps (positive = tyres wore faster)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 25 },
      encoding: { x: { field: "mean", type: "quantitative" } } }
  ]
});
</script>
```

Lap part, 2021–2026: every race, posterior mean and ±1.645 sd.

### How wet each race was

```@raw html
<p>Two wet races aren't alike: a drying track after an early shower is much quicker than
standing water. So each of the
<span class="diomedes-stat" data-path="assets/data/joint/wet_races.csv" data-stat="count" data-format="int">…</span>
races with wet-tyre laps gets its own offset on them, centred over those races. Without
it the car-seasons' wet deviations would take up how wet their races were. Monaco 2023's
wet laps were the slowest against the average wet race, by
+<span class="diomedes-stat" data-path="assets/data/joint/wet_races.csv" data-stat="max" data-x="mean" data-format="1">…</span> %,
and Singapore 2022's the quickest, at
<span class="diomedes-stat" data-path="assets/data/joint/wet_races.csv" data-stat="min" data-x="mean" data-format="1">…</span> %.
For races run entirely on wet tyres (Turkey 2021, Japan 2022, São Paulo 2024), the
offset can't be told apart from the race's mean lap. It stays near zero with a wide sd.</p>
```

```@raw html
<div id="laps-wet-races-table"></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/wet_races.csv").then(r => r.text()).then(t => {
  const rows = t.trim().split("\n").slice(1).map(l => {
    const c = l.match(/("[^"]*"|[^,]+)/g).map(x => x.replace(/^"|"$/g, ""));
    return { id: c[0], name: c[1], laps: Number(c[2]), mean: Number(c[3]), sd: Number(c[4]) };
  });
  let h = "<table><thead><tr><th>Race</th><th>Wet-tyre laps</th><th>Offset (%)</th><th>sd</th></tr></thead><tbody>";
  for (const r of rows) h += `<tr><td>${r.id.slice(0, 4)} ${r.name}</td><td>${r.laps}</td><td>${r.mean.toFixed(2)}</td><td>${r.sd.toFixed(2)}</td></tr>`;
  document.getElementById("laps-wet-races-table").innerHTML = h + "</tbody></table>";
});
</script>
```

### Wet-weather skill: drivers

```@raw html
<p>The drivers' wet deviations are centred across drivers. A negative one means the driver
loses less pace on wet tyres than the others do, relative to their own dry pace, in
the same car and the same race. Over the
<span class="diomedes-stat" data-path="assets/data/joint/wet_drivers.csv" data-stat="count" data-filter="wet_laps>=100" data-format="int">…</span>
drivers with at least 100 wet-tyre laps, they run from
<span class="diomedes-stat" data-path="assets/data/joint/wet_drivers.csv" data-stat="min" data-x="mean" data-filter="wet_laps>=100">…</span> %
(Verstappen) to
+<span class="diomedes-stat" data-path="assets/data/joint/wet_drivers.csv" data-stat="max" data-x="mean" data-filter="wet_laps>=100">…</span> %
(Yuki Tsunoda); their spread is in the conditions table above.</p>
```

Read them with two caveats:
- **Few races.** Wet-tyre laps are about 5 % of the clean laps, from a handful of
  races, so one race goes a long way.
- **Wet tyres, not rain.** The deviation is on intermediate and wet-tyre laps. A
  damp track on slicks counts as dry.

```@raw html
<div id="fig-laps-wet" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-wet", {
  data: { url: "assets/data/joint/wet_drivers.csv",
          format: { type: "csv", parse: { wet_laps: "number", mean: "number", sd: "number" } } },
  transform: [{ filter: "datum.wet_laps >= 100" },
              { calculate: "datum.mean - 1.645 * datum.sd", as: "lo" },
              { calculate: "datum.mean + 1.645 * datum.sd", as: "hi" }],
  width: "container", height: { step: 18 },
  encoding: {
    y: { field: "name", type: "nominal", title: null, sort: { field: "mean", order: "ascending" } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "wet_laps", title: "Wet-tyre laps" },
              { field: "mean", title: "Wet deviation (%)", format: ".2f" },
              { field: "sd", title: "sd", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative",
                       title: "Wet-tyre deviation, % of lap time (negative = better in the wet)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 50 },
      encoding: { x: { field: "mean", type: "quantitative" } } }
  ]
});
</script>
```

Lap part, 2021–2026. Drivers with at least 100 wet-tyre laps: posterior mean and ±1.645 sd
(about a 90 % interval).

### Wet-weather performance: cars

```@raw html
<p>Each of the
<span class="diomedes-stat" data-path="assets/data/joint/wet_cars.csv" data-stat="count" data-format="int">…</span>
car-seasons with a wet-tyre lap has its own deviation, centred over all of them and
shrunk towards zero by a shared spread (in the conditions table). Cars with few wet laps
stay close to zero with wide intervals. They run from
<span class="diomedes-stat" data-path="assets/data/joint/wet_cars.csv" data-stat="min" data-x="mean">…</span> %
(McLaren 2023) to
+<span class="diomedes-stat" data-path="assets/data/joint/wet_cars.csv" data-stat="max" data-x="mean">…</span> %
(Haas 2023). A driver and their car can differ: Red Bull's 2024 car comes out slower
than average in the wet, while Verstappen is the best of the drivers.</p>
```

```@raw html
<div id="fig-laps-wet-cars" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-wet-cars", {
  data: { url: "assets/data/joint/wet_cars.csv",
          format: { type: "csv", parse: { wet_laps: "number", mean: "number", sd: "number" } } },
  transform: [{ calculate: "replace(datum.id, /_(\\d{4})$/, ' $1')", as: "car" },
              { calculate: "datum.mean - 1.645 * datum.sd", as: "lo" },
              { calculate: "datum.mean + 1.645 * datum.sd", as: "hi" }],
  width: "container", height: { step: 14 },
  encoding: {
    y: { field: "car", type: "nominal", title: null, sort: { field: "mean", order: "ascending" } },
    tooltip: [{ field: "car", title: "Car-season" }, { field: "wet_laps", title: "Wet-tyre laps" },
              { field: "mean", title: "Wet deviation (%)", format: ".2f" },
              { field: "sd", title: "sd", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.6 },
      encoding: { x: { field: "lo", type: "quantitative",
                       title: "Car's wet-tyre deviation, % of lap time (negative = better in the wet)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true },
      encoding: { x: { field: "mean", type: "quantitative" },
                  size: { field: "wet_laps", type: "quantitative", title: "Wet-tyre laps",
                          scale: { range: [15, 90] } } } }
  ]
});
</script>
```

Lap part, 2021–2026. Every car-season with a wet-tyre lap: posterior mean and ±1.645 sd; the
point's size shows its wet-tyre laps.

## Age and career

The lap part has no age curve of its own. Over 2021–2026 one wouldn't be identified:
each driver covers at most six consecutive ages, and their career slope takes up any
steady change across them. In the joint fit the lap part uses the shared age curve and
each driver's shared career slope, both measured mostly from the race part's results
since 1950. For how pace changes over a career, see [Careers](careers.md).

## Circuit slopes

```@raw html
<p>Each car-season has a slope on three circuit dimensions, centred within the
season: how much faster or slower it is, relative to the field, at a circuit one
standard deviation above average across the races. The dimensions are average lap speed, street score (0–1; see the
<a href="https://github.com/aleccrowell/diomedes/tree/master/reference/circuits">circuit tables</a>)
and air temperature at race time. Positive means relatively <b>slower</b> there. The
speed slopes run from
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="min" data-x="speed_mean">…</span> % to
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="max" data-x="speed_mean">…</span> % per sd,
the street-score slopes from
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="min" data-x="street_mean">…</span> % to
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="max" data-x="street_mean">…</span> %,
and the temperature slopes from
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="min" data-x="temp_mean">…</span> % to
<span class="diomedes-stat" data-path="assets/data/joint/lap_cars.csv" data-stat="max" data-x="temp_mean">…</span> %.
The race-to-race walk of each team's form can take up some of what the circuit slopes
would otherwise carry.</p>
```

```@raw html
<div id="fig-laps-circuits" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-laps-circuits", {
  data: { url: "assets/data/joint/lap_cars.csv",
          format: { type: "csv", parse: { laps: "number", speed_mean: "number", street_mean: "number", temp_mean: "number" } } },
  transform: [
    { fold: ["speed_mean", "street_mean", "temp_mean"], as: ["dimension", "slope"] },
    { calculate: "{speed_mean: 'Speed', street_mean: 'Street score', temp_mean: 'Temperature'}[datum.dimension]", as: "dim" }
  ],
  width: "container", height: 220,
  mark: { type: "tick", opacity: 0.6, thickness: 2 },
  encoding: {
    x: { field: "slope", type: "quantitative", title: "Slope, % of lap time per sd (positive = relatively slower)" },
    y: { field: "dim", type: "nominal", title: null },
    tooltip: [{ field: "id", title: "Car-season" }, { field: "dim", title: "Dimension" },
              { field: "slope", title: "Slope (%)", format: ".2f" }, { field: "laps", title: "Clean laps" }]
  }
});
</script>
```

Lap part, 2021–2026: every car-season.

## Convergence

The table gives the largest R-hat and the smallest bulk ESS over each group of
exported quantities, from the whole joint fit, and how many of the group's quantities
have an R-hat over 1.05. The chains' mean log densities are in `modes.csv`.

```@raw html
<div id="laps-convergence"></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/manifest.json").then(r => r.json()).then(m => {
  const names = { drivers: "Shared driver abilities", lap_deviations: "Lap deviations", slopes: "Career slopes",
                  incident_offsets: "Incident offsets", age_curve: "Age curve", lap_drivers: "Lap effects: drivers",
                  lap_cars: "Lap effects: car-seasons", lap_tyres_starts: "Tyre management and starts",
                  lap_circuits: "Circuit slopes (laps)", peak: "Peak pace and shortfall", wet: "Wet deviations",
                  race_degradation: "Races' stint slopes", conditions: "Conditions terms",
                  race_cars: "Race part: car-seasons", race_walks: "Race part: walks", race_seasons: "Race part: seasons",
                  race_circuits: "Race part: circuit slopes" };
  const g = m.convergence.groups;
  let h = "<table><thead><tr><th>Group</th><th>n</th><th>Max R-hat</th><th>Min bulk ESS</th><th>R-hat over 1.05</th></tr></thead><tbody>";
  for (const k of Object.keys(g)) {
    const x = g[k];
    h += `<tr><td>${names[k] || k}</td><td>${x.n}</td><td>${x.max_rhat}</td><td>${x.min_ess}</td><td>${x.over_105}</td></tr>`;
  }
  h += `</tbody></table><p><small>${m.chains} chains × ${m.draws_per_chain} draws; mean log density by chain:
        ${m.mean_logjoint_by_chain.join(", ")}; ${m.convergence.divergences} divergence(s).</small></p>`;
  document.getElementById("laps-convergence").innerHTML = h;
});
</script>
```

## Download the data

```@raw html
<p><a class="diomedes-data" data-path="assets/data/joint/lap_drivers.csv"><code>lap_drivers.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/lap_cars.csv"><code>lap_cars.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/drivers.csv"><code>drivers.csv</code></a> (lap deviations), <a class="diomedes-data" data-path="assets/data/joint/peak.csv"><code>peak.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/conditions.csv"><code>conditions.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/wet_drivers.csv"><code>wet_drivers.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/wet_cars.csv"><code>wet_cars.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/wet_races.csv"><code>wet_races.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/race_degradation.csv"><code>race_degradation.csv</code></a>, <a class="diomedes-data" data-path="assets/data/joint/modes.csv"><code>modes.csv</code></a> and <a class="diomedes-data" data-path="assets/data/joint/manifest.json"><code>manifest.json</code></a>. Columns are described in <a href="../data/">Data downloads</a>.</p>
```
