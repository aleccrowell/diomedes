# Driver vs car

The question behind the project: how much of a result was the driver, and how
much the car? Results to 2020 come from finishing gaps and from 2021 from laps;
see [Two parts, one fit](@ref). For each season a driver raced, the model
splits their expected pace, relative to the average entrant, into two
components:

- **Driver component:** the driver's pace that season: their ability plus their
  career terms at that age (the shared age curve and their career slope). To
  2020 it comes from the race part and is scaled by that season's pace scale κ;
  from 2021 it comes from the lap part, on that part's own pace scale, and adds the
  lap deviation of drivers who
  raced before and after 2021 (see [Drivers who raced before and after 2021](@ref)).
- **Car component:** the car-season's effect, relative to the other cars that season.
  To 2020 it is the race part's car-season effect; from 2021 the lap part's car
  pace over that car's laps.

**Total** is their sum. All three are in % of race time for that season;
negative is faster. Points are posterior means and lines 90% intervals. Type a
name to see every season of a career; a driver who changed teams mid-season has
a row per car. Each row says what measured it, "race results" to 2020 and
"laps" from 2021, and the points' shape shows it too: a career that crosses
2020, such as Hamilton's or Alonso's, has rows of each.

```@raw html
<div id="fig-explorer" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-explorer", {
  data: { url: "assets/data/joint/driver_seasons.csv",
          format: { type: "csv", parse: { season: "number", rows: "number",
                    driver_mean: "number", driver_q05: "number", driver_q95: "number",
                    car_mean: "number", car_q05: "number", car_q95: "number",
                    total_mean: "number", total_q05: "number", total_q95: "number" } } },
  params: [{ name: "who", value: "Ayrton Senna", bind: { input: "text", placeholder: "driver name", name: "Driver " } }],
  transform: [
    { filter: "who != '' && indexof(lower(datum.name), lower(who)) >= 0" },
    // the "constructor" field can't be referenced in Vega expressions (it collides
    // with Object.prototype.constructor), so the team comes from the car id
    { calculate: "replace(datum.car, '_' + datum.season, '')", as: "team" },
    { calculate: "datum.part == 'race' ? 'race results (1950–2020)' : 'laps (2021–2026)'", as: "measured" },
    { calculate: "datum.name + ' ' + datum.season + ' (' + datum.team + ', ' + (datum.part == 'race' ? 'race results' : 'laps') + ')'", as: "row" },
    { fold: ["driver_mean", "car_mean", "total_mean"], as: ["part_key", "mean"] },
    { calculate: "{driver_mean: 'driver', car_mean: 'car', total_mean: 'total'}[datum.part_key]", as: "which" },
    { calculate: "datum.which == 'driver' ? datum.driver_q05 : datum.which == 'car' ? datum.car_q05 : datum.total_q05", as: "lo" },
    { calculate: "datum.which == 'driver' ? datum.driver_q95 : datum.which == 'car' ? datum.car_q95 : datum.total_q95", as: "hi" }
  ],
  width: "container", height: { step: 24 },
  encoding: {
    y: { field: "row", type: "nominal", title: null, sort: { field: "season", op: "min" }, axis: { labelLimit: 280 } },
    yOffset: { field: "which", sort: ["driver", "car", "total"] },
    // the site's driver and car colours (figures.js), not the part colours (blue/orange/green
    // mark race results, laps, and drivers on both sides of 2021); total, their sum, is grey
    color: { field: "which", type: "nominal", title: "Component", sort: ["driver", "car", "total"],
             scale: { domain: ["driver", "car", "total"], range: ["@driver", "@car", "@total"] } },
    tooltip: [{ field: "name", title: "Driver" }, { field: "season", title: "Season" },
              { field: "car", title: "Car" }, { field: "measured", title: "Measured by" },
              { field: "rows", title: "Races" }, { field: "which", title: "Component" },
              { field: "mean", title: "Mean (%)", format: ".2f" },
              { field: "lo", title: "5%", format: ".2f" }, { field: "hi", title: "95%", format: ".2f" }]
  },
  layer: [
    { mark: { type: "rule", opacity: 0.7 },
      encoding: { x: { field: "lo", type: "quantitative", title: "% of race time vs the season's average entrant (negative = faster)" },
                  x2: { field: "hi" } } },
    { mark: { type: "point", filled: true, size: 45 },
      encoding: { x: { field: "mean", type: "quantitative" },
                  shape: { field: "measured", type: "nominal", title: "Measured by",
                           scale: { domain: ["race results (1950–2020)", "laps (2021–2026)"], range: ["circle", "square"] } } } }
  ]
});
</script>
```

## Reading it

- **Driver and car components are measured on the same scale within a season**, so
  they compare directly: in Senna's Lotus seasons the driver component is the larger;
  at McLaren the car component is.
- **Across seasons**, the total isn't a measure of absolute speed. It's relative
  to that season's field, and cars are only compared within their season (see
  [The question and what is identifiable](@ref)).
- **The driver component changes over a career** through κ (to 2020) and the career
  terms. Only the curvature of the age curve and each driver's slope relative to
  the average driver are identified, so read changes within a career, not the
  absolute level of one season against another driver's in another era.
- **At 2020 to 2021 the measurement changes**, from finishing gaps to laps. The
  driver's ability is the same on both sides, but a step in the driver component
  there can come from the lap deviation, and the car component from 2021 is measured
  differently, so read a step across that boundary with care.

## Download the data

```@raw html
<p><a class="diomedes-data" data-path="assets/data/joint/driver_seasons.csv"><code>driver_seasons.csv</code></a>.
Columns are described in <a href="../data/">Data downloads</a>.</p>
```
