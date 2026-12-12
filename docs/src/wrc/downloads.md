# WRC data downloads

Every chart in the WRC pages is drawn from the CSV files below: posterior
summaries exported from the WRC fit by `scripts/export_site.jl wrc`. The
`manifest.json` records the fit, its data, its convergence by group, and when and
from which commit the tables were exported. Effects in % are on the log scale
`100·log(T / T_ref)`; negative is faster. Intervals are 90% posterior intervals
(`q05`, `q95`). `sd` is the posterior standard deviation.

```@raw html
<p>WRC 2018–2026 driven stage times (no organiser-assigned times or super specials), top two tiers. Effects are % of stage time.
<a class="diomedes-data" data-path="assets/data/wrc/manifest.json">manifest.json</a></p>
<table>
<thead><tr><th>File</th><th>One row per</th><th>Columns</th></tr></thead>
<tbody>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/drivers.csv">drivers.csv</a></td><td>driver</td>
<td><code>id</code> (wrc.com id), <code>name</code>; <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: incident-free pace, relative to the average of all drivers in the file (<code>pace_part_mean</code> repeats the mean); <code>stages</code>; <code>incident_mean</code>: the driver's offset on the log-odds of losing time on a stage; <code>incident_part_mean</code>, <code>incident_part_q05</code>, <code>incident_part_q95</code>: the time the driver's proneness to losing time adds (positive) or saves in a reference stage with the average chance and size of time losses; <code>overall_mean</code>, <code>overall_q05</code>, <code>overall_q95</code>: race pace, the sum (<a href="https://github.com/aleccrowell/diomedes/issues/188">#188</a>)</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/cars.csv">cars.csv</a></td><td>manufacturer × tier × season</td>
<td><code>id</code>, <code>manufacturer</code>, <code>tier</code>, <code>season</code>; <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: within season; <code>stage_times</code></td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/surface.csv">surface.csv</a></td><td>driver or car-season × surface</td>
<td><code>kind</code> (driver, car), <code>id</code>, <code>name</code>, <code>surface</code> (tarmac, snow, winter: Monte Carlo's snow and ice, on top of tarmac); <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: pace on that surface against its own pace elsewhere, relative to the field (drivers centred across drivers, cars within season; negative = relatively faster); <code>stage_times</code> on the surface. Only those with stage times both on and off the surface</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/road.csv">road.csv</a></td><td>surface × band of start places</td>
<td><code>surface</code> (gravel, tarmac, snow), <code>bin</code> (1–10), <code>places</code> (the band of places in the day's start list: 1, 2, 3, 4–5, 6–8, 9–12, 13–20, 21–30, 31–50, 51+), <code>rows</code> (stage times on that surface in the band); <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: the level in % of stage time, relative to the surface's average place (negative = faster)</td></tr>
</tbody></table>
```
