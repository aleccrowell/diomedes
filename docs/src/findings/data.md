# Data downloads

Every chart on these pages is drawn from the CSV files below: posterior
summaries exported from named fits by `scripts/export_site.jl`. Each directory has
a `manifest.json` recording which fit the tables came from, its data, its
convergence, and when and from which commit they were exported. Effects in % are
on the log scale `100·log(T / T_ref)`; negative is faster. Intervals are 90%
posterior intervals (`q05`, `q95`). `sd` is the posterior standard deviation.

## Joint-model files (F1)

```@raw html
<p>Every F1 table comes from one fit of the joint race + lap model (<a href="https://github.com/aleccrowell/diomedes/issues/128">#128</a>):
the race model on F1 results 1950–2020 (Jolpica API) and the lap model on every lap of 2021–2026 (Jolpica lap times, pit stops
checked against the timing data, tyre compound, track temperature and rain from FastF1 for 2021–22 and OpenF1 from 2023). The two parts
share each driver's ability, the age curve, the career slopes and the incident offsets; drivers who raced before and after 2021 get a lap deviation.
Race-part effects are % of race time in average-season units; lap-part effects are % of the race's median clean lap, and start effects
% of lap 1. The manifest records the fit, its data, the driver counts, and convergence by group.
<a class="diomedes-data" data-path="assets/data/joint/manifest.json">manifest.json</a></p>
```

### Shared terms and the race part

```@raw html
<table>
<thead><tr><th>File</th><th>One row per</th><th>Columns</th></tr></thead>
<tbody>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/drivers.csv">drivers.csv</a></td><td>driver (either part)</td>
<td><code>id</code>, <code>name</code>; <code>race_rows</code>: race results used (1950–2020); <code>lap_races</code>: races with laps (2021–2026);
<code>rows</code>: the two together; <code>first_season</code>, <code>last_season</code>;
<code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: the shared ability a, % of race time in average-season units (κ = 1), centred over all drivers;
<code>slope_mean</code>, <code>slope_sd</code>: career slope, % per decade of age, relative to the average driver's trajectory;
<code>incident_mean</code>, <code>incident_q05</code>, <code>incident_q95</code>: incident offset, on the log-odds of an incident, relative to the average driver;
<code>pace_part_mean</code>: the ability; <code>incident_part_mean</code>, <code>incident_part_q05</code>, <code>incident_part_q95</code>:
race time the driver's incident offset adds (negative = saves) in a reference race of the race part, with the average incident rate and loss size;
<code>overall_mean</code>, <code>overall_q05</code>, <code>overall_q95</code>: the two together (see <a href="../drivers/#Speed-and-incident-proneness">Speed and incident proneness</a>);
<code>lap_dev_mean</code>, <code>lap_dev_q05</code>, <code>lap_dev_q95</code>: lap deviation δ<sub>l</sub> (drivers who raced before and after 2021; empty otherwise);
<code>lap_mean</code>, <code>lap_sd</code>: lap effect a + δ<sub>l</sub>, or a for drivers with laps only (empty for drivers without laps)</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/ranks.csv">ranks.csv</a></td><td>driver with ≥ 20 races, counting races in both parts</td>
<td><code>id</code>, <code>name</code>, <code>rows</code> (races); <code>p_top1</code>, <code>p_top3</code>, <code>p_top10</code>: share of the
posterior draws in which the driver ranks fastest, in the top 3, in the top 10 among these drivers, on race pace
(ability + incident part, see <code>drivers.csv</code>); <code>rank_median</code>, <code>rank_q05</code>, <code>rank_q95</code>;
<code>p_top1_pace</code>, <code>p_top3_pace</code>, <code>p_top10_pace</code>, <code>rank_median_pace</code>: the same on the ability alone</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/age_curve.csv">age_curve.csv</a></td><td>age (years)</td>
<td><code>age</code>; <code>race_rows</code>: race results at that age; <code>lap_races</code>: driver-races with laps at that age;
<code>mean</code>, <code>q05</code>, <code>q95</code>: the shared population career curve, % of time.
Only its shape is identified: it has no constant or linear part</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/cars.csv">cars.csv</a></td><td>car-season</td>
<td><code>id</code> (constructor_season), <code>constructor</code>, <code>season</code>; <code>part</code>: <code>race</code> (1950–2020) or <code>lap</code> (2021–2026);
<code>rows</code>: race results (race part) or races (lap part);
<code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: car effect, % of time relative to the other cars in the same season
(lap part: the team's race-to-race walk averaged over the car's laps).
Race part only: <code>chassis_mean</code>, <code>engine_mean</code>, <code>works_mean</code>, <code>residual_mean</code>: the car effect's mean split into its chassis-works walk,
engine-builder walk, works-team term and residual parts, each centred within season (they add up to <code>mean</code>);
<code>dev_mean</code>, <code>dev_sd</code>: in-season development trend, % from the season's first round to its last, relative to the field;
<code>speed_*</code>, <code>rough_*</code>, <code>temp_*</code> (mean, sd): circuit slopes, % of race time per standard deviation of the race's
average speed, road-surface roughness and air temperature, relative to the car's own races and to its field (positive = relatively slower)</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/driver_seasons.csv">driver_seasons.csv</a></td><td>driver × car-season</td>
<td><code>driver</code>, <code>name</code>, <code>season</code>, <code>part</code> (race or lap), <code>car</code>, <code>constructor</code>,
<code>rows</code>: results (race part) or races (lap part);
<code>driver_*</code>: driver part, race part κ_season × (ability + career terms averaged over that season's results), lap part
lap effect + career terms averaged over its laps; <code>car_*</code>: car part (the car-season's effect in <code>cars.csv</code>);
<code>total_*</code>: their sum. All mean, q05, q95, relative to the season's average entrant</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/walks.csv">walks.csv</a></td><td>walk × season (race part)</td>
<td><code>family</code> (chassis or engine), <code>walk</code> (the works or engine builder, as in the <a href="https://github.com/aleccrowell/diomedes/tree/master/reference/cars">car reference tables</a>), <code>season</code>;
<code>mean</code>, <code>q05</code>, <code>q95</code>: the walk's state, % of race time in average-season units, centred within season (negative = faster);
<code>own_change</code>, <code>reg_change</code>: the step into this season crosses a change of ownership or a major regulation change</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/seasons.csv">seasons.csv</a></td><td>season (race part)</td>
<td><code>season</code>, <code>races</code>; <code>pi_*</code>: probability that a result includes a routine loss;
<code>lambda_*</code>: mean routine loss, % of race time (both at average race duration, for a dry race at a circuit of average tightness); <code>kappa_*</code>: pace scale κ</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/track.csv">track.csv</a></td><td>track term (race part)</td>
<td><code>term</code> (tight, mixed, wet), <code>label</code>; <code>share</code>: mean of the covariate over the races (tight score 0–1; share of mixed or wet races);
<code>pi_odds_*</code>: factor on the odds of a routine loss; <code>lambda_mult_*</code>: factor on the mean routine loss (mean, q05, q95), both against a dry race at an open circuit</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/modes.csv">modes.csv</a></td><td>chain</td>
<td><code>chain</code>; <code>mean_logjoint</code>: the chain's mean log density (all chains are pooled in the published summaries)</td></tr>
</tbody></table>
```

### The lap part

```@raw html
<table>
<thead><tr><th>File</th><th>One row per</th><th>Columns</th></tr></thead>
<tbody>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/lap_drivers.csv">lap_drivers.csv</a></td><td>driver with laps</td>
<td><code>id</code>, <code>name</code>; <code>laps</code>: clean laps; <code>races</code>; <code>mean</code>, <code>sd</code>: lap effect a + δ<sub>l</sub> (a for drivers with laps only),
on the scale of the shared ability (centred over all drivers);
<code>tyre_mean</code>, <code>tyre_sd</code>: tyre management, % per 10 laps of stint age against the shared curve (negative = less degradation)</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/lap_cars.csv">lap_cars.csv</a></td><td>car-season, 2021–2026</td>
<td><code>id</code>, <code>constructor</code>, <code>season</code>, <code>laps</code> (clean laps); <code>mean</code>, <code>sd</code>: the team's race-to-race walk averaged over the car's laps, centred within the season;
<code>tyre_mean</code>, <code>tyre_sd</code>: as for drivers; <code>starts</code>, <code>start_mean</code>, <code>start_sd</code>: start effect, % of lap 1 against the car's pace (negative = better starts);
<code>speed_mean</code>, <code>speed_sd</code>, <code>street_mean</code>, <code>street_sd</code>, <code>temp_mean</code>, <code>temp_sd</code>: circuit slopes, % of lap time per sd of average lap speed, street score and race-time temperature, centred within the season (positive = relatively slower)</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/peak.csv">peak.csv</a></td><td>driver with laps</td>
<td><code>driver</code>, <code>name</code>, <code>laps</code>; <code>peak</code>, <code>peak_sd</code>: peak pace (the clean-lap edge); <code>mean_pace</code>: the lap effect;
<code>short_mean</code>, <code>short_mean_sd</code>: expected shortfall, how often × how far; <code>short_sd</code>, <code>short_sd_sd</code>: its standard deviation;
<code>short_freq</code>: share of laps that fall short; <code>short_size</code>: mean shortfall on those laps. All in % of lap time, lower = better,
at the base rates (a dry race, a car with zero shortfall offsets); <code>peak</code> and <code>mean_pace</code> are centred over the drivers with laps</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/conditions.csv">conditions.csv</a></td><td>term</td>
<td><code>term</code> (the fit's parameter name), <code>group</code>, <code>label</code>, <code>unit</code>; <code>mean</code>, <code>sd</code>: the compound offsets against SOFT, compound stint slopes, track temperature and rain on the pace, wet tyres and rain on the shortfall, and for reference the spreads of the wet deviations (drivers, car-seasons, races) and of the races' stint slopes, the field-pace slope and the lap noise</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/wet_drivers.csv">wet_drivers.csv</a></td><td>driver with laps</td>
<td><code>id</code>, <code>name</code>, <code>wet_laps</code>: clean laps on intermediate or wet tyres; <code>mean</code>, <code>sd</code>: deviation on those laps from the driver's dry pace, % of lap time, centred across drivers (negative = better in the wet), with the car's wet performance taken out</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/wet_cars.csv">wet_cars.csv</a></td><td>car-season with a wet-tyre lap</td>
<td><code>id</code> (constructor_season), <code>wet_laps</code>; <code>mean</code>, <code>sd</code>: the car's deviation on wet-tyre laps from its dry pace, % of lap time, centred over all car-seasons (negative = better in the wet)</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/wet_races.csv">wet_races.csv</a></td><td>race with a wet-tyre lap</td>
<td><code>id</code> (season-round), <code>name</code>, <code>wet_laps</code>; <code>mean</code>, <code>sd</code>: how much slower that race's wet-tyre laps were than the average wet race's, % of lap time, centred over these races. Races run entirely on wet tyres stay near 0 with a wide sd: their offset can't be told apart from the race's mean lap</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/joint/race_degradation.csv">race_degradation.csv</a></td><td>race, 2021–2026</td>
<td><code>id</code> (season-round), <code>name</code>, <code>laps</code> (clean laps); <code>mean</code>, <code>sd</code>: that race's stint slope against the average race, % of lap time per 10 laps of tyre age, centred over the races (positive = tyres lost pace faster)</td></tr>
</tbody></table>
```

## WRC files

```@raw html
<p>WRC 2018–2026 driven stage times (no organiser-assigned times or super specials), top two tiers. Effects are % of stage time.
<a class="diomedes-data" data-path="assets/data/wrc/manifest.json">manifest.json</a></p>
<table>
<thead><tr><th>File</th><th>One row per</th><th>Columns</th></tr></thead>
<tbody>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/drivers.csv">drivers.csv</a></td><td>driver</td>
<td><code>id</code> (wrc.com id), <code>name</code>; <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: relative to the average of all drivers in the file; <code>stages</code></td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/cars.csv">cars.csv</a></td><td>manufacturer × tier × season</td>
<td><code>id</code>, <code>manufacturer</code>, <code>tier</code>, <code>season</code>; <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: within season; <code>stage_times</code></td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/surface.csv">surface.csv</a></td><td>driver or car-season × surface</td>
<td><code>kind</code> (driver, car), <code>id</code>, <code>name</code>, <code>surface</code> (tarmac, snow, winter: Monte Carlo's snow and ice, on top of tarmac); <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: pace on that surface against its own pace elsewhere, relative to the field (drivers centred across drivers, cars within season; negative = relatively faster); <code>stage_times</code> on the surface. Only those with stage times both on and off the surface</td></tr>
<tr><td><a class="diomedes-data" data-path="assets/data/wrc/road.csv">road.csv</a></td><td>surface</td>
<td><code>surface</code> (gravel, tarmac, snow); <code>mean</code>, <code>sd</code>, <code>q05</code>, <code>q95</code>: % of stage time per unit log place in the day's start list (negative = later starters faster); <code>per_10x</code>: the 10th car on the road against the 1st</td></tr>
</tbody></table>
```
