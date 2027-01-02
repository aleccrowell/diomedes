# Joint race + lap model

Every F1 result on this site comes from one fit of one model: the race model on
the seasons before 2021 and the lap model on every lap since, with one ability
per driver shared by both ([#128](https://github.com/aleccrowell/diomedes/issues/128)).
[`joint_effects`](@ref) builds it from the two submodels.

## Two parts, two periods

- **The race part** is the pace + loss race model
  `pl_durc_rw_kappa_age_big_slope_dev_circ_track_walk1_works_dinc` (see
  [Gap and pace + loss models](@ref)) on every championship race of 1950–2020
  (Jolpica): classified finishers (lapped cars as intervals before 1996), and retirements from
  1996 as partial gaps.
- **The lap part** is the lap-time model (see [Lap-time model](@ref)) on every lap of
  2021–2026: Jolpica lap times, pit stops reconciled with the timing data, and the
  per-lap tyre, temperature and rain conditions that the timing data has from 2021.

The two parts cover different races. A finishing gap is the sum of a driver's laps,
so a race in both would be counted twice. The split falls where the conditions data
starts.

## What the parts share

```math
a^\text{race}_d = a_d, \qquad a^\text{lap}_d = \kappa_L\, a_d + \delta_d ,
```

- **One ability per driver,** ``a_d``, for every driver in either part, in % of race
  time (average-season units, negative = faster), ``a_d \sim \mathcal{N}(0, \sigma_a)``.
  A driver who raced only before 2021 has only a race effect, and a driver who
  raced only since has only a lap effect: in both cases ``a_d`` is measured from that part alone.
- **A pace scale for the lap part,** ``\kappa_L``
  ([#210](https://github.com/aleccrowell/diomedes/issues/210)). The race part multiplies
  abilities by each season's pace scale ``\kappa_s``, which averages 1 over the seasons and is
  under 0.5 by 2020: fields are closer than they were. The lap part needs a scale too, or
  the same drivers' effects would spread out again at the boundary. Its prior is centred on the race
  part's last season, ``\log\kappa_L \sim \mathcal{N}(\log\kappa_{2020}, 0.5)``, and the drivers in
  both parts measure it.
- **A lap deviation** ``\delta_d \sim \mathcal{N}(0, \tau_l)`` for each driver in
  both parts, in % of lap time: how far their lap-part pace departs from what their
  race-part ability predicts.
  The shared ability is anchored to the race part, the long history. With a
  deviation in each part, a driver in both would have three terms for two
  effects, and ``a_d`` would be a compromise between them set by the priors
  rather than by the data.
- **One age curve,** on the race data's one-year age bins; the lap part reads it
  at its drivers' ages.
- **One career slope per driver,** on a common age centre: each driver's mean age,
  weighted by races, over their race results and their lap-part seasons. With a
  centre for each part, a shared slope would give the level two meanings.
- **One incident offset per driver,** on the log-odds of an incident. Both parts use
  the race model's incident process (below); each keeps its own baseline rate and
  loss sizes.

Everything else stays in its own part: race levels, pace noise, the car terms
(car-season effects, chassis and engine walks and works teams in the race part;
a chassis walk from race to race in the lap part), conditions, traffic and tyres.
So cars, walks and conditions adjust to the pooled drivers, but car effects
before and after 2021 aren't on a common footing.

The model has these drivers:

```@raw html
<ul>
<li><span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-x="mean" data-format="int">…</span> drivers in all;</li>
<li><span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-x="mean" data-filter="race_rows>0" data-format="int">…</span> with race results (1950–2020);</li>
<li><span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-x="mean" data-filter="lap_races>0" data-format="int">…</span> with laps (2021–2026);</li>
<li><span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="count" data-x="mean" data-filter="race_rows>0 & lap_races>0" data-format="int">…</span> in both, each with a lap deviation.</li>
</ul>
```

## Every lap

The lap part uses every lap, not only the clean ones (`alllaps`), so that it measures a
share of total time, as the race part does.

- **Clean green-flag laps** carry the lap model's full terms.
- **The other laps** (safety-car, VSC and red-flag laps, restart laps, pit in- and
  out-laps) take a shift for their group. Laps
  under neutralisation and restarts share a shift per race and lap, the others one
  per race and lap type. The shifts are pooled by lap type and sampled centred
  ([#172](https://github.com/aleccrowell/diomedes/issues/172)). A driver's and car's pace
  applies to these laps too, except the neutralised ones, where nobody runs at their own pace.
- **Red-flag suspensions are left out** lap by lap: a lap over 3 times the race's
  median clean lap holds a suspension or a garage repair, not racing
  ([#170](https://github.com/aleccrowell/diomedes/issues/170)).
- **Stops between slick and wet tyres** have their in- and out-laps grouped apart
  from the race's other pit laps, since they differ in size by several % of a lap
  ([#170](https://github.com/aleccrowell/diomedes/issues/170)).
- **Lap 1** stays in the lap model's start term.

## One pace per driver and race

On every lap of a race a driver has the same pace
([#210](https://github.com/aleccrowell/diomedes/issues/210)):

```math
p_{d,r} = a^\text{lap}_d + c_d(r) + b_{m,r} + w_{m,r} + e_{d,r},
\qquad w_{m,r} \sim \mathcal{N}(0, \tau_{cw}), \quad e_{d,r} \sim \mathcal{N}(0, \tau_{dr}) ,
```

with ``c_d`` the career terms and the car's circuit slopes, ``b_{m,r}`` the car's form as a slow
walk from race to race, ``w_{m,r}`` the car's race day, which its two drivers share, and ``e_{d,r}`` the
driver's own. Team-mate gaps vary from race to race by over ten times as much as lap noise
and the walk alone allow. Without these terms the walk took up one-off days as lasting changes of
form, and the laps of one race counted as independent evidence.

## Losses by race

On a lap, a driver runs at their peak or falls short of it (see [The lap-time model](@ref)). How
often and by how much varies widely between races: at some circuits nearly every lap falls
short, at others few do. Each race therefore has its own share and size of shortfall, and its own
slopes of both on the field's pace, all partially pooled
([#210](https://github.com/aleccrowell/diomedes/issues/210)). With values shared by all
races the posterior had two solutions, and the chains split between them.

For some races two readings still fit about equally well (most laps lose a little time, or few do and
the whole race was slower). The chains move between them slowly, so these per-race terms have the
highest R-hat in the fit. They aren't published, and the drivers' and cars' effects don't depend on them
(see below).

## Incidents in both parts

The race part's incidents are the pace + loss model's (see
[Noise: pace and incidents](@ref)): at most one per driver per race, a routine or a
big loss in % of race time. The lap part uses the same process, in place of the lap
model's own big losses and incident proneness: each driver-race has at most one
incident, landing on one of its laps, its size in % of race time converted to the
laps' units by the race's number of laps. In the lap part
incidents have a single size: with two, the routine one drifted to losses of about a second in
most driver-races, which are shortfalls, not incidents. The driver's incident offset is shared,
so a driver who often lost time before 2021 starts from that record after it.

## What links the two periods

Only two things carry information across 2020/2021: the drivers who raced before and after 2021, and
the shared age curve, career slopes and incident offsets. A driver who raced only
from 2021 is placed against the earlier field through team-mates and rivals who
also raced before.

```@raw html
<p>For the drivers who raced before and after 2021, the lap effect (κ<sub>L</sub>·a + δ) and the race-part ability (a)
correlate at <span class="diomedes-stat" data-path="assets/data/joint/drivers.csv" data-stat="corr" data-x="mean" data-y="lap_mean" data-filter="race_rows>0 & lap_races>0">…</span>
(posterior means).</p>
```

A positive deviation means a driver's laps since 2021 were slower than their
race-part ability predicts, after the shared career slope and age curve: a late
decline beyond the slope, or a race record that rested on things the laps measure
differently. A driver with few results in one part has a deviation close to zero
and a wide interval.

## Fitting and exporting

`scripts/joint_setup.jl` builds both parts as the fit uses them, and
`scripts/joint_fit.jl` runs one chain per process (see [Running long fits](@ref)):

```
julia --project scripts/joint_fit.jl bench              # one gradient's cost, and the hard stops
julia --project scripts/joint_fit.jl chain 1            # … chain 2, 3, 4, each in its own process
julia --project scripts/joint_fit.jl combine 4          # shared abilities of the saved chains
julia --project scripts/export_site.jl joint            # the site tables
```

Each chain is saved in blocks under `output/<tag>_chain<k>`, and a rerun continues from the
last block. Chain ``k`` starts from an exported draw of an earlier fit, `start=<file>`, matched by
driver, car, race and lap group (`scripts/joint_carry.jl`), or with `warm=<file>` from a draw and a fixed block metric that
`scripts/joint_metric.jl` prepares. The block metric covers a few directions in the race part's car walks
that are much more sharply curved than the rest and would otherwise force tiny steps.

The published fit is 4 chains of 150 warm-up iterations and 1,000 draws, about 10 hours per chain on a
Raspberry Pi 5, all four at once. Each chain started from a draw of a trial fit of the same model. Its sampler was checked every 100
draws, and the chains stopped at 1,000, when most of what hadn't converged was per-race loss terms.

Every block of every chain has its own random numbers
([#199](https://github.com/aleccrowell/diomedes/issues/199)).

In Julia:

```julia
using Diomedes
include("scripts/gap_data.jl"); include("scripts/joint_setup.jl")
r, l = joint_race_model(), joint_lap_model()    # the race part (1950–2020), the lap part (2021–2026)
jd = JointDrivers(r.g, l.d)                     # every driver in either, and the drivers in both
jm = joint_effects(r.rm, l.lm, jd; dev = :scaled)   # a pace scale and a deviation in the lap part
```

The model's parameters carry the prefixes `race.` and `lap.` for each part's own
terms; the shared ones (`a`, `σ_a`, `a_l`, `τ_l`, `l_κ`, the age curve, slopes and incident
offsets) have none. `a_l` is each lap driver's whole effect; `Diomedes.joint_drivers` works out
the abilities, deviations and ``\kappa_L`` from a draw.

## What is exported

`export_site.jl joint` writes every F1 table on the site to `assets/data/joint/`:
the shared abilities with their pace and incident split, ranks, car-seasons and
driver-seasons from both parts (column `part`), the race part's seasons, walks and
track terms, the shared age curve, and the lap part's driver, car, peak-pace and
conditions tables. See [Data downloads](../findings/data.md).

## Convergence of the published fit

R-hat and bulk ESS over the draws all chains have, by group of exported quantities
(from the export's `manifest.json`):

```@raw html
<div id="joint-convergence"><p>(Convergence table: loading.)</p></div>
<script>
fetch(documenterBaseURL + "/assets/data/joint/manifest.json").then(r => r.json()).then(m => {
  const c = m.convergence || {}, g = c.groups || {};
  const rows = Object.entries(g).map(([k, v]) =>
    `<tr><td>${k.replace(/_/g, " ")}</td><td>${v.n}</td><td>${v.max_rhat}</td><td>${v.min_ess}</td><td>${v.over_105}</td></tr>`).join("");
  document.getElementById("joint-convergence").innerHTML =
    `<p>${m.chains} chains × ${m.draws_per_chain} draws; max R-hat ${c.max_rhat}, min bulk ESS ${c.min_ess},
     ${c.divergences} divergences.</p>
     <table><thead><tr><th>Group</th><th>Quantities</th><th>Max R-hat</th><th>Min ESS</th><th>R-hat &gt; 1.05</th></tr></thead>
     <tbody>${rows}</tbody></table>`;
}).catch(() => {});
</script>
```

One published value has an R-hat over 1.05, one race's tyre wear. Among the fit's own parameters, 46 of
16,021 do. Most are per-race loss terms of about twenty races, which aren't exported (see
[Losses by race](@ref)). They were compared with the drivers' lap effects and the race part's cars draw by draw, and
correlate with them no more than chance allows.

The tables pool every chain. Each chain's mean log density is in `modes.csv` (see
[Checking for multiple modes](@ref)).
