# Lap-time model

[`lap_effects`](@ref) / [`fit_laps`](@ref): per-lap pace instead of whole-race
times (#12). It uses partial races before a retirement and has far more data
per driver–car pair. It is the lap part of the published
[Joint race + lap model](@ref), on every lap of 2021–2026 with the #108 and #113
terms and the per-lap track conditions (#116, #124); see
[The joint model's lap part](@ref) below for what changes there.

## Outcome and clean laps

```
y = 100·log(t / median clean lap of the race)
```

This is on the same % scale as the race-time models. [`prepare_laps`](@ref)
keeps clean green-flag laps and excludes:

- lap 1 (the standing start);
- race-wide slow laps (safety car, VSC, red flag), detected when the field's
  median lap is over 1.25× the race median, plus the restart lap after each;
- a car's laps over 2× its own median lap (a red-flag stoppage, or a very long stop),
  unless `stoppage = false` (`lap_fit.jl … keepslow`, #108). With recorded stops
  no lap is then dropped for its own size, so a car's largest incidents stay in
  for the big-loss component;
  green-flag wet laps are kept too with `keep_laps` (`lap_fit.jl … keepwet`, #116):
  laps with at least half the field on wet tyres where neither the lap nor the one
  before is neutralised (safety car, VSC or red flag, from the conditions table's
  `neutral` column; [`Diomedes.wet_green_laps`](@ref));
- pit in- and out-laps, either **recorded** (Ergast's pit stops, 2011 on) or
  **inferred** from the lap times ([`infer_pit_stops`](@ref)).

Inferred stops gave the same effects as recorded ones over 2011–2019, which makes
1996–2010 usable without recorded stops (#12).

## Model

```
y = γ[race] + δ[race]·(frac − mean frac) + driver + car-season + β₁[era]·s + β₂[era]·s²
    + η·lead + tyre_driver·s_d + tyre_car·s_m − (race mean) + noise
```

- `frac` is the lap's fraction of the race distance. The per-race slope δ
  (partially pooled) absorbs fuel burn and track evolution.
- `s` is stint age in tens of laps. With `tyres`, its curve (β₁, β₂) is shared
  within an era: the refuelling era (1994–2009) and since 2010.
- `lead = true` adds η, the effect of leading the race on the lap.
- `tyre_mgmt = true` adds driver and car-season slopes on stint age, centred per
  driver (`s_d`) and per car-season (`s_m`), as deviations from the era's curve.
- `starts = true` adds lap 1 as its own term ([`lap_effects`](@ref)): its time
  against the race's median lap 1, with the drivers' and cars' pace effects, a
  quadratic in the grid slot, and driver and car-season start effects. Pit-lane
  starts are left out. The term has its own pace + loss noise.
- `slopes` and `dev` add career slopes and in-season development, as in the race model.
- `age = true` adds the population age curve of the race model ([`AgeCurveBasis`](@ref)): a
  random walk over one-year bins of season age, with its constant and linear parts
  projected out (they can't be separated from the career slopes and car-seasons).
  τ_age ~ half-N(0, 0.2).
- `circuits = true` adds car-season slopes on standardised race covariates from
  [`circuit_table`](@ref): average lap speed (per layout, so a wet race doesn't read as a
  slow circuit), street score and race-window air temperature. The slopes are
  centred within each season, with a spread τ_cx ~ half-N(0, 0.5) per dimension.
- Noise is pace + loss, as in the race model. Traffic, mistakes and damage are
  incident losses.
- Terms from the race model (#108): `track = true` puts walls, mixed and wet races
  on logit π and log λ (as in #81); `dinc = true` adds per-driver incident
  proneness, centred; `big = true` makes a share ρ of incidents big losses of their
  own mean (as in #16), with the proneness then on that share; `rwalk = true`
  replaces the car-season effect and the development trend with a walk of each
  works' chassis form from race to race ([`RaceWalk`](@ref)), pooled across
  off-seasons with steps for changes of ownership and major rule changes;
  `sdrv = false` drops the per-driver start effects (barely identified).
  With `rwrel = true` (`lap_fit.jl … rwrel`, #116) the sampler draws the walk
  states relative to each car's drivers, x̃ = x + W·a, with W each driver's share
  of a state's laps: a shear with Jacobian 1, so the model is unchanged, and the
  drivers and walk mix much faster; `rwrels` also subtracts the career slopes,
  but moves the slow direction onto the age curve.
- Maximum pace and consistency (#113), through a [`LapContext`](@ref) built by
  `LapContext(d, laps; traffic, fpace, short)`:
  - `traffic`: shared effects of binned gaps from [`LapTraffic`](@ref): to the car
    ahead on track (dirty air), a lapped car ahead, blue flags, a car close behind
    on the same lap (defending), and leading by over 5 s (cruising);
  - `fpace`: the field's pace on each lap ([`field_pace`](@ref): the field's median lap,
    smoothed over neighbouring laps, beyond the race's mean and trend), with a slope per car-season around a
    shared β_fp ~ N(1, 0.5). With `short` it also moves the shortfall's logit π and
    log λ (κ_fp), but not the edge;
  - `short`: driver and car-season offsets on the small-loss part's logit π and
    log λ, which becomes the shortfall from each driver's peak. The driver and car
    effects are then on the mean pace, and the clean-lap edge sits below it by the
    expected shortfall from the race, driver and car offsets. The field pace
    shapes the losses but doesn't move the edge, which would make a very stiff
    direction (#113: the fit then diverged on nearly every iteration).
- Per-lap conditions (#116, 2021 on), through a [`LapConditions`](@ref) built from
  [`read_lap_conditions`](@ref) (the table of `scripts/conditions/fetch_conditions.py`:
  FastF1 for 2021–22, OpenF1 from 2023) and [`jolpica_driver_numbers`](@ref):
  - `cond`: offsets for each compound against the SOFT ([`COMPOUNDS`](@ref)), a stint
    slope per compound on top of the shared curve, track temperature against the
    race's mean (per 10 °C) and rain falling, on the mean pace. With `short` also
    wet tyres and rain on the shortfall's logit π and log λ, left out of the edge
    as the field pace is;
  - `wetdrv`: each driver's centred deviation on intermediate and wet-tyre laps.
    The car-season deviations (`wetdev`, or `wetwalk` pooled through a wet walk
    per works) are kept for reference: in both probes they weren't identified, with
    2023 cars of 30–50 wet laps from two mixed races coming out several % off;
  - `wetshr`: drivers' deviations as with `wetdrv`, plus car-season deviations for
    the car-seasons with at least 100 wet-tyre laps only, centred within season,
    spread ~ half-N(0, 0.5). A likelihood profile showed why the few-lap ones
    failed: towards a faster wet limit the losses absorb the difference, so with
    a few dozen wet laps the likelihood is nearly flat there (#116).
  - `wetall`: car-season deviations for every car-season with a wet lap, centred
    within season; `wetallg` centres them over all car-seasons. Alone, either lets
    the few-lap car-seasons take up a race's wetness;
  - `wetrace`: a wet-lap offset per race with wet laps, spread ~ half-N(0, 2),
    centred over those races. It takes up how wet each race was, so with
    `wetallg wetrace keepwet` the car-seasons' deviations stay small and their
    uncertainty grows as their wet laps fall (#116). Races
    run entirely on wet tyres stay at the prior, their offset not told apart from
    the race's mean lap.
  - `racedeg`: each race's own stint slope around the shared tyre curve,
    τ_rd ~ half-N(0, 1), on the stint age centred over all laps (#124). Track
    surface, temperature and Pirelli's nomination change how fast every compound
    degrades at a race, and a per-compound slope keyed to the C-number didn't
    separate them (the labels degrade alike once the race's level is out).
    `racedegc` puts each race's slope on the age centred within that race instead,
    so the slope doesn't trade off against the race's mean lap, and the chains mix
    better; it is the variant to use.
  - `tyreage`: the stint age starts at the tyre's true age from the timing data
    (OpenF1/FastF1 `tyre_age`, less the 1 lap a new set shows), so a used set
    starts older. Extras above 10 laps are treated as unknown: they came from
    stops the timing data missed.
  - `pitfix`: reconciles Jolpica's pit stops with the timing data's tyre stints
    ([`reconcile_pit_stops`](@ref), #151). A tyre change in the timing data adds a
    stop; a stop the timing data doesn't confirm is dropped under a safety car or
    red flag (mostly double records) and kept on green, with the timing age after
    it treated as unknown.
  - `agemin=k`: pools neighbouring driver-age bins, from the oldest down, until each
    has at least k distinct drivers, labelled by the lap-weighted mean age, for a
    lap model with its own age curve (the oldest ages can belong to one driver).
    The joint model doesn't use it: its lap part reads the race part's curve.
  - `agerw2`: the age curve as a second-order walk, τ_age ~ half-N(0, 0.05),
    kept for reference. On 2021–2026 alone the sampler went stiff: the data ask
    for year-to-year jumps that a smooth curve can't make.
- Driver and car-season effects are centred as in the race model. Every term is
  centred within its race, so γ is the race's mean lap.


## The joint model's lap part

In the [Joint race + lap model](@ref) the lap model is built as
`scripts/joint_setup.jl`'s `joint_lap_model` does: on 2021–2026 with recorded,
reconciled pit stops, `stoppage = false`, the wet green-flag laps kept, and the
options `slopes lead tyre_mgmt starts circuits track rwalk rwrel`, `sdrv = false`,
`traffic fpace short` and the conditions terms (`wetallg wetrace racedegc tyreage`).
Then:

- **Every lap** (`prepare_laps(…; alllaps = true)`, `lap_effects(…; alllaps = true)`,
  #128). The laps left out above, except lap 1, come in typed (`neutral`, `restart`,
  `inlap`, `outlap`, their neutralised versions, `stoppage`) and grouped:
  neutralised and restart laps share a shift per race and lap, the others one per
  race and type. Each takes its group's shift and, unless neutralised, the driver's and car's
  pace, with a pace + loss noise per type.
- **Suspensions out** (`suspension = Diomedes.SUSPENSION`, #170): an other lap over
  3 times the race's median clean lap holds a red-flag stoppage or a garage repair,
  and is left out.
- **Wet-switch pit laps apart** (`pit_switch`, #170): the in- and out-laps of stops
  between slicks and wet tyres form their own groups, per race and direction.
- **Centred group shifts** (`xcentred = true`, `xτ_sd = 20`, #172): the shifts are
  sampled as such, pooled by type with spread τ_x ~ half-N(0, 20).
- **The race model's incident process** (`incident = true`, with `big = false` and
  `dinc = false`): at most one incident per driver-race, its size in % of race
  time landing on one lap, in place of the lap model's own big losses and
  incident proneness (see [Incidents in the lap part](@ref)).
- **One pace per driver and race** (`driverrace = true`, #210): all of a driver's laps in a race
  see one pace, scattered around the driver's and car's level by a car race day (τ_cw) and a
  driver race day (τ_dr), with the chassis walk as a slow drift.
- **Losses by race** (`raceloss`, `racekappa`, #210): each race has its own share and size of
  shortfall, and its own slopes of both on the field pace, partially pooled.
- **One incident size** (`onesize`, #210): without it the routine size could slide to losses of
  about a second in most driver-races.
- **Traffic by circuit** (`LapContext(…; circuits)`, #125): the cost of the two closest dirty-air
  bins varies by circuit, partially pooled.
- **Terms given from outside** (`drv`, `sl_ext`, `fage_ext`, `dinc_ext`): the
  drivers' effects (shared ability plus lap deviation), career slopes, age curve
  (`age = true`, on the race part's one-year bins) and incident offsets come from
  the joint model.

## Long fits and warm starts

A lap fit takes hours to a day per chain on a Raspberry Pi 5. Fits are
checkpointed (see [Running long fits](@ref)). A larger fit can warm-start from a
smaller one: [`lap_warm_start`](@ref) maps the adapted step size and diagonal
metric across by parameter label, and [`lap_warm_sampler`](@ref) runs
AdvancedHMC's NUTS from there with a shorter adaptation. The joint fit starts its
lap part this way, from a lap fit's chains.

```julia
d = prepare_laps(fetch_laps(src, 2011:2019), fetch_results(src, 2011:2019); pits = :inferred)
chain = fit_laps(d; checkpoint = "output/laps_2011-2019_chain1", seed = 1000)
```

## Known issues

- **Refuelling (1994–2009):** the car lightens as fuel from its last stop burns
  off. A single stint curve shared across eras collapsed. The curves are now
  separate per era, and before 2010 the driver and car stint slopes mix tyre
  management with fuel strategy.
- **Adapted step sizes can vary between chains:** some chains adapt step sizes
  that put them at a deeper tree depth, several times slower. Resuming them at a
  fixed step size (`lap_fit.jl … step=<x>`) fixes this.
- **Conditions go mostly to the shortfall:** the field pace moves the edge only
  weakly, and wet and mixed laps are read mostly as shortfall rather than a slower
  limit, with or without the conditions terms (#113, #116).
- **Driver and car levels mix slowly** along the ridge between a dominant driver
  and their car; `rwrel` removes most of this (#116).
- **Step tuning after warm-up can overshoot:** with `racedeg`, the step size tuned
  after warm-up gave deeper trees than the warm-up's own. `notune` keeps the
  warm-up's step.
