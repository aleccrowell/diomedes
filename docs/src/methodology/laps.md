# The lap-time model

The race part gets one number per driver per race. Lap times give about 50, and
from 2021 the timing data adds each lap's tyre compound, track temperature and
rain. The joint model's lap part is the lap-time model
([#12](https://github.com/aleccrowell/diomedes/issues/12)) on every lap of
2021–2026. On clean green-flag laps it fits

```math
y = 100\log\frac{t}{\text{median clean lap}} = \gamma_r + \delta_r\,(f - \bar f_r) + a_d + b_m + \beta_1 s + \beta_2 s^2 - (\text{race mean}) + \varepsilon + L ,
```

with ``f`` the lap's fraction of the race distance (fuel burn, track
evolution), ``s`` the tyres' stint age, and pace + loss noise as in the race
part. Here ``a_d`` is the driver's shared ability on the lap part's own pace scale, plus their
lap deviation if they also raced before 2021 (see [Joint race + lap model](@ref)). On top of this
([#108](https://github.com/aleccrowell/diomedes/issues/108),
[#113](https://github.com/aleccrowell/diomedes/issues/113),
[#116](https://github.com/aleccrowell/diomedes/issues/116),
[#124](https://github.com/aleccrowell/diomedes/issues/124),
[#210](https://github.com/aleccrowell/diomedes/issues/210)):

- **one pace per driver and race**: a driver's and a car's scatter from race day to
  race day around their level (see [One pace per driver and race](@ref));
- **peak pace and shortfall** ([#113](https://github.com/aleccrowell/diomedes/issues/113)): the
  small-loss part of the noise becomes each driver's shortfall from their peak.
  Its probability and size vary by race and get driver and car-season offsets, so a driver has a
  peak (the clean-lap edge), a frequency and a size of falling short, and a mean
  pace (peak plus expected shortfall). The driver and car effects are sampled on
  the mean pace, which the data pins tightly, and the peak is derived from it;
- **traffic**: shared effects of the gap to the car ahead on track (dirty air),
  of lapped cars ahead and blue flags, of a car close behind on the same lap
  (defending), and of leading by over 5 s (cruising), from cumulative lap times. The
  cost of running within 0.5 s and within 1 s of the car ahead varies by circuit
  ([#125](https://github.com/aleccrowell/diomedes/issues/125));
- **track conditions** ([#116](https://github.com/aleccrowell/diomedes/issues/116),
  [#124](https://github.com/aleccrowell/diomedes/issues/124)), from the F1 timing data:
  the tyre compound, track temperature and rain on each lap; drivers', car-seasons'
  and races' offsets on wet tyres; a stint slope for each race; and each stint's
  true tyre age, with pit stops reconciled against the timing data's tyre changes
  ([#151](https://github.com/aleccrowell/diomedes/issues/151));
- **field pace**: the field's median lap, smoothed over neighbouring laps, beyond
  the race's mean and trend, with a slope per car-season, for conditions that
  change within a race (a drying track, rain arriving). It also moves the
  shortfall's probability and size, but not the edge;
- **a walk of each team's chassis form from race to race**
  ([#108](https://github.com/aleccrowell/diomedes/issues/108)), which replaces a
  fixed car-season effect and an in-season trend, sampled relative to the car's
  drivers (see [The question and what is identifiable](@ref));
- walls, mixed and wet races on the shortfall's probability and size, as in the
  race part;
- a stint-age curve, with driver and car-season deviations from it (tyre
  management), on stint age centred per driver and per car-season;
- an effect of leading the race on the lap (clean air against managing a lead;
  the two can't be told apart);
- lap 1 as its own term: its time against the race's median lap 1, with the
  drivers' and cars' pace effects, a curve in the grid slot, and car-season start
  effects, with its own noise. Per-driver start effects are off, because they
  were barely identified;
- car-season slopes on three circuit dimensions, centred within each season:
  average lap speed, street score and race-time air temperature
  ([#14](https://github.com/aleccrowell/diomedes/issues/14)). The covariates come
  from hand-checked circuit tables, with sources, in `reference/circuits/`.

Shared with the race part, and so measured over 1950–2026:

- the drivers' abilities;
- the population age curve. Six seasons of laps can't identify it on their own
  (each driver covers at most six ages, and the career slopes take any steady
  change), but the race part's seventy-one seasons can;
- a career slope per driver;
- the drivers' incident offsets, with the race part's incident process in place of
  the lap model's own big losses and incident proneness (see
  [Incidents in the lap part](@ref)).

## Every lap, not only clean ones

The lap model on its own fits clean green-flag laps. In the joint model the lap
part uses every lap (`alllaps`,
[#128](https://github.com/aleccrowell/diomedes/issues/128)), so its driver and car
effects are a share of total time, as the race part's are:

- **Clean green-flag laps** carry all the terms above.
- **Lap 1** enters the start term.
- **The other laps**: safety-car, VSC and red-flag laps, restart laps, pit in- and
  out-laps. Each takes a shift for its group and, unless the lap was neutralised, the
  driver's and car's pace in that race, with its own pace + loss noise for each lap type. Neutralised
  and restart laps share a shift per race and lap; the others one per race and
  type. The shifts are pooled by type and sampled centred
  ([#172](https://github.com/aleccrowell/diomedes/issues/172)).
- **Stops between slick and wet tyres** have their in- and out-laps grouped apart,
  by direction of the switch: in a changing-weather race they differ from the
  slick-to-slick stops by several % of a lap
  ([#170](https://github.com/aleccrowell/diomedes/issues/170)).
- **Red-flag suspensions are left out**: a lap outside green-flag running over 3
  times the race's median clean lap holds a stoppage or a garage repair, not
  racing ([#170](https://github.com/aleccrowell/diomedes/issues/170)).

No lap is dropped for its own size otherwise: a per-car cut on slow laps would
also drop a car's largest incidents
([#108](https://github.com/aleccrowell/diomedes/issues/108)). Traffic, blue flags,
mistakes and damage stay in: the traffic terms, the shortfall and the incident
losses take them. The export's `manifest.json` counts the laps left out, by
reason.

## What it measures

Pace under race conditions, plus the start. It separates a driver's peak from how
often and how far they fall short of it
([#113](https://github.com/aleccrowell/diomedes/issues/113)). Pit-stop timing and
strategy enter only through the pit laps' own shifts, and a driver well ahead who
lifts and coasts reads as falling short of their peak.

The race part measures results, from one observation per driver per race. The lap
part has about 50 times more observations per race, which constrains the split
between car and driver, and in-season development, more tightly within its
seasons. For drivers who raced before and after 2021, the lap deviation says how far the two
disagree. A deviation can mean the driver changed beyond what the age curve and
their career slope allow, or that the two kinds of data weigh their strengths
differently: neither part is the reference for the other.
