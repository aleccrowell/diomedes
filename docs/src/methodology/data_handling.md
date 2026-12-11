# Data handling

## Outcome: % gap to the winner

The race-time outcome is the percentage gap to the winner on a log scale,

```math
y = 100 \log\frac{T}{T_\text{winner}} ,
```

so effects add across drivers and cars and read as "% of race time". The
z-scored outcome of the original model, by contrast, depends on how spread out
each field was. The lap part's outcome is the same log ratio for each lap, against
the race's median clean lap (see [The lap-time model](@ref)).

## Lapped cars are interval-censored, not dropped

In F1, only lead-lap finishers have a race time: the original model, using
times alone, dropped the slower half of most fields. Lapped cars still carry
information. A car that completed ``l`` of the winner's ``L`` laps crossed the
line after the winner but less than one of its own laps later. At constant pace
its full-distance gap therefore lies in

```math
y \in \Bigl[\,100\log\tfrac{L}{l},\; 100\log\tfrac{L}{l-1}\Bigr) ,
```

and enters the likelihood as the probability of that interval. The intervals
widen for cars further behind:

```@raw html
<div id="fig-lapped-intervals" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-lapped-intervals", {
  data: { sequence: { start: 1, stop: 6, as: "k" } },
  params: [{ name: "laps", value: 60, bind: { input: "range", min: 20, max: 80, step: 1, name: "race length L (laps) " } }],
  transform: [
    { calculate: "laps - datum.k", as: "l" },
    { calculate: "100 * log(laps / datum.l)", as: "lo" },
    { calculate: "100 * log(laps / (datum.l - 1))", as: "hi" },
    { calculate: "datum.k + (datum.k == 1 ? ' lap down' : ' laps down') + ' (' + datum.l + ' of ' + laps + ' laps)'", as: "label" }
  ],
  width: "container", height: { step: 26 },
  encoding: {
    y: { field: "label", type: "nominal", sort: { field: "k" }, title: null, axis: { labelLimit: 220 } },
    tooltip: [{ field: "label", title: "Car" }, { field: "lo", title: "Gap from (%)", format: ".2f" },
              { field: "hi", title: "Gap to (%)", format: ".2f" }]
  },
  layer: [
    { mark: { type: "bar", height: 14, opacity: 0.6, color: "#4c78a8" },
      encoding: { x: { field: "lo", type: "quantitative", title: "Possible gap to the winner over the full distance (% of race time)", scale: { zero: true } },
                  x2: { field: "hi" } } },
    { mark: { type: "tick", thickness: 2, color: "#4c78a8" }, encoding: { x: { field: "lo", type: "quantitative" } } }
  ]
});
</script>
```

Lapped cars make up about half of the classified results, so dropping them
would discard the slower half of most fields ([#19](https://github.com/aleccrowell/diomedes/issues/19)). They are
identified by their status ("+2 Laps"), not their position: an early version
counted retirements with numeric positions as lapped ([#19](https://github.com/aleccrowell/diomedes/issues/19)).

## Retirements as partial gaps

A retired car has no finishing time. From 1996, when lap times start, the race
part adds each retirement as a partial gap: the car's gap measured from the lap
times 3 laps before it stopped, calibrated within the race to a full-distance
scale ([`partial_gaps`](@ref), [`with_partial_rows`](@ref);
[#13](https://github.com/aleccrowell/diomedes/issues/13)). Before 1996 retirements
are dropped. Cars that were running slowly before they stopped are then in the
data rather than missing from it. The lap part needs no such step: a retired car's
laps up to its retirement are in the lap data.

## Jolpica data, 1950–2026

Both parts use the Jolpica API, Ergast's successor, which continues the same
tables past 2019 ([#55](https://github.com/aleccrowell/diomedes/issues/55)). Over 1950–2019 it matches the Ergast dump: the same
drivers, cars and races, with a handful of rows that differ (mostly
disqualifications Jolpica codes and the dump doesn't), and lap times that differ
on a few dozen single laps. Jolpica also has a few stray timings, each after a gap
in a car's laps and with no running position (Vettel, Australia 2014: laps 1–3,
retired, then a lap 26). Each would make its car's laps unusable, so they are
dropped: a car keeps its laps up to its first gap.

From 2023 Jolpica records a lapped car's own elapsed time. From that and its laps,
the car's pace over the full distance gives an exact gap, not an interval. The
race part ends in 2020, so it doesn't use these.

## Two periods, no race counted twice

A finishing gap is the sum of a driver's laps, so a race can't be in both parts.
The race part takes the race results of 1950–2020 and the lap part every lap of
2021–2026. The split falls where the per-lap conditions data starts. Drivers who
raced on both sides of it link the two periods
([#128](https://github.com/aleccrowell/diomedes/issues/128); see
[Joint race + lap model](@ref)).

## Red-flag suspensions

Since 2005, a red-flagged race resumes and its official time includes the
stoppage: Canada 2011's winner took about four hours, half of it the suspension
([#17](https://github.com/aleccrowell/diomedes/issues/17)). In the race part,
suspensions are detected from lap times, per car: every car carries the stoppage
in exactly one lap. Over 2005–2019 this flagged exactly the races red-flagged and
resumed, and each detected duration matched the excess in the official time to
within a minute or two ([#17](https://github.com/aleccrowell/diomedes/issues/17)).
Times are then racing times: official time minus suspension.

In the lap part, the lap that holds the stoppage is left out: any lap outside
green-flag running that takes over 3 times the race's median clean lap. Laps
under a safety car or VSC stay well below that
([#170](https://github.com/aleccrowell/diomedes/issues/170)).

## The Indianapolis 500

The Indy 500 counted towards the championship from 1950 to 1960, but its field
mostly raced only there. It is excluded by default ([#19](https://github.com/aleccrowell/diomedes/issues/19)).

## Priors in the data's own units

Weakly informative priors for quantities in % are scaled by the dataset's gap
scale ``s``: the median absolute deviation of results from their race median.
Rally stages are several times more spread out than F1 races
([#31](https://github.com/aleccrowell/diomedes/issues/31)), and priors written in
F1 units left WRC posteriors deep in the prior tails
([#30](https://github.com/aleccrowell/diomedes/issues/30)). In the joint model the
shared terms' priors (the spread of the abilities, the age curve and the career
slopes) use the race data's ``s``.

## Rallying

WRC special stages are "races": every competitor on a stage is timed, so there
are no lapped cars. Classes share stages: 1,708 of the 1,712 stages fitted
(2018–2026, 108 rallies) have both Rally1 and Rally2 cars. Cars are grouped by
manufacturer × tier × season, because the entrant teams are too many to use as
levels ([#10](https://github.com/aleccrowell/diomedes/issues/10)). Stage
results are much noisier than F1 races ([#10](https://github.com/aleccrowell/diomedes/issues/10)).
The WRC model is fitted on its own, not in the joint model.

Two kinds of stage time are left out ([#82](https://github.com/aleccrowell/diomedes/issues/82)):
- **Times the organisers assigned**, not driven: about 8% of completed times.
  A crew that misses a stage, or is stopped by a red flag or a blocked road, is
  given a notional or assessed time. These measure no driving.
- **Super specials:** short spectator stages of about 2.5 km, often run
  head-to-head.

Each stage's surface comes from a reference table
(`reference/wrc/surfaces.csv`, from Wikipedia's season articles, with per-stage
surfaces for the two rallies that mixed gravel and tarmac). Each crew's road
position comes from the day's start list in the timing data.

## Lap times

Lap times (1996–) and pit stops (2011–) come from Jolpica, like the results. They
give the race part its partial gaps for retirements (1996–2020) and the lap part
its laps (2021–2026). The lap part uses Jolpica's recorded pit stops, reconciled
with the tyre changes in the timing data ([`reconcile_pit_stops`](@ref),
[#151](https://github.com/aleccrowell/diomedes/issues/151)). For seasons before
2011, pit stops can be inferred from lap times ([`infer_pit_stops`](@ref),
[#12](https://github.com/aleccrowell/diomedes/issues/12)).

Per-lap conditions (tyre compound, track temperature, rain) come from the F1
timing data, through `scripts/conditions/fetch_conditions.py` ([`read_lap_conditions`](@ref)):
FastF1's live-timing mirror for 2021–22 and OpenF1 from 2023. Earlier seasons
aren't available: the official archive needs an account, which is why the lap part
starts in 2021. They join the Jolpica laps by car number
([`jolpica_driver_numbers`](@ref)); almost every lap matches, with lap times that
agree to within half a second ([#116](https://github.com/aleccrowell/diomedes/issues/116)).
