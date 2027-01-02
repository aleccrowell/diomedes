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

This is for races before 1996. From then every car's laps are known, so a lapped car's pace
over its own laps gives its gap exactly ([#210](https://github.com/aleccrowell/diomedes/issues/210)).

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

## Race times from laps

Official times are wrong in places (Malaysia 2009's winner has 1:10:52 for a race of 55:31), and
include penalties added after the race, which aren't pace. From 1996 the race part therefore takes
each car's time as the sum of its laps, on a clock that stops during red flags
([#210](https://github.com/aleccrowell/diomedes/issues/210)). Before 1996, seven races have a time
corrected where F1DB and Wikipedia agree against Jolpica, listed with both values in
[`reference/f1/`](https://github.com/aleccrowell/diomedes/tree/master/reference/f1).

Two more kinds of row are treated as what they were:

- **A car shared by several drivers** in the 1950s is one result, with the mean of its drivers'
  abilities, not one result each.
- **A car that had stopped before the flag** but is classified some laps down is a
  retirement, not a slow finisher.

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
Each stoppage's length is taken off every car's clock from the lap in which that car went
through it, for finishers and retirements alike.

In the lap part, a lap is neutralised if a safety car, VSC or red flag was out while that
car was on it, by the clock. The lap that holds the stoppage is left out: any lap outside
green-flag running that takes over 3 times the race's median clean lap. Laps
under a safety car or VSC stay well below that
([#170](https://github.com/aleccrowell/diomedes/issues/170)).

## The Indianapolis 500

The Indy 500 counted towards the championship from 1950 to 1960, but its field
mostly raced only there. It is excluded by default ([#19](https://github.com/aleccrowell/diomedes/issues/19)).

## Priors in the data's own units

Weakly informative priors for quantities in % are scaled by the dataset's gap
scale ``s``: the median absolute deviation of results from their race median
([#30](https://github.com/aleccrowell/diomedes/issues/30)), so the same model can
be fitted to data on another scale without rewriting its priors. In the joint model the
shared terms' priors (the spread of the abilities, the age curve and the career
slopes) use the race data's ``s``.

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
Laps missing from OpenF1 are placed from Jolpica's times, and cars that started from the pit
lane, from F1DB, don't count as grid starts.
