# WRC data and limitations

## Stage times

WRC special stages are "races": every competitor on a stage is timed, so there
are no lapped cars. Classes share stages: 1,749 of the 1,753 stages fitted
(2018–2026, 111 rallies) have both Rally1 and Rally2 cars. Cars are grouped by
manufacturer × tier × season, because the entrant teams are too many to use as
levels ([#10](https://github.com/aleccrowell/diomedes/issues/10)). Stage
results are much noisier than F1 races ([#10](https://github.com/aleccrowell/diomedes/issues/10)).

Two kinds of stage time are left out ([#82](https://github.com/aleccrowell/diomedes/issues/82)):
- **Times the organisers assigned**, not driven: about 8% of completed times.
  A crew that misses a stage, or is stopped by a red flag or a blocked road, is
  given a notional or assessed time. These measure no driving.
- **Super specials:** short spectator stages of about 2.5 km, often run
  head-to-head.

## One id per driver

The timing API gave every driver a new id for 2026, and a few have several in
earlier seasons. Drivers are matched across ids by name and country, and by hand
for nicknames and short names, in a reference table
(`reference/wrc/driver_ids.csv`,
[#201](https://github.com/aleccrowell/diomedes/issues/201)). Before that, everyone
who returned in 2026 counted as two drivers, and nothing tied 2026 to earlier
seasons.

## Surfaces and road position

Each stage's surface comes from a reference table
(`reference/wrc/surfaces.csv`), built from Wikipedia's season articles. Rally
Catalunya 2018 and 2019 mixed gravel and tarmac, and have a surface per stage
(`stage_surfaces.csv`). Monte Carlo counts as tarmac with winter conditions.
`reference/wrc/README.md` lists the sources and the few disagreements with the
timing API's own surface field.

Each crew's road position is its place in that day's start list, from the
timing data. 98.9% of driven times have one; the rest are treated as the
middle of the stage's order.

## What the model leaves out

- **No weather, age or career terms.** The model has surface, road-position and
  stage-length terms, but no weather, age curve or career slopes. Drivers'
  birth dates are in `reference/wrc/birth_dates.csv` for the drivers who have
  most stage times, but the model doesn't use them.
- **Drivers are relative to a mostly amateur field**
  ([#28](https://github.com/aleccrowell/diomedes/issues/28)).
- **Slips and incidents are told apart by size, not cause.** The model splits
  time losses into ordinary ones (routine slips, part of typical pace) and big
  ones (incidents) by their size alone. A long slow section counts as a slip,
  and a small off as either. The timing data say nothing about what happened
  ([#190](https://github.com/aleccrowell/diomedes/issues/190)).
- **Road position is the same curve at every rally on a surface.** The model
  doesn't know how much loose gravel or fresh snow a stage had, or the weather
  between cars, so a rally whose road changed unusually is averaged with the
  rest ([#182](https://github.com/aleccrowell/diomedes/issues/182)).
- **2018–2026 only.** The timing API starts in 2018; earlier sources would need
  scraping or permission ([#82](https://github.com/aleccrowell/diomedes/issues/82)).
