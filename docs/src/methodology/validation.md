# Checks against known answers

A model can fit its data well and still split credit wrongly between driver and
car. These checks don't rest on the model's own output
([#120](https://github.com/aleccrowell/diomedes/issues/120)).

## Simulation recovery

`scripts/sim_recovery.jl` fits the race model, the joint model's race part, to
synthetic results whose driver, car and career-slope effects are known, and
checks they come back.
- **Grid:** a few seasons of teams of two drivers, with turnover: each season the
  oldest drivers retire, rookies join and some pairs swap teams.
- **Planted:** a dominant car from mid-way through; a star driver who joins it
  that season, so the two then share every result; and a rookie who improves fast
  with age.
- **Noise:** pace + loss as the model assumes.

What it found ([#143](https://github.com/aleccrowell/diomedes/pull/143),
[#145](https://github.com/aleccrowell/diomedes/pull/145)):

- **Driver and car effects come back well,** with 90 % intervals that mostly cover
  the truth.
- **A dominant car passes a little of its advantage to its star.** Without walks,
  the star came out slightly too fast and the car slightly too slow in every
  dominant season, more than shrinkage alone would explain. With car form generated
  as walks, as the race part models it, the error was much smaller.
- **Career slopes are shrunk towards zero,** so a fast improver is understated.
- **Sampling** is slow along the split of a car's form between its per-season
  residual and its chassis walk, as on the real data. A reparametrisation that
  helped on the synthetic data didn't on the real data, so the test bed misses
  some of what makes the real posterior slow
  ([#142](https://github.com/aleccrowell/diomedes/issues/142)).

The data are generated from the model's own assumptions, which is the best case.

## Known answers for the joint model

`scripts/joint_sim.jl` does the same for the joint model
([#210](https://github.com/aleccrowell/diomedes/issues/210)): the race part on 2010–2020 and the lap part
on 2021, with the real calendar, tyres, traffic and entries. Every pace, effect and loss is
drawn from the model, at the levels and spreads the published fit found. Two data sets, two chains of
300 draws on each. Of the true values, a 90 % interval should hold about 90 %:

| | Values | Data set 1 | Data set 2 |
|---|---|---|---|
| Drivers, race part | 68 | 96 % | 88 % |
| Drivers, lap part | 21 | 100 % | 90 % |
| Each driver's pace in each race | 407 | 91 % | 90 % |
| Cars' drift, lap part | 210 | 95 % | 87 % |
| Cars, race part | 119 | 87 % | 92 % |
| Traffic cost by circuit | 40 | 95 % | 95 % |
| Each race's share of laps with a loss | 21 | 76 % | 86 % |
| How that share moves with the field's pace | 21 | 76 % | 67 % |

- **Drivers and cars come back well.**
- **The per-race loss terms don't:** their intervals are too narrow. They aren't published.
- **It is a small test:** one season of laps and ten teams, against six seasons in the real fit, and short
  chains, in which the speed of the cars' drift hadn't fully converged.
- **It can't find a wrong model,** only a wrong fit of the right one.

## The constructors' championship

`scripts/external_check.jl` compares each car-season's effect with its final
position in the constructors' championship, a result the model isn't fitted to
([#141](https://github.com/aleccrowell/diomedes/pull/141)): the per-season Spearman
correlation over the cars in both. Points also reward reliability, strategy and
the drivers, so the agreement can't be perfect. The check hasn't yet been run on
the joint fit's car-seasons.
