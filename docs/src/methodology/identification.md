# The question and what is identifiable

## Crossed effects

A result depends on the driver, the car and the day. With one result per
driver per race, the race-time models write the expected result of driver ``d``
in car-season ``m`` at race ``r`` as

```math
\mu_{i} = \gamma_r + \kappa_{s(r)}\, a_d + b_m - \overline{\bigl(\kappa_{s(r)} a + b\bigr)}_r ,
```

where ``\gamma_r`` is the race's level, ``a_d`` the driver effect, ``b_m`` the
car-season effect, ``\kappa_s`` a per-season pace scale, and the last term is
the mean of the driver and car parts over the race's entrants. Driver effects
are in average-season units (κ = 1); car effects, which never leave their
season, are in that season's units. Driver and car effects are *crossed*, not nested: a driver drives
several cars over a career and each car has two (or more) drivers. Team-mates
separate a driver from their car, and moves between teams link cars.

The published model has two such parts: this race model on 1950–2020 and the
lap model on 2021–2026 (see [The lap-time model](@ref)). A driver's ability
``a_d`` is the same in both. In the lap part a driver who also raced before 2021
has ``\kappa_L a_d + \delta_d``, with a pace scale ``\kappa_L`` for the whole lap part and
a lap deviation ``\delta_d`` (see
[Joint race + lap model](@ref)).

## What the data can and can't tell apart

Each constraint below removes a direction the likelihood can't see. Without
them the posterior has ridges that the sampler wanders along, and the raw
effects are meaningless even when predictions are fine.

- **Drivers sum to zero.** Adding ``c`` to every driver and subtracting it from
  every car leaves every prediction unchanged. Driver effects are therefore
  relative to the average driver in the data.
- **Cars sum to zero within each season.** With race intercepts, shifting all
  of one season's cars by ``c`` and all of that season's races by ``-c`` changes
  nothing. Only differences between cars in the same season are identified, and
  **car effects can't be compared across seasons**. Drivers *can*: a driver who
  raced in 1985 and 1995 links the two seasons.
- **Race intercepts are field-centred**, so ``\gamma_r`` is the expected gap of
  the race's average entrant, not of an arbitrary reference car.
- **Age, period and cohort.** A driver's age is the year minus their birth year.
  A linear age effect ``\beta\cdot\text{age} = \beta\cdot\text{year} -
  \beta\cdot\text{birth year}`` is absorbed by the race intercepts (year) and the
  driver effects (birth year). Only the *curvature* of a population age curve is
  identified: whether drivers peak and decline, not at what age they peak
  ([#22](https://github.com/aleccrowell/diomedes/issues/22)). For the same reason, per-driver career slopes are centred across
  drivers. They show how a driver's trajectory differed from the average
  driver's, not whether drivers improve with age ([#24](https://github.com/aleccrowell/diomedes/issues/24)).
- **In-season development** trends are centred within each season. An
  improvement shared by the whole field is absorbed by the race intercepts
  ([#27](https://github.com/aleccrowell/diomedes/issues/27)).
- **Circuit slopes** are centred the same way, and each car-season's circuit
  covariates are also centred over its own races. A slope then only describes
  how a car's form changed between circuits, never its overall level, and a car
  that raced one kind of circuit has no slope at all ([#81](https://github.com/aleccrowell/diomedes/issues/81)).
- **Chassis and engine walks** are centred within each season, like the car
  effects. Chassis and engine separate only where they cross: customer engines,
  a works changing engine supplier, and 1960s chassis that ran several engines.
  Where an engine had one user for a stretch, the split rests on the walks'
  priors. Engine levels mix in their customers' pace: Ferrari's engine walk sits
  slightly slow throughout, likely because its customers were slow teams
  ([#95](https://github.com/aleccrowell/diomedes/issues/95)).
- **The works-team term** is identified by works teams against customers of the
  same engine in the same seasons. Where a works team also had the best chassis,
  the walks and the term share the credit, which is one reason its interval is
  wide ([#100](https://github.com/aleccrowell/diomedes/issues/100)).
- **Driver incident proneness** is centred across drivers, so the season and
  track terms keep describing the average driver. It's identified from which
  drivers' results fall in the loss tail, in either part. A driver with few
  results shrinks towards the average ([#101](https://github.com/aleccrowell/diomedes/issues/101)).

## What the joint model adds

- **One ability across 2020/2021.** The race part and the lap part share no race,
  no car and no race level. What links them is the drivers who appear in both,
  and the shared age curve, career slopes and incident offsets. Abilities before
  and after the boundary are comparable through those drivers only.
- **The lap part's pace scale** ``\kappa_L`` is measured by how spread out the drivers of
  both parts are on laps against their abilities before 2021. That rests on 21 drivers, so its
  interval is wide, and every driver who raced only from 2021 shares it: if it is off,
  their abilities stretch or shrink together.
- **Generations.** Adding the same amount per year to every driver's ability, and taking it out
  of the career slopes, changes no prediction. The prior makes every generation equally
  good on average; [If generations differ](@ref) shows how the ranking moves otherwise.
- **The lap deviations** are identified only for drivers who raced before and after 2021: the lap
  part's data against the race part's. They are shrunk towards zero by a learned
  spread ``\tau_l``, so a driver with few laps or few race results keeps a small
  deviation with a wide interval. Without them, a driver's ability would be a
  compromise between the two parts, weighted by how much data each has.
- **Car effects stay in their part.** Race-part car-seasons are centred within
  each season, as above. Lap-part cars are a chassis walk from race to race,
  centred within each race. Neither can be compared across the boundary, or across
  seasons.
- **One age centre.** Career slopes are measured from each driver's mean age over
  both parts, weighted by races, so a slope means the same in both
  ([#128](https://github.com/aleccrowell/diomedes/issues/128)).

## Measuring convergence on what is identified

The constraints leave directions that only the prior sees, such as the mean of
the standardised driver effects. Those mix slowly and make the raw R-hat and
ESS look alarming even when every identified quantity has converged
([#25](https://github.com/aleccrowell/diomedes/issues/25)).

Sampling directly in sum-to-zero (Helmert) coordinates left the posterior
unchanged but made sampling worse ([#25](https://github.com/aleccrowell/diomedes/issues/25)). Instead, convergence is reported
on the identified quantities ([`identified_convergence`](@ref)): centred
effects, per-race incident rates and pace scales, and scalars ([#26](https://github.com/aleccrowell/diomedes/issues/26)).
The published fit's convergence, by group, is on the
[Joint race + lap model](@ref) page.

## Centred and non-centred parametrisation

Most F1 drivers and every car-season have many results, so their effects are
well determined by the data. Non-centred effects ``a = \sigma z`` then tie
``\sigma`` to every ``z``, creating a funnel.

- **Cars:** with the pace scale, non-centred cars had a ridge between ``\kappa``
  and the car spread, and needed many more leapfrog steps per draw. Centred cars
  removed the ridge ([#20](https://github.com/aleccrowell/diomedes/issues/20)).
- **Drivers:** non-centred drivers mixed the driver spread poorly, and centring
  fixed it ([#28](https://github.com/aleccrowell/diomedes/issues/28)). The joint
  model's shared abilities are centred too: non-centred, its first trial runs
  diverged on every iteration. The spread ``\sigma_a`` is pinned by every driver,
  so the drivers with few results don't make a funnel the other way
  ([#128](https://github.com/aleccrowell/diomedes/issues/128)).

## Ridges between a team's drivers and its car

Centring removes the directions no data can see, but some directions are seen only
weakly. In the lap model over 2021–2026, the slowest directions in the posterior were
driver–team clusters: Norris and Piastri against McLaren's race walk, Verstappen and
Pérez against Red Bull's. The data fix each car's form plus its drivers' levels, and
the split rests on few links (team moves, team-mates).

To find such directions, take each chain's posterior means, standardised by each
quantity's posterior sd, and run an SVD of their differences between chains. The
leading vectors name the quantities the chains disagree on together
([#116](https://github.com/aleccrowell/diomedes/issues/116)).

The fix was to sample along the ridge rather than across it. `rwrel` samples each
walk state relative to its drivers, ``\tilde x = x + W a``, with ``W`` each
driver's share of the state's laps. This shear has Jacobian 1, so the model is
unchanged, and moving a team's drivers no longer drags its states with them. The
joint model's lap part uses it. Adding the career slopes to the shear (`rwrels`)
moved the slow direction onto the age curve instead, so it isn't used.

## Effects that rest on a few races

Effects measured on a small part of the data, such as wet-weather skill (a few
races a season), can go wrong in three ways the well-measured effects don't
([#116](https://github.com/aleccrowell/diomedes/issues/116)):

- **They absorb what the races have in common.** Wet races differ a lot from one
  another. Without a term for that, a car-season with wet laps from one or two
  races took those races' severity, and came out several % slow against a raw
  same-lap comparison with its rivals. Give such an effect a per-race term,
  partially pooled, so units are compared within a race.
- **Losses absorb weak signals.** In a pace + loss model a slower lap can be read as
  a slower limit or as a loss. A likelihood profile along a car's wet effect showed
  that with a few dozen wet laps the losses take up a faster wet limit and the
  likelihood is nearly flat. Before trusting such an effect, profile the likelihood
  along it, and check that its posterior widens as its data shrink.
- **Centring a subset forces counterweights.** If only some units have the effect,
  centring within season makes the rest of the season's units balance one outlier.
  Centring over all units instead lets anything shared, such as a race's
  severity, load onto them. Choose the centring together with the terms that take up
  the shared part, and test it: the `wetallg` test checks that shifting every unit
  by a constant leaves the likelihood unchanged.

The lap part's wet-skill terms follow all three: per-race wet offsets (`wetrace`),
car-season effects for every car-season shrunk by a shared spread and centred
globally (`wetallg`), and a check that few-lap effects stay near zero with wide
intervals.
