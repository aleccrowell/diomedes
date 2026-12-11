# Limitations

- **The race part ends in 2020.** Results since 2021 come from six seasons of laps,
  not from race results. The lap part measures pace under race conditions, which
  leaves out much of what decides a result: strategy, the timing of stops, and
  retirements.
- **Two periods meet at one boundary.** The race part and the lap part share no
  race, car or race level. A driver's ability links them only through the drivers
  in both (21 in the published fit) and the shared age curve, career slopes and
  incident offsets. A driver who raced only from 2021 is placed against the earlier
  field through team-mates and rivals who raced before as well.
- **The lap deviations rest on few drivers.** Their spread is learned from the
  drivers who raced before and after 2021, several of them late in long careers. A driver with little
  data in one part keeps a deviation near zero, so their ability leans on the
  other part.
- **Car effects can't be compared across 2020/2021,** or across seasons. Race-part
  car-seasons are relative to their season's field; lap-part cars are a chassis
  walk relative to each race's field. They can't say whether the 2004 Ferrari was
  faster than the 2023 Red Bull, only how far each was ahead of its own field.
- **Comparing eras rests on long chains of links.** Driver abilities are
  comparable across decades only through team-mates and shared fields, and through
  the model's assumptions about how pace spread (κ) and incidents changed
  ([#20](https://github.com/aleccrowell/diomedes/issues/20)).
- **Separating a driver from their car** relies on team-mates and team changes.
  It is weakest for drivers who spent their careers with one team.
- **A dominant car can pass some of its advantage to its star driver.** In
  simulations of the race part the error was small, but it was there in every
  dominant season ([#143](https://github.com/aleccrowell/diomedes/pull/143),
  [#145](https://github.com/aleccrowell/diomedes/pull/145); see
  [Checks against known answers](@ref)).
- **Career slopes are conservative.** In simulations they are shrunk towards zero,
  so a fast improver is likely understated
  ([#143](https://github.com/aleccrowell/diomedes/pull/143)).
- **The age curve's peak isn't identified,** only its shape; career slopes are
  relative to the average driver ([#22](https://github.com/aleccrowell/diomedes/issues/22), [#24](https://github.com/aleccrowell/diomedes/issues/24)).
- **Pace noise against routine losses** (σ against π, λ) is weakly identified
  ([#32](https://github.com/aleccrowell/diomedes/issues/32)). The effects don't
  depend on it, but those parameters shouldn't be read as precise.
- **The joint model hasn't been scored out of sample.** Its race part's terms were
  each chosen by out-of-sample fit on the race model alone (see
  [Models overview](@ref)); the joint model as a whole hasn't been compared that way.
- **In-season development is linear in the race part,** one trend per car-season
  ([#14](https://github.com/aleccrowell/diomedes/issues/14)). The lap part has a walk
  of each team's chassis form from race to race instead
  ([#108](https://github.com/aleccrowell/diomedes/issues/108)).
- **Car × circuit effects are three linear slopes** (speed, roughness or street
  score, temperature). Other circuit traits, such as altitude, kerbs or the need for
  traction out of slow corners, are not modelled. Before 1979 the race-time
  temperatures come from a reanalysis with no satellite data, and many start
  times before 1996 are assumed from the circuit's or era's usual time
  ([#81](https://github.com/aleccrowell/diomedes/issues/81)).
- **Chassis against engine is weakly identified** where an engine had one
  user. The walks' engine levels also absorb some of their customers' pace, and
  the works and engine-builder tables involve judgement calls (takeovers,
  rebadged engines), marked uncertain in the
  [reference tables](https://github.com/aleccrowell/diomedes/tree/master/reference/cars) ([#95](https://github.com/aleccrowell/diomedes/issues/95)).
- **Incident proneness in the race part counts classified results** and, from
  1996, retirements as partial gaps. A driver whose incidents usually ended in
  retirement before 1996 looks less prone than they were
  ([#101](https://github.com/aleccrowell/diomedes/issues/101)).
- **2026 is a partial season,** with the races run when the lap data was fetched;
  its car-seasons and walk states will move as the season finishes.
- **Sparse car-seasons stay imprecise.** A 1950s car with a few races is still
  identified mostly by those races; pooling over a works' seasons helps little
  ([#91](https://github.com/aleccrowell/diomedes/issues/91), [#95](https://github.com/aleccrowell/diomedes/issues/95)).
- **The race part's rain flag is per race,** dry, mixed or wet. It doesn't say when
  in the race it rained or how hard, and some calls are marked uncertain in the
  [reference table](https://github.com/aleccrowell/diomedes/tree/master/reference/circuits).
  The lap part has rain and tyres per lap.
- **The lap part's shortfall can't tell choice from limits.** A driver managing
  pace (holding a position, saving tyres or fuel) beyond what the traffic and lead
  terms capture reads as falling short of their peak
  ([#113](https://github.com/aleccrowell/diomedes/issues/113)).
- **Rallying lacks weather and career terms.** The WRC fit, separate from the joint
  model, has surface, road-position and stage-length terms but no weather,
  age curve or career slopes. Its driver effects are relative to a field that is
  mostly amateurs ([#28](https://github.com/aleccrowell/diomedes/issues/28),
  [#82](https://github.com/aleccrowell/diomedes/issues/82)).
- **WRC time losses aren't incidents.** On rally stages the loss part covers most
  stage times, so it models the general skew of stage times rather
  than rare incidents ([#82](https://github.com/aleccrowell/diomedes/issues/82)).
