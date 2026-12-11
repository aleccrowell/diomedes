# Methodology

How much of a racing result is the driver, and how much is the car? This
section explains how the published F1 model answers that from public timing
data, what it can and can't identify, and why each part is built as it is. It is
written for readers comfortable with Bayesian hierarchical models; the
[manual](@ref "Models overview") and [API reference](@ref "API: Gap and pace + loss models")
cover how to run the models.

The F1 results come from one fit of the
[joint race + lap model](@ref "Joint race + lap model"). It has two parts:

- **the race part:** the pace + loss race model on every championship race of
  1950–2020, one result per driver per race;
- **the lap part:** the lap-time model on every lap of 2021–2026, with per-lap tyre,
  temperature and rain conditions.

Each driver has one ability, shared by both parts, and the drivers who raced before and after 2021 get a
lap deviation from it. The age curve, the career slopes and the drivers' incident
offsets are shared too. Rallying (WRC) is fitted separately, with the race model
alone.

## Pages

1. [The question and what is identifiable](@ref): crossed driver and car
   effects, what the data can't tell apart, the joint model's shared terms, and
   how convergence is measured.
2. [Data handling](@ref): the % gap outcome, lapped cars as intervals,
   retirements as partial gaps, red-flag suspensions, the 2020/2021 split, priors
   in the data's units, rallying, lap times.
3. [Noise: pace and incidents](@ref): Gaussian pace noise plus one-sided
   incident losses, era paths, big losses, the incident process both parts share,
   and the chains of the published fit.
4. [The lap-time model](@ref): the lap part's per-lap pace, peak pace and
   consistency, traffic and field pace, per-lap conditions, and the laps outside
   green-flag running.
5. [Checks against known answers](@ref): simulation recovery.
6. [Limitations](@ref).

Links of the form [#15](https://github.com/aleccrowell/diomedes/issues/15)
point to the GitHub issues and pull requests where each choice was designed and
tested; they hold the full evidence.
