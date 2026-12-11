# Models overview

Every model in the package has the same core:

```
outcome = race (or stage) level + driver effect + machine-season effect + noise
```

They differ in what the outcome is, which rows they can use, and how they model
the noise.

| Model | Rows used | Noise | Status |
|---|---|---|---|
| [Joint race + lap model](@ref) | race results 1950–2020 and every lap 2021–2026 | each part's own | **the published F1 model**: the two below, with one ability per driver |
| [Pace + loss](@ref "Pace + loss model") | finishers, lapped cars as intervals, retirements as partial gaps | Gaussian pace noise + exponential incident losses | the joint model's race part; many optional terms |
| [Lap-time model](@ref) | laps, F1 1996– (2021– with track conditions) | pace + loss, per lap, with peak pace and shortfall | the joint model's lap part |
| [Gap model](@ref "Gap model: Student-t noise") | as pace + loss | Student-t(4) or Gaussian | superseded by pace + loss |
| [Z-score model](@ref) | lead-lap finishers | Gaussian, σ fixed at 1 | port of the original Python model, kept as the parity reference |

The WRC results use the pace + loss model on its own, with rally terms (see
[The WRC model](@ref)).

## Which pace model to use

For F1, the joint model ([`joint_effects`](@ref)), as `scripts/joint_setup.jl`
builds it. Its race part is the pace + loss model with every term on:

```julia
paceloss_effects(g; loss_duration = true, durc = true, era = :rw, pace_scale = true, age = true,
                 big_loss = true, slopes = true, dev = true, circ = true, track = true, walk = true,
                 walk1 = true, works = true, dinc = true)
# "pl_durc_rw_kappa_age_big_slope_dev_circ_track_walk1_works_dinc"
```

Each term was added in its own issue, on fits of the race model alone, and kept
because it improved out-of-sample fit (expected log predictive density, elpd).
The issues hold the comparisons:

| Term | Option | Model-name suffix | Issue |
|---|---|---|---|
| race duration in the loss | `loss_duration` | `_dur` (`_durc`: centred within season) | #9, #154 |
| incident rate and size drift over seasons | `era = :rw` | `_rw` | #9 |
| pace scale by season | `pace_scale` | `_kappa` | #15 |
| population age curve | `age` | `_age` | #15 |
| big incident losses | `big_loss` | `_big` | #16 |
| per-driver career slopes | `slopes` | `_slope` | #15 |
| in-season development | `dev` | `_dev` | #14 |
| car-season circuit slopes; walls and rain on incidents | `circ`, `track` | `_circ`, `_track` | #81 |
| chassis and engine walks over seasons | `walk` | `_walk` | #95 |
| one step multiplier for chassis and engine rule changes | `walk1` | `_walk1` | #97 |
| works-team term | `works` | `_works` | #100 |
| per-driver incident proneness | `dinc` | `_dinc` | #101 |

The scripts and the model-comparison helpers name models by these suffixes
(see [`model_spec`](@ref) and [Model comparison](@ref)). In the joint model the
age curve, the career slopes and the incident proneness are shared with the lap
part.
