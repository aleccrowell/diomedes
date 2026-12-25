# The WRC model

The WRC model is the [pace + loss model](@ref "Pace + loss model") on stage times,
fitted on its own, with terms for rallying
([#82](https://github.com/aleccrowell/diomedes/issues/82)). Its name is
`pl_km_rw_kappa_big_cdrv_tdrv_rgam_surf_roadw_jdrv` ([`model_spec`](@ref)).

## The outcome

Each row is one crew's time on one stage, as the % gap to the stage winner on a
log scale. It is the sum of the stage's level, the driver, the car-season and
two kinds of noise:

- **pace noise:** Gaussian, the same spread on every stage;
- **time losses:** one-sided, exponential. Each stage has a probability π that a
  crew loses time and a mean loss λ, and a small share of losses come from a
  second, larger component (`big`).

## Terms

| Term | What it does | Option |
|---|---|---|
| Drivers | typical pace per driver (routine slips included), centred, Student-t(3) prior | `cdrv`, `tdrv` |
| Car-seasons | one effect per manufacturer × tier × season, centred within the season | (always) |
| Pace scale κ | stretches or shrinks every gap in a season; a random walk over seasons | `kappa` |
| Rally levels | each stage's level drawn around its rally's, the rallies' around a common level | `rgam` |
| Surfaces | tarmac, snow and Monte Carlo's winter conditions against gravel: a slope per car-season and per driver, and shifts of π and λ | `surf` |
| Road position | a level per band of start places on each surface, a random walk over the bands, centred within the stage | `roadw` |
| Stage length | the stage's length in km shifts π and λ | `km` |
| Seasons | π and λ follow random walks over seasons | `rw` |
| Big losses | a second, larger loss component | `big` |
| Driver slips and incidents | each driver's routine-slip offset (on π) and incident offset (on the big-loss share), with a joint prior with typical pace | `jdrv` |

**Surfaces.** Monte Carlo is run on tarmac with snow and ice, so its stages
count as tarmac plus a winter term. A slope compares the same driver or
car-season across surfaces: the covariates are centred over each one's stage
times, so a slope isn't confused with its level. Driver slopes are centred
across drivers, car-season slopes within the season, so both are relative to
the field.

**Road position.** Each crew's place in the day's start list falls in one of ten
bands (1st, 2nd, 3rd, 4th–5th, 6th–8th, 9th–12th, 13th–20th, 21st–30th,
31st–50th, 51st on). Each surface has a level per band. The levels are a
first-order random walk over the bands, with one step scale shared by the three
surfaces, so the sparse bands (snow has about 120 stage times in each of the
first three) are pulled towards a smooth curve. A row's offset is its band's
level minus its stage's mean, so the stage's level keeps its meaning
([#182](https://github.com/aleccrowell/diomedes/issues/182)). It replaced a slope
on the log of the start place, which can't show a road that improves and then
degrades through the field.

**Priors** are in the data's own units: weakly informative priors on effects in
% are scaled by the gap scale ``s`` of the WRC data, the median absolute
deviation of stage results from their stage median. Rally stages are several
times more spread out than F1 races
([#31](https://github.com/aleccrowell/diomedes/issues/31)). Priors written in
F1's units left WRC posteriors deep in the prior tails
([#30](https://github.com/aleccrowell/diomedes/issues/30)).

## Fitting

Four chains of 2,000 draws each, saved in blocks
(`scripts/gap_fit.jl wrc2018-2026 <model> chain k block=25`). Each chain started
from the last draw and adapted metric of a chain of an earlier fit of this model,
which had some drivers under two ids; each person took the values of their
earliest id (`scripts/wrc_warm_merged_ids.jl`,
[#201](https://github.com/aleccrowell/diomedes/issues/201)). A warm-up of 100
iterations then set the step size.

Every block of every chain has its own random numbers. In fits before
2026-12-24 neighbouring chains repeated each other's, one block apart, so their
convergence figures were too optimistic
([#199](https://github.com/aleccrowell/diomedes/issues/199)). Because the chains
start from related fits, their first and second halves were compared too, not
only the chains with each other.

The slowest quantity is the baseline chance of a loss on a stage, which trades
off against the stages' levels. Race pace, typical pace and incident cost hardly
depend on it. Routine slips and clean-run pace do, and have the fewest effective
draws of the drivers' figures.

Earlier, the first fit with the rally terms started warm-up from the 2018–2025 fit's posterior scales and
from its driver and car-season estimates (`scripts/wrc_warm_metric.jl`). From a
unit metric and the default starting values, warm-up ran at the maximum tree
depth, and two of four chains settled on a different split between drivers and
cars.

Convergence is measured on the quantities the results use (see
[The question and what is identifiable](@ref)). The groups in the
[overview](@ref "Rallying (WRC)")'s table are:
- `drivers`, `cars`: the centred effects;
- `dsurf`, `circ`: the drivers' and car-seasons' surface slopes;
- `dinc`, `binc`: the drivers' routine-slip and incident offsets;
- `rally`: the rally levels;
- `road`: the road-position levels, each surface's centred on their mean;
- `races`: each stage's π, λ and κ;
- `scalars`: every scale and coefficient.

## Drivers: typical pace, slips and incidents

Each driver has three linked values ([#190](https://github.com/aleccrowell/diomedes/issues/190)):

- **typical pace** a, the driver effect;
- a **routine-slip offset** o on the log-odds of a loss on a stage;
- an **incident offset** b on the log-odds that a loss is a big one.

A row's mean is shifted by minus the driver's extra expected ordinary loss,
−λ·(π_d·(1 − ρ_d) − π·(1 − ρ)). So the routine-slip offset changes how a
driver's stage times are spread, not their average, and a stays their typical
pace on every stage. Only the big losses add to a driver's expected time.

**Joint prior.** a is sampled as before (Student-t). o and b depend on a's
standardised value through three partial correlations, with scales of their
own. In this fit, faster drivers slip much less (the correlation of pace with
the routine-slip offset is 0.88, slower = more slips), and their losses are
somewhat more often big (−0.22).

**Race pace** is typical pace plus the incident cost in the reference stage,
(π_d·ρ_d − π̄·ρ̄)·λ₂.

Against the same model with one loss offset per driver that moved the average
with every loss (the previous WRC model), PSIS-LOO on the same 53,800 stage
times favours this one by 177 (standard error 41). This comparison and the ones
below were made on earlier fits, before three rallies were added
([#195](https://github.com/aleccrowell/diomedes/issues/195)) and drivers' ids were
merged; they weren't repeated.

## Road position: walk against slope

The same model with a slope on the log of the start place for each surface,
in place of the walk, was compared with this one by PSIS-LOO on the same
53,800 stage times. The walk is better by 152 (standard error 23)
([#182](https://github.com/aleccrowell/diomedes/issues/182)).

## Against the 2018–2025 WRC fit

The 2018–2025 fit (`pl_dur_rw_kappa_cdrv_tdrv_fgam`) had none of the rally
terms, and it included organiser-assigned times and super specials. Its
expected log predictive density (PSIS-LOO) was compared with that of the fit with
the road slope (before the walk replaced it) on the stage times both fitted:
46,934 rows of the same driver on the same stage
([#82](https://github.com/aleccrowell/diomedes/issues/82)). The fit with the rally
terms is better by 9,901 (standard error 146), about 0.21 per stage time, and
better in every season. Each fit's own extra rows also inform its parameters,
so the comparison is approximate (`scripts/wrc_loo_compare.jl`).

## Reading how effects moved between fits

When a model change moves drivers' or cars' effects, the move can be the new
model correcting confounding rather than instability. An effect estimated from
a subset of stages takes up whatever those stages share unless the model has a
term for it. A shift that follows each driver's or car-season's exposure (what
its stages had in common) is that correction.
`scripts/wrc_exposure_shift.jl` regresses each shift on exposure:
- the share of stage times on each surface;
- the usual start place;
- the share of 2026 stage times;
- the share of the old fit's stage times that the new data drops;
- optionally, the drivers' loss offsets
([#155](https://github.com/aleccrowell/diomedes/issues/155)).

From the 2018–2025 fit to the fit with the rally terms and the road walk:
- **Drivers:** shifts with an sd of 1.0%, on average about four times their
  posterior sd. Usual start place alone explains much of it (r = −0.66). With
  the drivers' loss offsets added, exposure explains 94% (R²): loss-prone drivers'
  time losses had been counted as slow pace, and the new terms moved them into
  their loss offsets.
- **Car-seasons:** smaller shifts, sd 0.27%, half explained by exposure, mostly
  usual start place (r = +0.61). Late-starting Rally2 cars got slower as their
  drivers got faster.

A large shift that exposure explains is the model doing what the new term was
for. A large shift that it doesn't explain is the one to look into.

