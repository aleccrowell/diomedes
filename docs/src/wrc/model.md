# The WRC model

The WRC model is the [pace + loss model](@ref "Pace + loss model") on stage times,
fitted on its own, with terms for rallying
([#82](https://github.com/aleccrowell/diomedes/issues/82)). Its name is
`pl_km_rw_kappa_big_cdrv_tdrv_dinc_rgam_surf_road` ([`model_spec`](@ref)).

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
| Drivers | one ability per driver, centred, Student-t(3) prior | `cdrv`, `tdrv` |
| Car-seasons | one effect per manufacturer × tier × season, centred within the season | (always) |
| Pace scale κ | stretches or shrinks every gap in a season; a random walk over seasons | `kappa` |
| Rally levels | each stage's level drawn around its rally's, the rallies' around a common level | `rgam` |
| Surfaces | tarmac, snow and Monte Carlo's winter conditions against gravel: a slope per car-season and per driver, and shifts of π and λ | `surf` |
| Road position | the log of each crew's place in the day's start list, centred within the stage, with a slope per surface | `road` |
| Stage length | the stage's length in km shifts π and λ | `km` |
| Seasons | π and λ follow random walks over seasons | `rw` |
| Big losses | a second, larger loss component | `big` |
| Driver loss offsets | each driver's own shift of π | `dinc` |

**Surfaces.** Monte Carlo is run on tarmac with snow and ice, so its stages
count as tarmac plus a winter term. A slope compares the same driver or
car-season across surfaces: the covariates are centred over each one's stage
times, so a slope isn't confused with its level. Driver slopes are centred
across drivers, car-season slopes within the season, so both are relative to
the field.

**Road position.** On gravel the first cars on the road sweep loose stones off
the line. The road term is linear in the log of the start place on each
surface. Whether the effect has a different shape, for example on snow, is open
([#182](https://github.com/aleccrowell/diomedes/issues/182)).

**Priors** are in the data's own units: weakly informative priors on effects in
% are scaled by the gap scale ``s`` of the WRC data, the median absolute
deviation of stage results from their stage median. Rally stages are several
times more spread out than F1 races
([#31](https://github.com/aleccrowell/diomedes/issues/31)). Priors written in
F1's units left WRC posteriors deep in the prior tails
([#30](https://github.com/aleccrowell/diomedes/issues/30)).

## Fitting

Four chains of 500 warm-up iterations and 1,000 draws each, saved in blocks
(`scripts/gap_fit.jl wrc2018-2026 <model> chain k block=25`). Warm-up started
from the previous WRC fit's posterior scales and from its driver and car-season
estimates (`metric=`, `init=`, built by `scripts/wrc_warm_metric.jl`). From a
unit metric and the default starting values, warm-up ran at the maximum tree
depth, and two of four chains settled on a different split between drivers and
cars.

Convergence is measured on the quantities the results use (see
[The question and what is identifiable](@ref)). The groups in the
[overview](@ref "Rallying (WRC)")'s table are:
- `drivers`, `cars`: the centred effects;
- `dsurf`, `circ`: the drivers' and car-seasons' surface slopes;
- `dinc`: the drivers' loss offsets;
- `rally`: the rally levels;
- `races`: each stage's π, λ and κ;
- `scalars`: every scale and coefficient.

## Against the previous WRC fit

The previous fit (`pl_dur_rw_kappa_cdrv_tdrv_fgam`, 2018–2025) had none of the
rally terms, and it included organiser-assigned times and super specials. Its
expected log predictive density (PSIS-LOO) was compared with this fit's on the
stage times both fitted: 46,934 rows of the same driver on the same stage. This
fit is better by 9,901 (standard error 146), about 0.21 per stage time, and
better in every season. Each fit's own extra rows also inform its parameters,
so the comparison is approximate (`scripts/wrc_loo_compare.jl`).
