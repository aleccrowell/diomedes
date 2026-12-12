# Scripts

The scripts in `scripts/` run the package's analyses on the full data, write to
`output/` (gitignored), and document their arguments in a header comment. Run
them with `julia --project scripts/<name>.jl ...`.

| Script | Purpose |
|---|---|
| `legacy_parity.jl` | Checks the z-score port against the original Python pipeline |
| `gap_fit.jl` | Fits a gap or pace + loss model (F1 or WRC); `chain k` / `combine` |
| `compare_gap_fits.jl` | Lead-lap finishers only vs with lapped cars |
| `loo_compare.jl` | PSIS-LOO comparison of fitted gap models |
| `kfold.jl` | Grouped K-fold CV: `fold` runs, then `compare` |
| `mode_check.jl` | Whether a fit depends on where its chains start |
| `slow_directions.jl` | The combinations of quantities a fit's chains disagree on most, from its saved chains ([#132](https://github.com/aleccrowell/diomedes/issues/132)) |
| `era_paths.jl` | Per-season incident rate, loss size and pace scale |
| `incident_diagnostic.jl` | Posterior incident probabilities per result, by season |
| `age_curve.jl` | The population career curve |
| `career_slopes.jl` | Drivers with the largest career slopes |
| `retire_fit.jl` | Fits the retirement model and writes reliability and incident tables |
| `selection_check.jl` | Whether dropping retirements biases the pace effects |
| `exclusion_audit.jl` | Which rows the race and retirement models leave out, by race condition, decade, driver and car ([#133](https://github.com/aleccrowell/diomedes/issues/133)) |
| `lap_fit.jl` | Fits the lap-time model, checkpointed, optionally warm-started; flags and `key=value` options in any order, unknown ones are errors ([#114](https://github.com/aleccrowell/diomedes/issues/114)) |
| `peak_check.jl`, `context_check.jl` | Checks of the peak-pace and lap-context (traffic, field pace) data ([#113](https://github.com/aleccrowell/diomedes/issues/113)) |
| `conditions/fetch_conditions.py` | Fetches per-lap compound, track temperature and rain (FastF1 2021–22, OpenF1 2023 on) to `data/conditions/` ([#116](https://github.com/aleccrowell/diomedes/issues/116)) |
| `walk_report.jl` | Chassis and engine walk states of a fit |
| `pareto_k_rows.jl`, `pareto_k_summary.jl` | Rows with high Pareto k in a PSIS-LOO comparison |
| `compare_common_rows.jl` | PSIS-LOO on the rows two fits share |
| `wrc_exposure_shift.jl` | How WRC effects moved between two fits, regressed on each driver's and car-season's exposure (surfaces, start place, dropped rows) and the new loss-proneness offsets ([#155](https://github.com/aleccrowell/diomedes/issues/155)) |
| `wrc_loo_compare.jl` | PSIS-LOO of a WRC fit against the published one on the stage times both fitted, the old data rebuilt without the #82 filters ([#82](https://github.com/aleccrowell/diomedes/issues/82)) |
| `wrc_warm_from_fit.jl` | Warm start for a WRC model from a fitted one: each chain's last draw, the adapted metric and step size, matched by name (`init=…_init_chain{k}.jls metric=…`, [#182](https://github.com/aleccrowell/diomedes/issues/182)) |
| `wrc_warm_metric.jl` | A starting metric and starting values for a new WRC model's warm-up, from the published fit (`gap_fit.jl … metric=<file> init=<file>`, [#82](https://github.com/aleccrowell/diomedes/issues/82)) |
| `wrc/` | Build the WRC reference tables: each round's surface, drivers' birth dates ([#82](https://github.com/aleccrowell/diomedes/issues/82)) |
| `fetch_jolpica.jl`, `gap_data.jl` | Fetch and cache Jolpica data; build the race-model data sets |
| `cars/`, `circuits/` | Build the car and circuit reference tables |
| `bench/` | Gradient benchmarks and sampler probes (e.g. `probe_mixing.jl`: per-chain ESS and R-hat of the hardest quantities) |
| `run_detached.sh` | Starts a long fit detached and records its PID |
| `lap_compare.jl` | Lap-model fits against each other or the race model |
| `sim_recovery.jl` | Fits the race model to synthetic results with a dominant car, a star driver who joins it and a fast-improving rookie, and checks the effects come back ([#120](https://github.com/aleccrowell/diomedes/issues/120)) |
| `external_check.jl` | Car effects of the race and lap models against the constructors' championship ([#120](https://github.com/aleccrowell/diomedes/issues/120)) |
| `joint_fit.jl` | Fits the joint race + lap model ([#128](https://github.com/aleccrowell/diomedes/issues/128)): `chain k` (checkpointed, optionally restarted from another joint fit), `combine`, `bench`; its data and submodels come from `joint_setup.jl` |
| `export_site.jl` | Exports the site's tables to `docs/src/assets/data/`: `joint` (the joint fit, every F1 result on the site, [#174](https://github.com/aleccrowell/diomedes/issues/174)) and `wrc`; the older `race`, `laps`, `laps_conditions` and `retire` modes export the separate fits' tables |

Model names (`pl_dur_rw_kappa`, ...) are parsed by [`model_spec`](@ref).
