"""
    Diomedes

Bayesian models of competitor vs machine performance in motorsport.

Data flows through three layers:

1. **Sources** (`src/sources/`) fetch raw data from a public API or local files and
   normalise it into the common long-format results schema (`src/schema.jl`).
2. **Preparation** (`prepare`, `prepare_gaps`, `prepare_retirements`,
   `prepare_laps`) turns a results table into one model's inputs: an outcome
   per row plus integer indices for competitors, machine-seasons and races.
3. **Models** (`fit_effects`, `fit_gaps`, `fit_paceloss`, `fit_retirement`,
   `fit_laps`) are Turing models over those inputs and know nothing about
   which series the data came from.

Adding a new series means writing one source adapter; nothing downstream changes.
"""
module Diomedes

using ADTypes: AutoReverseDiff
import AdvancedHMC
using Accessors: @set
using CSV
using ChainRulesCore: ChainRulesCore, NoTangent
using DataFrames
using Dates
using HTTP
using JSON3
using LinearAlgebra
using LogExpFunctions: log1mexp, log1pexp, logaddexp, logistic, logit, logsumexp
import MCMCDiagnosticTools
using Random
using Unicode
using ReverseDiff
using SHA
using Serialization: serialize, deserialize
using SpecialFunctions: erf, erfcx, loggamma
using Statistics
using StatsFuns: normlogcdf, normlogpdf, tdistcdf, tdistlogccdf
using Turing

include("schema.jl")
include("cache.jl")
include("sources/sources.jl")
include("sources/suspensions.jl")
include("sources/ergast_csv.jl")
include("sources/jolpica.jl")
include("sources/wrc.jl")
include("prepare.jl")
include("models.jl")
include("blockmetric.jl")
include("noise.jl")
include("gap_model.jl")
include("circuits.jl")
include("wrc_model.jl")
include("cars.jl")
include("paceloss.jl")
include("likelihoods.jl")
include("loo.jl")
include("kfold.jl")
include("retirement.jl")
include("partial.jl")
include("racetimes.jl")
include("laps.jl")
include("driverraces.jl")
include("lapcontext.jl")
include("lapconditions.jl")
include("joint.jl")
include("heldout.jl")

export RESULT_SCHEMA, empty_results, validate_results, LAP_SCHEMA, PIT_SCHEMA, fetch_laps, fetch_pit_stops
export DataSource, fetch_results, ErgastCSV, JolpicaF1, WRCTiming, wrc_top_tiers, wrc_tier, wrc_machine_key
export ModelData, prepare, standardise_times!
export crossed_effects, fit_effects, effects_table, progress_logger,
    convergence_summary
export GapData, prepare_gaps, gap_effects, fit_gaps, gap_effects_table, NormalNoise, StudentTNoise, PriorScale
export BlockInvMetric, block_nuts, scalar_indices, paceloss_effects, fit_paceloss, LossCovariates, pointwise_loglik, identified_convergence, identified_draws, slow_directions, slow_trends, chain_modes, model_spec, REGIME_STARTS, race_pace_scale, AgeCurveBasis, age_curve,
    CareerRows, driver_offsets, career_slopes, DevRows, dev_trends, rehash_chain!
export kfold_folds, subset_gaps, heldout_loglik, elpd_rows
export JointDrivers, joint_effects, joint_init, LapData, prepare_laps, infer_pit_stops, lap_effects, fit_laps, lap_warm_start, lap_warm_sampler, circuit_table,
    RaceCircuits, CircuitRows, circuit_slopes, circuit_offsets, car_table, CarWalks, WalkStates, car_walk_states, RaceWalk
export LapTraffic, field_pace, LapContext, LapConditions, read_lap_conditions, jolpica_driver_numbers, COMPOUNDS, reconcile_pit_stops
export ergast_cumulative_laps, cumulative_laps, partial_gaps, with_partial_rows, partial_mask
export correct_official_times, racing_clock, lap_race_times, merge_shared_cars
export RETIRE_CAUSES, retirement_cause, RetireData, prepare_retirements, retirement_effects, fit_retirement

end
