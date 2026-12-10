# The joint race + lap model's data and submodels (#128, #170), shared by scripts/joint_fit.jl
# (fitting) and scripts/export_site.jl joint (the site tables, #174), so both build the same model.
# Include after `using Diomedes` and include("gap_data.jl").

const JOINT_RACE_MODE = "jolpica1950-2020+partial"
const JOINT_RACE_MODEL = "pl_durc_rw_kappa_age_big_slope_dev_circ_track_walk1_works_dinc"
const JOINT_LAP_SEASONS = 2021:2026

"The joint fit's tag for these options (output/<tag>_chain<k>_block<j>.jls)."
joint_tag(; dev::Symbol = :lap, alllaps::Bool = true, x170::Bool = true, probe::Bool = false) =
    "joint_" * JOINT_RACE_MODEL * "_inc" * (dev === :lap ? "_lapdev" : "") * (alllaps ? "" : "_cleanlaps") *
    (x170 ? "_x170" : "") * (probe ? "_probe" : "")

"The race part: the published race model on 1950–2020 (`res` its results, `g` its data, `s` its spec)."
function joint_race_model()
    res, g = gap_data(JOINT_RACE_MODE; io = devnull)
    s = model_spec(JOINT_RACE_MODEL)
    rm = paceloss_effects(g; loss_duration = s.loss_duration, era = s.era, pace_scale = s.pace_scale, age = s.age,
                          big_loss = s.big_loss, slopes = s.slopes, dev = s.dev, centred_drivers = s.centred_drivers,
                          driver_ν = s.driver_ν, race_hier = s.race_hier, race_mean = s.race_mean, circ = s.circ,
                          track = s.track, walk = s.walk, walk1 = s.walk1, works = s.works, dinc = s.dinc, durc = s.durc)
    return (; res, g, rm, s)
end

"""
The lap part on 2021–2026: recorded (reconciled) pit stops, every lap (`alllaps`), the conditions terms; with
`x170` the #170 other-lap changes (suspension laps out, wet-switch pit laps grouped apart, centred group shifts,
τ_x ~ N⁺(0, 20)). `lm` is the lap part as the joint model uses it, `lm_std` the lap model as the standalone lap
fit had it (for warm-start metrics); `res` the results (names), `cnd` the conditions.
"""
function joint_lap_model(; alllaps::Bool = true, x170::Bool = true)
    jol = JolpicaF1()
    ss = collect(JOINT_LAP_SEASONS)
    res, laps, pits = fetch_results(jol, ss), fetch_laps(jol, ss), fetch_pit_stops(jol, ss)
    lc = read_lap_conditions()
    nums = jolpica_driver_numbers(jol, ss)
    rec = reconcile_pit_stops(pits, lc, nums)
    d = prepare_laps(laps, res; pits = :recorded, pit_stops = rec.stops, circuits = circuit_table(), stoppage = false,
                     keep_laps = Diomedes.wet_green_laps(lc), alllaps, suspension = x170 ? Diomedes.SUSPENSION : Inf,
                     pit_switch = x170 ? Diomedes.pit_tyre_switches(lc, nums) : nothing)
    ctx = LapContext(d, laps; traffic = true, fpace = true, short = true)
    cnd = LapConditions(d, lc, nums; wetdev = true, wetcar = true, wetmin = 1, wetglobal = true, wetrace = true,
                        racedeg = true, racedegc = true, tyreage = true, noage = rec.noage)
    kw = (; slopes = true, lead = true, tyre_mgmt = true, starts = true, age = false, circuits = true, track = true,
          dinc = true, big = true, rwalk = true, sdrv = false, ctx, cond = cnd, rwrel = true)
    # its age curve, slopes and incident offsets come from the joint model's shared ones; the race model's
    # incident process (`incident`) replaces the lap model's big losses and incident proneness
    lm = lap_effects(d; kw..., age = true, alllaps, big = false, dinc = false, incident = true,
                     xcentred = x170, xτ_sd = x170 ? 20.0 : 5.0)
    # the lap model as the lap fit had it (clean laps only): its layout maps that fit's adapted metric
    lm_std = lap_effects(d; kw...)
    return (; res, d, lm, lm_std, cnd, ctx)
end
