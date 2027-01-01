# What each entry of the joint model's vector parameters is (a driver, a car-season, a race, …), so that a fit's values
# can start another whose data changed (#210): `scripts/joint_carry.jl`. Works on any version of the joint model.

"Parameter name => a label per entry, for the parameters of the joint model whose length depends on the data."
function joint_labels(rm, lm, jd)
    g, d, cond = rm.args.g, lm.args.d, lm.args.cond
    pairs2(x, ks) = ["$i|$k" for k in ks for i in x]          # stacked by covariate: all of x for the first, then the next
    L = Dict{String, Vector{String}}()
    for k in ("u_slope", "u_inc")
        L[k] = jd.ids
    end
    L["e_age"] = string.(g.age_years[2:end])
    L["race.γ"] = g.races
    for k in ("race.b_mach", "race.z_res", "race.u_dev")
        L[k] = g.machines
    end
    L["race.u_cx"] = pairs2(g.machines, 1:3)
    cw = rm.args.cov.cars
    for k in ("race.z_ch", "race.xs_ch", "race.zl_ch")
        L[k] = String.(cw.chassis.names)
    end
    for k in ("race.z_en", "race.xs_en", "race.zl_en", "race.zn_en")
        L[k] = String.(cw.engine.names)
    end
    for k in ("lap.γ", "lap.δ", "lap.γ1", "lap.u_rd", "lap.lπ_r", "lap.lλ_r", "lap.κπ_r", "lap.κλ_r")
        L[k] = d.races
    end
    for k in ("lap.u_td", "lap.u_sd", "lap.u_wetd")
        L[k] = d.competitors
    end
    for k in ("lap.u_tm", "lap.u_sc", "lap.u_fp")
        L[k] = d.machines
    end
    L["lap.u_cx"] = pairs2(d.machines, axes(d.race_x, 2))
    L["lap.xt_cr"] = lm.args.rw.rwk.names
    L["lap.ν_x"] = d.group_label
    L["lap.u_sh"] = vcat(["π|" * c for c in d.competitors], ["π|" * m for m in d.machines], ["λ|" * c for c in d.competitors], ["λ|" * m for m in d.machines])
    L["lap.u_wetc"] = d.machines[cond.wetcars]
    L["lap.u_wr"] = d.races[cond.wetraces]
    return L
end
