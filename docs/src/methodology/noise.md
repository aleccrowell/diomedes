# Noise: pace and incidents

## Two sources of variation

Most of a race's spread is small, symmetric variation in pace. Some of it is
something else: a spin, a slow stop, damage, a penalty. That can only *lose*
time, and sometimes a great deal of it. The race part of the published
model, the pace + loss model, writes the residual of each result as

```math
y = \mu + \varepsilon + L, \qquad
\varepsilon \sim \mathcal{N}(0, \sigma), \qquad
L = \begin{cases} 0 & \text{with probability } 1-\pi \\
                  \text{Exponential(mean } \lambda) & \text{with probability } \pi \end{cases}
```

so the density is a mixture of a Gaussian and an exponentially modified
Gaussian (EMG). The figure draws it from that formula; move the sliders to see
how the two components shape the slow tail.

```@raw html
<div id="fig-noise-density" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-noise-density", {
  data: { sequence: { start: -2, stop: 8, step: 0.02, as: "x" } },
  params: [
    { name: "sigma", value: 0.4, bind: { input: "range", min: 0.1, max: 1.5, step: 0.05, name: "pace noise σ (%) " } },
    { name: "piinc", value: 0.5, bind: { input: "range", min: 0, max: 0.95, step: 0.05, name: "loss probability π " } },
    { name: "lam", value: 1.5, bind: { input: "range", min: 0.2, max: 5, step: 0.1, name: "mean loss λ (%) " } }
  ],
  transform: [
    { calculate: "(1 - piinc) * densityNormal(datum.x, 0, sigma)", as: "pace" },
    { calculate: "piinc / lam * exp(sigma * sigma / (2 * lam * lam) - datum.x / lam) * cumulativeNormal(datum.x / sigma - sigma / lam, 0, 1)", as: "loss" },
    { calculate: "datum.pace + datum.loss", as: "total" },
    { fold: ["total", "pace", "loss"], as: ["component", "density"] },
    { calculate: "{total: 'result (mixture)', pace: 'clean race: (1−π)·Normal(0, σ)', loss: 'incident: π·EMG(σ, λ)'}[datum.component]", as: "label" }
  ],
  width: "container", height: 260,
  mark: { type: "line", strokeWidth: 2 },
  encoding: {
    x: { field: "x", type: "quantitative", title: "Residual: result minus expected (% of race time; positive = slower)" },
    y: { field: "density", type: "quantitative", title: "Density" },
    color: { field: "label", type: "nominal", title: null,
             scale: { domain: ["result (mixture)", "clean race: (1−π)·Normal(0, σ)", "incident: π·EMG(σ, λ)"],
                      range: ["#333333", "#4c78a8", "#e45756"] },
             legend: { orient: "top", columns: 1, labelLimit: 400 } },
    strokeDash: { condition: { test: "datum.component == 'total'", value: [1, 0] }, value: [5, 3] }
  }
});
</script>
```

Both the density and the interval probabilities of lapped cars
have closed forms. These need care in the tails, where naive formulas cancel
catastrophically ([`paceloss_effects`](@ref)).

The alternative, symmetric heavy-tailed noise, is much worse. With Gaussian
noise, adding lapped cars inflated σ several-fold; Student-t(4) noise absorbs the
slow tail better, but still predicted held-out results far worse than pace + loss
([#19](https://github.com/aleccrowell/diomedes/issues/19)).

## Incidents vary by race and era

The incident probability ``\pi`` and the mean loss ``\lambda`` vary by race:

```math
\operatorname{logit}\pi_r = a_\pi + \beta^\pi_\text{dur}\, d_r + \text{era}^\pi_{s(r)}, \qquad
\log\lambda_r = a_\lambda + \beta^\lambda_\text{dur}\, d_r + \text{era}^\lambda_{s(r)} ,
```

with ``d_r`` the race's standardised log duration. In the race part it is
centred within each season (`durc`, [#154](https://github.com/aleccrowell/diomedes/issues/154)):
most of its variance is between seasons (races have got much shorter since the
1950s), which the era walks also carry, so an uncentred slope traded against
them. The era terms are random walks over seasons with Student-t(3) steps: mostly
smooth, with occasional jumps. That predicted held-out results better than effects
for each decade or for regulation eras chosen in advance
([#19](https://github.com/aleccrowell/diomedes/issues/19),
[#35](https://github.com/aleccrowell/diomedes/issues/35)). The published
incident rates, loss sizes and pace scales by season are on the
[Eras](../findings/eras.md) page.

## A second, bigger loss

A single result can dominate a season's λ: a car that finished dozens of laps down
after repairs (Malaysia 2011) pulled that season's mean loss far above its
neighbours' ([#16](https://github.com/aleccrowell/diomedes/issues/16)). So losses get two components:

```math
L \sim (1-\rho)\,\text{Exponential}(\lambda_r) + \rho\,\text{Exponential}(\lambda_2),
\qquad \lambda_2 = \lambda_\text{base}\, e^{\delta}, \ \delta > 0 .
```

A small share ρ of incidents are big losses, several times the routine size.
With them, the routine component and the pace noise describe ordinary races
rather than stretching to cover the extremes, and out-of-sample fit improved
clearly ([#23](https://github.com/aleccrowell/diomedes/issues/23)).

!!! note "Reading π and λ"
    With the big-loss component, the "incident" component mostly describes
    routine time lost in a race (traffic, a slow stop), not crashes. π and λ are
    better read as the shape of the slow tail than as literal incident rates
    ([#23](https://github.com/aleccrowell/diomedes/issues/23)).

## The race level and the pace/loss split

The split between pace noise σ and routine losses (π, λ) is only weakly
identified. Shifting every race intercept trades against it at almost no
likelihood cost. With a fixed prior on the intercepts, the summed prior over
every race decided the split ([#32](https://github.com/aleccrowell/diomedes/issues/32)). Learning the common race level ``\mu_\gamma`` removes that
pull at equal out-of-sample fit, and is the default ([#36](https://github.com/aleccrowell/diomedes/issues/36)).
The remaining uncertainty in the split is honest, and wide
([#32](https://github.com/aleccrowell/diomedes/issues/32)). The driver and car effects don't depend on it.

## Incidents in the lap part

The lap part has its own pace + loss noise on every lap: the pace noise, and a
shortfall from each driver's peak (see [The lap-time model](@ref)). Its incidents,
though, follow the race part's process, so that "incident" means one thing in both
([#128](https://github.com/aleccrowell/diomedes/issues/128)):

- **At most one per driver per race,** landing on one of its laps (lap 1 and the
  laps outside green-flag running included). The likelihood sums over which lap it
  fell on.
- **Its size is in % of race time** and lands whole on
  that lap: in the lap's units it is the race-time size times the race's number of
  laps.
- **The driver's incident offset is shared** with the race part: one offset per
  driver on the log-odds of an incident, centred across every driver. Each part
  keeps its own baseline rate and loss sizes.
- **One size, not two.** With a routine and a big size, the routine one slid in some
  chains to losses of about a second in most driver-races, doing the shortfall's job
  ([#210](https://github.com/aleccrowell/diomedes/issues/210)).

About 19 % of driver-races have an incident in the fit, and its mean loss is about 10 s in a
90-minute race.

This replaces the lap model's own big losses and incident proneness.

## Checking for multiple modes

The pace noise and the two loss components can trade off: a slow result can be
read as noise, a routine loss or a big loss. A fit whose chains settle in
different splits can still show converged driver and car effects, so each chain is
checked on its own, not only through the pooled R-hat
([#64](https://github.com/aleccrowell/diomedes/issues/64)). The export records
each chain's mean log density. In a model this size, chains in the same mode
still differ by tens of units in their mean log density, so a gap alone does not
mark a separate mode; what does is a quantity whose chains disagree, which the
convergence table on the findings overview checks group by group. For the
published joint fit:

```@raw html
<div id="fig-modes" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-modes", {
  data: { url: "assets/data/joint/modes.csv",
          format: { type: "csv", parse: { chain: "number", mean_logjoint: "number" } } },
  width: "container", height: { step: 26 },
  mark: { type: "point", filled: true, size: 80 },
  encoding: {
    y: { field: "chain", type: "ordinal", title: "Chain" },
    x: { field: "mean_logjoint", type: "quantitative", title: "Mean log density over the chain's draws", scale: { zero: false } },
    tooltip: [{ field: "chain", title: "Chain" }, { field: "mean_logjoint", title: "Mean log density", format: ".1f" }]
  }
});
</script>
<p><a class="diomedes-data" data-path="assets/data/joint/modes.csv"><code>modes.csv</code></a></p>
```

The tables on the site pool all chains; the convergence of each group of exported
quantities is on the [Joint race + lap model](@ref) page.

**Comparing chains has found data errors.** In an earlier race fit, part of the
chains settled in a split with more big losses and smaller routine ones, at much
lower posterior density. The cause was in the 2023–2025 data: Jolpica times
retired cars when they stopped, and those times were read as race times, so in
some races a retiree's time became the winner's and put the whole field far
behind ([#55](https://github.com/aleccrowell/diomedes/issues/55),
[#70](https://github.com/aleccrowell/diomedes/pull/70)). On the corrected data the
chains agreed.
