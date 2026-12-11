# Eras

How the sport itself changed, season by season, from the season-level random
walks of the joint model's race part. Bands are 90% intervals.

Results to 2020 come from finishing gaps and from 2021 from laps; see
[Two parts, one fit](@ref). The season paths are terms of the race part only:
the lap part has no pace scale or season paths of incident rate and size in
this form. So every chart on this page is from the race part, 1950–2020, and
says nothing about 2021–2026.

## How spread out results were

The pace scale κ multiplies every driver difference in a season. Values above 1
mean results were more spread out than average; below 1, closer. It doesn't
measure how fast cars were in absolute terms. Race part, 1950–2020.

```@raw html
<div id="fig-kappa" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-kappa", {
  data: { url: "assets/data/joint/seasons.csv",
          format: { type: "csv", parse: { season: "number", races: "number", kappa_mean: "number", kappa_q05: "number", kappa_q95: "number" } } },
  width: "container", height: 260,
  encoding: { x: { field: "season", type: "quantitative", title: "Season", axis: { format: "d" }, scale: { zero: false } } },
  layer: [
    { mark: { type: "area", opacity: 0.2 },
      encoding: { y: { field: "kappa_q05", type: "quantitative", title: "Pace scale κ" }, y2: { field: "kappa_q95" } } },
    { mark: "line",
      encoding: { y: { field: "kappa_mean", type: "quantitative" },
                  tooltip: [{ field: "season", title: "Season" }, { field: "races", title: "Races" },
                            { field: "kappa_mean", title: "κ", format: ".2f" },
                            { field: "kappa_q05", title: "5%", format: ".2f" }, { field: "kappa_q95", title: "95%", format: ".2f" }] } },
    { data: { values: [{}] },
      mark: { type: "rule", strokeDash: [4, 4], opacity: 0.6 }, encoding: { y: { datum: 1 } } }
  ]
});
</script>
```

## Time lost to incidents

The probability π that a result includes a routine loss (traffic, a slow stop,
a mistake), and the mean size λ of that loss in % of race time, both at average
race length, **for a dry race at a circuit of average tightness**. Rain and walls
are separate terms (see [Rain and walls](#Rain-and-walls) below), so these paths
show how the sport changed apart from the weather and the circuits it visited.
Rare big losses (repairs, many laps down) are a separate component and aren't
shown here (see [Noise: pace and incidents](@ref)). Race part, 1950–2020.

```@raw html
<div id="fig-incidents-pi" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-incidents-pi", {
  data: { url: "assets/data/joint/seasons.csv",
          format: { type: "csv", parse: { season: "number", pi_mean: "number", pi_q05: "number", pi_q95: "number" } } },
  width: "container", height: 180,
  encoding: { x: { field: "season", type: "quantitative", title: "Season", axis: { format: "d" }, scale: { zero: false } } },
  layer: [
    { mark: { type: "area", opacity: 0.2 },
      encoding: { y: { field: "pi_q05", type: "quantitative", title: "Loss probability π", axis: { format: ".0%" } }, y2: { field: "pi_q95" } } },
    { mark: "line",
      encoding: { y: { field: "pi_mean", type: "quantitative" },
                  tooltip: [{ field: "season", title: "Season" }, { field: "pi_mean", title: "π", format: ".1%" },
                            { field: "pi_q05", title: "5%", format: ".1%" }, { field: "pi_q95", title: "95%", format: ".1%" }] } }
  ]
});
</script>
<div id="fig-incidents-lambda" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-incidents-lambda", {
  data: { url: "assets/data/joint/seasons.csv",
          format: { type: "csv", parse: { season: "number", lambda_mean: "number", lambda_q05: "number", lambda_q95: "number" } } },
  width: "container", height: 180,
  encoding: { x: { field: "season", type: "quantitative", title: "Season", axis: { format: "d" }, scale: { zero: false } } },
  layer: [
    { mark: { type: "area", opacity: 0.2 },
      encoding: { y: { field: "lambda_q05", type: "quantitative", title: "Mean loss λ (%)" }, y2: { field: "lambda_q95" } } },
    { mark: "line",
      encoding: { y: { field: "lambda_mean", type: "quantitative" },
                  tooltip: [{ field: "season", title: "Season" }, { field: "lambda_mean", title: "λ (%)", format: ".2f" },
                            { field: "lambda_q05", title: "5%", format: ".2f" }, { field: "lambda_q95", title: "95%", format: ".2f" }] } }
  ]
});
</script>
```

```@raw html
<p>Both fell over the decades. The chance of a routine loss went from
<span class="diomedes-stat" data-path="assets/data/joint/seasons.csv" data-stat="mean" data-x="pi_mean" data-filter="season==1950" data-format="pct">…</span>
of results in 1950 to
<span class="diomedes-stat" data-path="assets/data/joint/seasons.csv" data-stat="mean" data-x="pi_mean" data-filter="season==2020" data-format="pct">…</span>
in 2020, and its mean size from
<span class="diomedes-stat" data-path="assets/data/joint/seasons.csv" data-stat="mean" data-x="lambda_mean" data-filter="season==1950" data-format="1">…</span>%
of race time to
<span class="diomedes-stat" data-path="assets/data/joint/seasons.csv" data-stat="mean" data-x="lambda_mean" data-filter="season==2020" data-format="1">…</span>%.</p>
```

## Rain and walls

How rain and walled circuits change routine losses
([#81](https://github.com/aleccrowell/diomedes/issues/81)), in the race part
(1950–2020). Each race is flagged dry, mixed or wet from race reports, and each
circuit has a walls score (0: mostly run-off; 2: barriers line most of the lap),
both from the
[circuit tables](https://github.com/aleccrowell/diomedes/tree/master/reference/circuits).
Left: how many times higher the **odds** of a routine loss are; right: how many
times larger the mean loss is. Both are against a dry race at an open circuit,
with 90% intervals; 1 means no change. Race part, 1950–2020.

```@raw html
<div id="fig-track" class="diomedes-figure"></div>
<script>
diomedesFigure("fig-track", {
  data: { url: "assets/data/joint/track.csv",
          format: { type: "csv", parse: { pi_odds_mean: "number", pi_odds_q05: "number", pi_odds_q95: "number",
                                          lambda_mult_mean: "number", lambda_mult_q05: "number", lambda_mult_q95: "number" } } },
  hconcat: [
    { width: 260, height: { step: 30 },
      layer: [
        { mark: { type: "rule", opacity: 0.6 },
          encoding: { y: { field: "label", type: "nominal", title: null, sort: null, axis: { labelLimit: 280 } }, x: { field: "pi_odds_q05", type: "quantitative", title: "Odds of a routine loss (×)",
                           scale: { type: "log" } }, x2: { field: "pi_odds_q95" } } },
        { mark: { type: "point", filled: true, size: 60 },
          encoding: { y: { field: "label", type: "nominal", title: null, sort: null, axis: { labelLimit: 280 } }, x: { field: "pi_odds_mean", type: "quantitative" },
                      tooltip: [{ field: "label", title: "Term" }, { field: "pi_odds_mean", title: "Odds ×", format: ".2f" },
                                { field: "pi_odds_q05", title: "5%", format: ".2f" }, { field: "pi_odds_q95", title: "95%", format: ".2f" }] } },
        { data: { values: [{}] }, mark: { type: "rule", strokeDash: [4, 4], opacity: 0.6 }, encoding: { x: { datum: 1 } } }
      ] },
    { width: 260, height: { step: 30 },
      layer: [
        { mark: { type: "rule", opacity: 0.6 },
          encoding: { y: { field: "label", type: "nominal", title: null, sort: null, axis: null }, x: { field: "lambda_mult_q05", type: "quantitative", title: "Mean loss size (×)",
                           scale: { zero: false } }, x2: { field: "lambda_mult_q95" } } },
        { mark: { type: "point", filled: true, size: 60 },
          encoding: { y: { field: "label", type: "nominal", title: null, sort: null, axis: null }, x: { field: "lambda_mult_mean", type: "quantitative" },
                      tooltip: [{ field: "label", title: "Term" }, { field: "lambda_mult_mean", title: "Loss ×", format: ".2f" },
                                { field: "lambda_mult_q05", title: "5%", format: ".2f" }, { field: "lambda_mult_q95", title: "95%", format: ".2f" }] } },
        { data: { values: [{}] }, mark: { type: "rule", strokeDash: [4, 4], opacity: 0.6 }, encoding: { x: { datum: 1 } } }
      ] }
  ]
});
</script>
```

```@raw html
<p>Rain is the larger effect: a wet race has about
<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_mean" data-filter="term==wet" data-format="1">…</span>
times the odds of a routine loss (90% interval
<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_q05" data-filter="term==wet" data-format="1">…</span>–<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_q95" data-filter="term==wet" data-format="1">…</span>),
and a mixed one about
<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_mean" data-filter="term==mixed" data-format="1">…</span>
times
(<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_q05" data-filter="term==mixed" data-format="1">…</span>–<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_q95" data-filter="term==mixed" data-format="1">…</span>);
each loss is also larger, by a factor of
<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="lambda_mult_mean" data-filter="term==mixed" data-format="2">…</span>
in a mixed race and
<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="lambda_mult_mean" data-filter="term==wet" data-format="2">…</span>
in a wet one. Drivers' own incident proneness is a separate term
(<a href="https://github.com/aleccrowell/diomedes/issues/101">#101</a>), so
these odds aren't inflated by who happened to drive in the rain. Walls barely
change how often losses happen (odds ×<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_mean" data-filter="term==tight" data-format="2">…</span>,
an interval from
<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_q05" data-filter="term==tight" data-format="2">…</span>
to
<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="pi_odds_q95" data-filter="term==tight" data-format="2">…</span>),
but make each one larger (×<span class="diomedes-stat" data-path="assets/data/joint/track.csv" data-stat="mean" data-x="lambda_mult_mean" data-filter="term==tight" data-format="2">…</span>),
as a mistake that would be a trip across the run-off costs more against a
barrier. In seasons with many wet races, the dry paths above are lower than the
incident rates seen in those seasons' results.</p>
```

## Download the data

```@raw html
<p><a class="diomedes-data" data-path="assets/data/joint/seasons.csv"><code>seasons.csv</code></a> (race part, 1950–2020: π, λ and κ by season);
<a class="diomedes-data" data-path="assets/data/joint/track.csv"><code>track.csv</code></a> (rain and walls). Columns are described in <a href="../data/">Data downloads</a>.</p>
```
