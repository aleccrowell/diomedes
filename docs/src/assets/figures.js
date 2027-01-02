// Interactive figures for the Methodology and Findings pages (#45).
//
// A page embeds a Vega-Lite spec with
//   <div id="fig-x" class="diomedes-figure"></div>
//   <script>diomedesFigure("fig-x", { ...spec... });</script>
// Data URLs in the spec are relative to docs/src (e.g. "assets/data/joint/drivers.csv")
// and are resolved against Documenter's base URL, so they work whatever the page's
// depth. Charts follow the site theme: they re-render when the theme changes.
// Specs use width "container", so charts fit the page column (phones included).
//
// Download links: <a class="diomedes-data" data-path="assets/data/joint/drivers.csv">
// gets its href resolved the same way.
//
// Documenter pages load RequireJS before any other script. The Vega builds are
// UMD modules: with RequireJS present they register as anonymous AMD modules
// instead of setting globals (and RequireJS rejects anonymous modules loaded by
// plain <script> tags). So Vega is loaded through RequireJS here, never as
// page assets; without RequireJS it falls back to script tags. The libraries are
// pinned copies served from assets/vendor/ (with their licences), not a CDN.
//
// Numbers in the text: <span class="diomedes-stat" data-path="assets/data/…csv"
// data-stat="corr" data-x="col" data-y="col" [data-filter="col>=500 & mode==A"]
// [data-format="2"|"pct"]> is filled with a statistic of that file when the page
// loads, so the text can't go stale after a re-export. Stats: corr (Pearson),
// max, min, mean, count (of rows passing the filter).

(function () {
  const figures = [];
  const LIBS = { "vega": "vega.min", "vega-lite": "vega-lite.min", "vega-embed": "vega-embed.min" };
  // absolute, so RequireJS doesn't resolve the paths against its own baseUrl
  function vendorURL() { return new URL(baseURL() + "/assets/vendor/", window.location.href).href; }
  let embedPromise = null;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src; s.onload = resolve; s.onerror = () => reject(new Error("could not load " + src));
      document.head.appendChild(s);
    });
  }

  function getVegaEmbed() {
    if (embedPromise) return embedPromise;
    embedPromise = new Promise((resolve, reject) => {
      if (typeof window.requirejs === "function") {
        const paths = {};
        for (const [k, v] of Object.entries(LIBS)) paths[k] = vendorURL() + v;
        window.requirejs.config({ paths });
        window.requirejs(["vega-embed"], resolve, reject);
      } else {
        loadScript(vendorURL() + LIBS["vega"] + ".js")
          .then(() => loadScript(vendorURL() + LIBS["vega-lite"] + ".js"))
          .then(() => loadScript(vendorURL() + LIBS["vega-embed"] + ".js"))
          .then(() => resolve(window.vegaEmbed), reject);
      }
    });
    return embedPromise;
  }

  function isDark() {
    // Documenter marks the theme with a class on <html>; read the page's text colour instead of
    // matching theme names: light text means a dark theme. (The body's background is transparent,
    // which reads as black in every theme.)
    const fg = getComputedStyle(document.body).color.match(/\d+/g);
    if (!fg) return false;
    const [r, g, b] = fg.map(Number);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b >= 128;
  }

  function resolveUrls(node) {
    if (Array.isArray(node)) return node.map(resolveUrls);
    if (node && typeof node === "object") {
      const out = {};
      for (const [k, v] of Object.entries(node)) {
        out[k] = k === "url" && typeof v === "string" && !/^[a-z]+:/i.test(v)
          ? baseURL() + "/" + v
          : resolveUrls(v);
      }
      return out;
    }
    return node;
  }

  // Named colours for the driver and car components (#181), one step per theme so
  // each mode keeps contrast against its own background: a spec writes "@driver",
  // "@car" or "@total" wherever a colour goes. Driver and car were checked as a
  // categorical pair with the dataviz validator (colour-blind separation, contrast
  // ≥ 3:1) on #ffffff and #1f2424; total is a neutral grey, the sum of the two.
  // WRC surfaces (#182): the first three slots of the dataviz reference palette, which pass every pair in
  // both modes; in light mode gravel and snow sit below 3:1 on white, so their lines carry direct labels.
  const COLORS = {
    light: { "@driver": "#6a4ce2", "@car": "#00967a", "@total": "#666666",
             "@tarmac": "#257de0", "@gravel": "#f47230", "@snow": "#00b894" },
    dark:  { "@driver": "#9887ef", "@car": "#00a888", "@total": "#a6a6a6",
             "@tarmac": "#338ced", "@gravel": "#e76624", "@snow": "#00a888" },
  };
  function resolveColors(node, colors) {
    if (Array.isArray(node)) return node.map((v) => resolveColors(v, colors));
    if (node && typeof node === "object") {
      const out = {};
      for (const [k, v] of Object.entries(node)) out[k] = resolveColors(v, colors);
      return out;
    }
    return typeof node === "string" && Object.prototype.hasOwnProperty.call(colors, node) ? colors[node] : node;
  }

  function render(fig) {
    const dark = isDark();
    const spec = Object.assign({ $schema: "https://vega.github.io/schema/vega-lite/v5.json" },
                               resolveColors(resolveUrls(fig.spec), COLORS[dark ? "dark" : "light"]));
    spec.config = Object.assign({ background: null, view: { stroke: null } }, spec.config || {});
    getVegaEmbed()
      .then((vegaEmbed) => vegaEmbed("#" + fig.id, spec, {
        theme: dark ? "dark" : undefined,
        actions: { export: true, source: false, compiled: false, editor: true },
        renderer: "svg",
      }))
      .catch((err) => {
        const el = document.getElementById(fig.id);
        if (el) el.textContent = "Figure failed to load: " + err;
      });
  }

  // figure containers fill the content column, so "container" widths fit it
  const style = document.createElement("style");
  style.textContent = ".diomedes-figure { width: 100%; margin: 1em 0; } .diomedes-figure .vega-embed { width: 100%; }";
  document.head.appendChild(style);

  function baseURL() { return typeof documenterBaseURL === "string" ? documenterBaseURL : "."; }

  function resolveDataLinks() {
    for (const a of document.querySelectorAll("a.diomedes-data[data-path]")) {
      a.href = baseURL() + "/" + a.dataset.path;
      a.setAttribute("download", a.dataset.path.split("/").pop());
    }
  }
  // statistics in the text, from the exported CSVs (no quoted fields in our exports)
  const csvCache = {};
  function loadCSV(path) {
    if (!csvCache[path]) {
      csvCache[path] = fetch(baseURL() + "/" + path).then(r => r.text()).then(text => {
        const [head, ...lines] = text.trim().split(/\r?\n/);
        const cols = head.split(",");
        return lines.map(l => { const v = l.split(","), o = {}; cols.forEach((c, i) => o[c] = v[i]); return o; });
      });
    }
    return csvCache[path];
  }
  // conditions joined by "&": col>=500, col==A (text) or col==2.5 (number)
  function passes(row, filter) {
    if (!filter) return true;
    return filter.split("&").every(cond => {
      const m = cond.trim().match(/^(\w+)\s*(>=|<=|>|<|==)\s*([\w.-]+)$/);
      if (!m) return false;
      if (m[2] === "==" && isNaN(Number(m[3]))) return row[m[1]] === m[3];
      const x = Number(row[m[1]]), y = Number(m[3]);
      return { ">=": x >= y, "<=": x <= y, ">": x > y, "<": x < y, "==": x == y }[m[2]];
    });
  }
  function stat(rows, el) {
    const x = rows.map(r => Number(r[el.dataset.x])), y = rows.map(r => Number(r[el.dataset.y]));
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
    switch (el.dataset.stat) {
      case "count": return rows.length;
      case "max": return Math.max(...x);
      case "min": return Math.min(...x);
      case "mean": return mean(x);
      case "corr": {
        const mx = mean(x), my = mean(y);
        let sxy = 0, sxx = 0, syy = 0;
        x.forEach((v, i) => { sxy += (v - mx) * (y[i] - my); sxx += (v - mx) ** 2; syy += (y[i] - my) ** 2; });
        return sxy / Math.sqrt(sxx * syy);
      }
    }
    return NaN;
  }
  function fill(el) {
    loadCSV(el.dataset.path).then(rows => {
      const v = stat(rows.filter(r => passes(r, el.dataset.filter)), el);
      const f = el.dataset.format || "2";
      el.textContent = !isFinite(v) ? "?" : f === "pct" ? Math.round(100 * v) + "%" : f === "int" ? String(Math.round(v)) : v.toFixed(Number(f));
      el.classList.add("diomedes-stat-filled");
    }).catch(() => { el.textContent = "?"; });
  }
  function onReady() {
    resolveDataLinks();
    document.querySelectorAll("span.diomedes-stat").forEach(fill);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", onReady);
  else onReady();

  window.diomedesFigure = function (id, spec) {
    const fig = { id, spec };
    figures.push(fig);
    if (document.readyState === "complete") render(fig);
    else window.addEventListener("load", () => render(fig));
  };

  // re-render on theme changes
  new MutationObserver(() => figures.forEach(render))
    .observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
})();
