"""Build reference/wrc/birth_dates.csv (#82): birth dates of the WRC drivers in the fitted data (top two tiers,
2018–2026), for the career slopes and an age curve. The timing API has no birth dates.

Sources, in order (Wikidata is CC0; each row records its item and how it was matched):
  1. Wikidata, everyone with occupation rally driver (Q10842936) and a birth date (P569), matched on the
     driver's name (accents, case and hyphens ignored; English label or alias). A name matching two people is
     left out (`ambiguous` in the log).
  1b. For the unmatched: Wikidata humans whose label or alias is exactly one of a few spellings of the name (in
     the main entrants' languages) and who are drivers by their statements (occupation rally / racing driver or
     co-driver; sport rallying / motorsport) or English description, with a day-precision birth date.
  2. For every driver still unmatched: Wikidata's name search (wbsearchentities, a few spellings), keeping a
     human (P31 Q5) with a day-precision birth date who is a driver by Wikidata's own statements (occupation
     rally / racing driver or co-driver, or sport rallying / motorsport) or by the item's English description.
     Several such candidates for one driver is left out (`ambiguous`).
A Wikidata person matched to more than one driver is left out for all of them.
  3. Hand-checked rows in reference/wrc/birth_dates_manual.csv (driver_id, birth_date, wikidata, evidence, source), which win.
     `evidence` is "confirmed" (an official page, or two sites that agree) "single" (one source, none against it),
     "disputed" (sources differ within one year; the better-supported date) or "approximate" (only the year or
     month is known: 1 July, or the 15th).
Responses are cached under data/cache/wikidata/; requests are spaced REQUEST_GAP seconds apart and back off
on HTTP 429.

    python3 scripts/wrc/build_birth_dates.py
"""
import collections, csv, hashlib, json, os, re, sys, time, unicodedata, urllib.error, urllib.parse, urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
WRC_CACHE = os.path.join(ROOT, "data", "cache", "wrc")
WD_CACHE = os.path.join(ROOT, "data", "cache", "wikidata")
OUT = os.path.join(ROOT, "reference", "wrc")
BASE = "https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api"
UA = {"User-Agent": "diomedes-research/0.1 (rally data; reference table build)", "Accept": "application/json"}
MIN_SEARCH = 1           # search every unmatched driver (most are occasional Rally2 entrants)
REQUEST_GAP = 3.0
TIERS = {"WRC": "Rally1", "Rally1": "Rally1", "RC1": "Rally1", "Rally2": "Rally2", "R5": "Rally2", "RC2": "Rally2"}   # as Diomedes.WRC_TIERS
DRIVER_WORDS = ("rally", "racing driver", "racer", "co-driver", "motorsport", "racing")
# occupations rally driver, racing driver, co-driver; sports rallying, motorsport, auto racing
DRIVER_OCCUPATIONS = {"Q10842936", "Q378622", "Q47528017"}
MOTOR_SPORTS = {"Q190576", "Q5367", "Q5386"}


# one id per person (#201)
with open(os.path.join(ROOT, "reference", "wrc", "driver_ids.csv"), encoding="utf-8") as _f:
    PERSON = {r["driver_id"]: r["person_id"] for r in csv.DictReader(_f)}


def api(path):
    f = os.path.join(WRC_CACHE, hashlib.sha1((BASE + path).encode()).hexdigest() + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


_last = [0.0]
def fetch(url, data=None):
    """GET `url` (or POST `data`, a dict, for long SPARQL queries), cached by URL and body."""
    os.makedirs(WD_CACHE, exist_ok=True)
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    f = os.path.join(WD_CACHE, hashlib.sha1(url.encode() + (body or b"")).hexdigest() + ".json")
    if os.path.exists(f):
        return json.load(open(f))
    for attempt in range(6):
        time.sleep(max(0.0, REQUEST_GAP - (time.time() - _last[0])))
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=UA), timeout=120) as r:
                data = r.read()
            open(f, "wb").write(data)
            return json.loads(data)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            wait = int(e.headers.get("Retry-After") or 30 * (attempt + 1))
            print(f"  429: waiting {wait} s", file=sys.stderr)
            time.sleep(wait)
    raise SystemExit("Wikidata kept refusing (429); run again later")


def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s.replace("-", " ").replace(".", "")).strip()


def drivers():
    """Top-tier drivers 2018–2026 from the cached WRC data: id -> (first, last, full, country, completed times)."""
    seasons = {s["year"]: s for s in api("/seasons.json") if s["name"] == "World Rally Championship"}
    info, n = {}, collections.Counter()
    for year in range(2018, 2027):
        det = api(f"/season-detail.json?seasonId={seasons[year]['seasonId']}")
        for rnd in det["seasonRounds"]:
            ev = api(f"/events/{rnd['eventId']}.json")
            if not ev:
                continue
            r = ([x for x in ev["rallies"] if x["isMain"]] or ev["rallies"])[0]
            ents = api(f"/events/{rnd['eventId']}/rallies/{r['rallyId']}/entries.json") or []
            it = api(f"/events/{rnd['eventId']}/itineraries/{r['itineraryId']}.json")
            tier = {}
            for e in ents:
                g = (e.get("group") or {}).get("name")
                if g in TIERS and not (g == "WRC" and year >= 2022):
                    d = e["driver"]
                    pid = PERSON.get(str(e["driverId"]), str(e["driverId"]))
                    tier[e["entryId"]] = pid
                    info[pid] = (d.get("firstName") or "", d.get("lastName") or "", d.get("fullName") or "",
                                                (d.get("country") or {}).get("name", ""))
            if not it:
                continue
            for leg in it["itineraryLegs"]:
                for sec in leg["itinerarySections"]:
                    for st in sec["stages"]:
                        if st["status"] != "Completed":
                            continue
                        for t in api(f"/events/{rnd['eventId']}/stages/{st['stageId']}/stagetimes.json?rallyId={r['rallyId']}") or []:
                            if t["entryId"] in tier and t["status"] == "Completed" and t.get("source") == "Default":
                                n[tier[t["entryId"]]] += 1
    return info, n


def sparql_index():
    """Name -> {(item, birth date)}: everyone with occupation rally driver (Q10842936) and a birth date, by English
    label and alias (one light query)."""
    q = ('SELECT ?p ?pLabel ?b (GROUP_CONCAT(DISTINCT ?alias; separator="|") AS ?als) WHERE { '
         '?p wdt:P106 wd:Q10842936; wdt:P569 ?b. OPTIONAL { ?p skos:altLabel ?alias FILTER(LANG(?alias)="en") } '
         'SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } } GROUP BY ?p ?pLabel ?b')
    res = fetch("https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": q, "format": "json"}))
    idx = collections.defaultdict(set)
    for b in res["results"]["bindings"]:
        labs = [b["pLabel"]["value"]] + [a for a in b.get("als", {}).get("value", "").split("|") if a]
        for l in labs:
            idx[norm(l)].add((b["p"]["value"].rsplit("/", 1)[-1], b["b"]["value"][:10]))
    return idx


def by_exact_names(names):
    """norm(name) -> {(item, birth date)} for humans whose label or alias is exactly one of `names` (a few
    spellings, several languages), who are drivers by their statements or description, with a day-precision birth
    date. Uses the label index, so each query of ~80 names is light."""
    langs = ["en", "fr", "de", "es", "it", "fi", "pl", "cs"]
    out = collections.defaultdict(set)
    names = sorted(set(names))
    for k in range(0, len(names), 80):
        vals = " ".join(json.dumps(n) + "@" + l for n in names[k:k + 80] for l in langs)
        q = ('SELECT DISTINCT ?p ?b ?name ?desc WHERE { VALUES ?name { ' + vals + ' } '
             '{ ?p rdfs:label ?name } UNION { ?p skos:altLabel ?name } ?p wdt:P31 wd:Q5; p:P569/psv:P569 ?bv. '
             '?bv wikibase:timeValue ?b; wikibase:timePrecision ?pr. FILTER(?pr >= 11) '
             'OPTIONAL { ?p schema:description ?desc FILTER(LANG(?desc) = "en") } '
             'OPTIONAL { ?p wdt:P106 ?o } OPTIONAL { ?p wdt:P641 ?s } '
             'FILTER(?o IN (wd:Q10842936, wd:Q378622, wd:Q47528017) || ?s IN (wd:Q190576, wd:Q5367, wd:Q5386) || '
             'REGEX(LCASE(STR(?desc)), "rally|racing|racer|motorsport")) }')
        res = fetch("https://query.wikidata.org/sparql", {"query": q, "format": "json"})
        for b in res["results"]["bindings"]:
            out[norm(b["name"]["value"])].add((b["p"]["value"].rsplit("/", 1)[-1], b["b"]["value"][:10]))
    return out


def search(name):
    """Wikidata items for a name whose description reads as a driver, with a birth date: [(qid, date, description)]."""
    out = []
    res = fetch("https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "wbsearchentities", "search": name, "language": "en", "type": "item", "limit": 7, "format": "json"}))
    hits = res.get("search", [])
    if not hits:
        return out
    # every candidate's statements in one request (wbgetentities takes up to 50 ids)
    ents = fetch("https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "wbgetentities", "ids": "|".join(r["id"] for r in hits), "props": "claims", "format": "json"}))["entities"]
    for r in hits:
        desc = (r.get("description") or "").lower()
        cl = ents.get(r["id"], {}).get("claims", {})
        ids = lambda p: {c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") for c in cl.get(p, [])
                         if isinstance(c["mainsnak"].get("datavalue", {}).get("value"), dict)}
        if "Q5" not in ids("P31"):
            continue
        if not (ids("P106") & DRIVER_OCCUPATIONS or ids("P641") & MOTOR_SPORTS or any(w in desc for w in DRIVER_WORDS)):
            continue
        b = cl.get("P569")
        if b and "datavalue" in b[0]["mainsnak"]:
            t = b[0]["mainsnak"]["datavalue"]["value"]
            if t.get("precision", 11) >= 11:                       # day precision only
                out.append((r["id"], t["time"][1:11], r.get("description") or ""))
    return out


def main():
    info, n = drivers()
    idx = sparql_index()
    rows, ambiguous = {}, []
    for did, (fn, ln, full, country) in info.items():
        hits = idx.get(norm(f"{fn} {ln}"), set()) | idx.get(norm(full), set())
        if len(hits) == 1:
            q, b = next(iter(hits))
            rows[did] = dict(birth_date=b, wikidata=q, method="Wikidata drivers, name")
        elif len(hits) > 1:
            ambiguous.append((full, sorted(hits)))
    # exact names of the unmatched, several spellings (the API writes surnames in capitals)
    def spellings(d):
        fn, ln, full, _ = info[d]
        return {f"{fn} {ln.title()}", full.title(), f"{fn.split()[0]} {ln.title()}" if fn.split() else full.title()}
    left = [d for d in info if d not in rows]
    ex = by_exact_names([s_ for d in left for s_ in spellings(d)])
    for d in left:
        hits = set().union(*(ex.get(norm(s_), set()) for s_ in spellings(d)))
        if len(hits) == 1:
            q, b = next(iter(hits))
            rows[d] = dict(birth_date=b, wikidata=q, method="Wikidata drivers, exact name")
        elif len(hits) > 1:
            ambiguous.append((info[d][2], sorted(hits)))
    print(f"after exact names: {len(rows)} matched", file=sys.stderr)
    todo = sorted((d for d in info if d not in rows and n[d] >= MIN_SEARCH), key=lambda d: -n[d])
    print(f"{len(info)} drivers; matched by name {len(rows)}; searching {len(todo)} with ≥ {MIN_SEARCH} stage times", file=sys.stderr)
    for d in todo:
        fn, ln, full, country = info[d]
        names = list(dict.fromkeys([f"{fn} {ln.title()}", full.title(), f"{fn} {ln}", f"{fn.split()[0]} {ln.title()}" if fn.split() else full]))
        found = []
        for nm in names:
            found = search(nm)
            if found:
                break
        qs = {q for q, _, _ in found}
        if len(qs) == 1:
            q, b, desc = found[0]
            rows[d] = dict(birth_date=b, wikidata=q, method=f"Wikidata search: {desc}")
        elif len(qs) > 1:
            ambiguous.append((full, sorted(qs)))
    # one Wikidata person matched to several drivers is wrong for at least one of them (namesakes, father and son):
    # all are left out unless a hand-checked row settles them
    uses = collections.Counter(r["wikidata"] for r in rows.values())
    for d in [d for d in rows if uses[rows[d]["wikidata"]] > 1]:
        ambiguous.append((info[d][2], [(rows[d]["wikidata"], "also matched to another driver")]))
        del rows[d]
    man = os.path.join(OUT, "birth_dates_manual.csv")
    if os.path.exists(man):
        for r in csv.DictReader(open(man)):
            rows[r["driver_id"]] = dict(birth_date=r["birth_date"], wikidata=r["wikidata"], method=f"manual: {r['source']}",
                                        evidence=r["evidence"])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "birth_dates.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["driver_id", "name", "country", "stage_times", "birth_date", "evidence", "wikidata", "method"])
        for d in sorted(info, key=lambda d: -n[d]):
            if d in rows:
                fn, ln, full, country = info[d]
                w.writerow([d, full, country, n[d], rows[d]["birth_date"], rows[d].get("evidence", "wikidata"),
                            rows[d]["wikidata"], rows[d]["method"]])
    for k in (1, 100, 300, 1000):
        ds = [d for d in info if n[d] >= k]
        m = [d for d in ds if d in rows]
        print(f"≥ {k:4d} stage times: {len(m)} of {len(ds)} drivers, {100 * sum(n[d] for d in m) / max(1, sum(n[d] for d in ds)):.0f}% of their times")
    print("ambiguous:", ambiguous)
    print("unmatched with ≥ 300:", [info[d][2] for d in info if n[d] >= 300 and d not in rows])


if __name__ == "__main__":
    main()
