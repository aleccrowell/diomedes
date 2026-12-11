"""Build reference/wrc/surfaces.csv and reference/wrc/stage_surfaces.csv (#82): each WRC round's surface,
2018–2026, and a per-stage surface for the rallies that mixed gravel and tarmac.

Sources:
  - Wikipedia's season articles ("<year> World Rally Championship", calendar table: Surface column and its
    footnotes), via scripts/wrc/wikipedia_calendar.py; the primary source for every round.
  - The WRC timing API's event `surfaces` field (data/cache/wrc, as fetched by WRCTiming), recorded beside it.
  - Per-stage surfaces of mixed rallies: the API's stage names, which carry "(gravel)" / "(asphalt)" for
    Rally Catalunya 2018 and 2019, checked against Wikipedia's "2018 Rally Catalunya" itinerary and the
    2019 season article's note (first leg gravel, second and third tarmac).

Run from the repository root after fetching the WRC data (`fetch_results(WRCTiming(), 2018:2026)`):

    python3 scripts/wrc/build_surfaces.py
"""
import csv, hashlib, json, os, re, sys, unicodedata

sys.path.insert(0, os.path.dirname(__file__))
from wikipedia_calendar import calendar  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CACHE = os.path.join(ROOT, "data", "cache", "wrc")
OUT = os.path.join(ROOT, "reference", "wrc")
BASE = "https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api"
SEASONS = range(2018, 2027)
STOP = {"rally", "rallye", "automobile", "de", "del", "of", "the", "wrc", "racc", "e", "87e", "88e", "89e",
        "ypf", "neste", "secto", "vodafone", "eko", "forum8", "dayinsure", "kennards", "hire", "delfi", "ueno", "bio", "automotive",
        "renties", "aci", "adac", "marmaris", "guanajuato", "jameel", "x", "-", "rallyracc"}


def api(path):
    f = os.path.join(CACHE, hashlib.sha1((BASE + path).encode()).hexdigest() + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def words(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()
    return {w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP}


def category(wiki):
    s = wiki.lower()
    if s.startswith("gravel"):
        return "gravel"
    if s.startswith("tarmac") or s.startswith("asphalt"):
        return "tarmac"
    if s.startswith("snow"):
        return "snow"
    return "mixed"


def main():
    seasons = {s["year"]: s for s in api("/seasons.json") if s["name"] == "World Rally Championship"}
    rows, stages, unmatched = [], [], []
    for year in SEASONS:
        wiki = calendar(year)
        det = api(f"/season-detail.json?seasonId={seasons[year]['seasonId']}")
        for rnd in sorted(det["seasonRounds"], key=lambda r: r["order"]):
            ev = api(f"/events/{rnd['eventId']}.json")
            name = ev["name"] if ev else rnd["event"]["name"]
            # the Wikipedia row sharing the most words with the event's name, fewest extra words breaking ties
            # (2021: "Arctic Rally Finland" and "Rally Finland")
            scored = sorted(((len(words(w[1]) & words(name)) - 0.1 * len(words(w[1]) - words(name)), w) for w in wiki),
                            key=lambda x: -x[0])
            hits = [scored[0][1]] if scored and scored[0][0] > 0 and (len(scored) == 1 or scored[1][0] < scored[0][0]) else []
            if len(hits) != 1:
                unmatched.append((year, rnd["order"], rnd["eventId"], name, [h[1] for h in hits]))
                continue
            _, wname, wsurf, wnote = hits[0]
            cat = category(wsurf)
            winter = cat == "mixed" and "snow" in wnote.lower() and "tarmac" in wnote.lower()
            split = False
            if cat == "mixed" and not winter:
                split = True                       # gravel and tarmac: per-stage surfaces below
            surface = "tarmac" if winter else ("mixed" if split else cat)
            rows.append(dict(season=year, round=rnd["order"], event_id=rnd["eventId"], event_name=name, surface=surface,
                             winter=winter, split=split, api_surfaces=(ev or {}).get("surfaces") or "",
                             wikipedia_surface=wsurf, wikipedia_note=wnote,
                             wikipedia_page=f"https://en.wikipedia.org/wiki/{year}_World_Rally_Championship"))
            if split:
                r = [x for x in ev["rallies"] if x["isMain"]] or ev["rallies"]
                it = api(f"/events/{rnd['eventId']}/itineraries/{r[0]['itineraryId']}.json")
                for leg in it["itineraryLegs"]:
                    for sec in leg["itinerarySections"]:
                        for st in sec["stages"]:
                            m = re.search(r"\((gravel|asphalt|tarmac)", st["name"], re.I)
                            if not m:
                                raise SystemExit(f"{year} {name} {st['code']}: no surface in the stage name '{st['name']}'")
                            stages.append(dict(season=year, event_id=rnd["eventId"], stage=st["code"], stage_name=st["name"],
                                               leg=leg["name"], surface="gravel" if m.group(1).lower() == "gravel" else "tarmac",
                                               source="WRC timing API stage name"))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "surfaces.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, "stage_surfaces.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stages[0].keys()))
        w.writeheader(); w.writerows(stages)
    print(f"{len(rows)} rounds, {len(stages)} stages of split rallies")
    for u in unmatched:
        print("not matched (cancelled, or no Wikipedia row):", u)


if __name__ == "__main__":
    main()
