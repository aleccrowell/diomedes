"""WRC calendars 2018–2026 from the English Wikipedia season articles ("<year> World Rally Championship",
calendar table): round, rally, surface and the surface's footnote. Responses are cached under
data/cache/wikipedia/. Prints a TSV (round, rally, surface, note) per season; used by build_surfaces.jl.

    python3 scripts/wrc/wikipedia_calendar.py 2018 2026 > /tmp/calendar.tsv
"""
import json, os, re, sys, time, urllib.parse, urllib.request

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cache", "wikipedia")
UA = {"User-Agent": "diomedes-research/0.1 (rally data; reference table build)"}


def wikitext(page):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, re.sub(r"\W+", "_", page) + ".json")
    if not os.path.exists(path):
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "parse", "page": page, "prop": "wikitext", "format": "json", "redirects": 1})
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            data = r.read()
        open(path, "wb").write(data)
        time.sleep(2)
    return json.load(open(path))["parse"]["wikitext"]["*"]


def link_text(s):
    m = re.search(r"\[\[([^|\]]+)(?:\|([^\]]+))?\]\]", s)
    return (m.group(2) or m.group(1)).strip() if m else s.strip()


def strip_markup(s):
    s = re.sub(r"\{\{efn[^{}]*(\{\{[^{}]*\}\}[^{}]*)*\}\}", "", s)
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"\{\{nowrap\|([^}]*)\}\}", r"\1", s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"^\s*(align|style)=[^|]*\|", "", s)
    return s.strip()


def efn(s):
    m = re.search(r"\{\{efn\|(?:name=[^|]*\|)?(.*)\}\}", s)
    return strip_markup(m.group(1)) if m else ""


def calendar(year):
    t = wikitext(f"{year} World Rally Championship")
    i = t.find("==Calendar==")
    if i < 0:
        i = t.find("== Calendar ==")
    j = t.find("|}", i)
    table = t[i:j]
    rows = re.split(r"\n\|-", table)
    out = []
    for r in rows:
        m = re.search(r"\n!\s*(\d+)\s*\n", "\n" + r.strip("\n") + "\n")
        if not m:
            continue
        cells = [c for c in re.split(r"\n\|", "\n" + r.split("\n", 1)[1]) if c.strip()] if "\n" in r else []
        # cells: start, finish, rally, headquarters, surface, stages, distance (some seasons lack stages/distance)
        rally = next((c for c in cells if "flagicon" in c), "")
        surf_i = [k for k, c in enumerate(cells) if re.search(r"(Gravel|Tarmac|Asphalt|Snow|Mixed|Ice)", strip_markup(c))]
        if not surf_i:
            continue
        sc = cells[surf_i[0]]
        out.append((int(m.group(1)), link_text(rally.split("}}", 1)[-1]), strip_markup(sc), efn(sc)))
    return out


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    print("season\tround\trally\tsurface\tnote")
    for y in range(a, b + 1):
        for rnd, rally, surf, note in calendar(y):
            print(f"{y}\t{rnd}\t{rally}\t{surf}\t{note}")
