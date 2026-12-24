"""Build reference/wrc/driver_ids.csv (#201): one id per person for the WRC timing API's driver ids.

The API issued every driver a new id for 2026 (none of that season's ids was used before), and a few drivers have
several ids in earlier seasons. This table maps each such id to the person's earliest one (`person_id`):
  - `name`: the same name (accents, case, hyphens and word order ignored) and the same country, or an equivalent code;
  - `manual`: checked by hand, for the reasons in MANUAL below.
Ids are merged only if the person never has two entries in one rally. People who share a name but aren't merged are
listed in SEPARATE; any other name with ids left apart is an error, so a new season's cases have to be decided.
Pairs with a surname and a co-driver in common (nicknames, short names) are printed unless they are in RELATED.
Reads the cached entry lists (data/cache/wrc); no requests.

    python3 scripts/wrc/build_driver_ids.py
"""
import collections, csv, hashlib, json, os, re, unicodedata

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CACHE = os.path.join(ROOT, "data", "cache", "wrc")
REF = os.path.join(ROOT, "reference", "wrc")
BASE = "https://p-p.redbull.com/rb-wrccom-lintegration-yv-prod/api"
TOP = {"WRC", "Rally1", "RC1", "R5", "Rally2", "RC2"}    # as Diomedes.WRC_TIERS
# codes for one country, and Russians entered as RAF, then as neutrals
SAME = {"CHI": "CHL", "KSA": "SAU", "POR": "PRT", "GRE": "GRC", "TAN": "TZA", "GER": "DEU", "AIN": "RAF"}
# id: (same person as id, why)
MANUAL = {
    10881: (602, "Enda McCormack, entered as USA in 2018 and IRL since"),
    17646: (8279, "Filippo Marchino, entered as ITA and USA; same co-driver (Ometto)"),
    14182: (7878, "Alexandros Tsouloftas, entered as CYP and GRC (Acropolis 2022 and 2023)"),
    5584: (11536, "Alejandro Mauro (Sánchez), same co-driver (Sanjuan)"),
    10459: (7438, "Amaanraj (Singh) Rai, same co-driver (Panesar)"),
    8790: (5947, "Daniel Alonso (Villarón), same co-driver (López)"),
    7296: (2148, "João (Fernando) Ramos, same co-driver (Janela)"),
    11238: (7876, "Lambros Athanas(s)oulas, same co-driver (Zakchaios)"),
    4885: (1262, "Ricardo Triviño (Bujalil), same co-driver (Martí)"),
    21789: (4776, "Fabrizio 'Fau' Zaldivar, same co-driver (Der Ohannesian); entered as both"),
    24682: (19650, "Miguel Ángel 'Miki' Zaldivar, the father (Sr.); his son Miguel is in both rallies"),
    24690: (19651, "Matías Domínguez (S.), same car model at the same rally a year later"),
    6119: (5315, "Pieter-Jan-Michiel (PJM) Cracco, same co-driver (Vermeulen)"),
    11239: (7878, "Alex(andros) Tsouloftas, same co-driver (Elia)"),
    14891: (8145, "Toni (Antonio) Forné, same co-driver (Coronado)"),
    7289: (4520, "Pepe (José María) López, same co-driver (Rozada)"),
}
# names shared by ids that stay apart
SEPARATE = {
    "francisco lopez": "a Spaniard (Catalunya 2019) and a Chilean (Chile 2019)",
    "jorge martinez": "a Chilean and a Peruvian, both in Rally Chile 2023-2025",
}

# different people who share a surname or first name, and a co-driver
RELATED = {
    frozenset(p) for p in (
        (8364, 21380), (4509, 8361), (834, 3077), (2126, 7288), (12832, 7289), (5563, 5631), (2497, 5210),
        (3260, 23116), (5141, 23108),
    )
}


def api(path):
    f = os.path.join(CACHE, hashlib.sha1((BASE + path).encode()).hexdigest() + ".json")
    if not os.path.exists(f):
        return None
    with open(f) as h:
        text = h.read()
    return json.loads(text) if text.strip() else None


def words(name):
    s = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c)).lower()
    return " ".join(sorted(re.findall(r"[a-z]+", s)))


def main():
    crew = collections.defaultdict(set)
    name, country, events, first = {}, collections.defaultdict(set), collections.defaultdict(set), {}
    with open(os.path.join(REF, "surfaces.csv")) as h:
        rounds = [(int(r["season"]), r["event_id"]) for r in csv.DictReader(h)]
    for season, ev in rounds:
        e = api(f"/events/{ev}.json")
        if not e:
            continue
        rally = next((r for r in e["rallies"] if r["isMain"]), e["rallies"][0])
        for x in api(f"/events/{ev}/rallies/{rally['rallyId']}/entries.json") or []:
            if (x.get("group") or {}).get("name") in TOP:
                d = x["driver"]
                i = d["personId"]
                name[i] = d["fullName"].strip()
                c = (d.get("country") or {}).get("iso3")
                country[i].add(SAME.get(c, c))
                events[i].add(ev)
                crew[i].add(words((x.get("codriver") or {}).get("fullName") or ""))
                first[i] = min(first.get(i, 9999), season)
    parent = {i: i for i in name}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    why = {}
    by_name = collections.defaultdict(list)
    for i in sorted(name, key=lambda i: (first[i], i)):
        by_name[words(name[i])].append(i)
    for (a, (b, reason)) in MANUAL.items():
        parent[root(a)] = root(b)
        why[a] = f"manual: {reason}"
    for ids in by_name.values():
        for k, i in enumerate(ids):
            for j in ids[:k]:
                if root(i) != root(j) and country[i] & country[j]:
                    parent[root(i)] = root(j)
                    why.setdefault(i, "name")
                    break
    people = collections.defaultdict(list)
    for i in name:
        people[root(i)].append(i)
    for ids in people.values():
        seen = collections.Counter(ev for i in ids for ev in events[i])
        assert max(seen.values()) == 1, f"{[(i, name[i]) for i in ids]} are in one rally together"
    for w, ids in by_name.items():
        key = " ".join(re.findall(r"[a-z]+", unicodedata.normalize("NFKD", name[ids[0]]).encode("ascii", "ignore").decode().lower()))
        assert len({root(i) for i in ids}) == 1 or key in SEPARATE, f"undecided: {[(i, name[i], country[i]) for i in ids]}"
    rows = []
    for ids in people.values():
        p = min(ids, key=lambda i: (first[i], i))
        rows += [(i, p, name[i], first[i], why.get(i, "name")) for i in ids if i != p]
    with open(os.path.join(REF, "driver_ids.csv"), "w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["driver_id", "person_id", "name", "first_season", "basis"])
        w.writerows(sorted(rows))
    for i in name:
        for j in name:
            if i < j and root(i) != root(j) and country[i] & country[j] and not events[i] & events[j] and \
                    set(words(name[i]).split()) & set(words(name[j]).split()) and (crew[i] & crew[j]) - {""} and \
                    not any({root(a), root(b)} == {root(i), root(j)} for a, b in RELATED):
                print("same person?", (i, name[i]), (j, name[j]), crew[i] & crew[j])
    new = [i for i in name if first[i] == 2026]
    print(f"{len(name)} ids, {len(people)} people, {len(rows)} ids mapped to an earlier one")
    print(f"2026: {len(new)} ids, {sum(r[3] == 2026 for r in rows)} of them people seen before")


if __name__ == "__main__":
    main()
