"""Per-lap conditions for the lap model (#116): tyre compound, track temperature, rainfall.

    python3 scripts/conditions/fetch_conditions.py [first-last]     # default 2021-<this year>

Writes data/conditions/lap_conditions.csv, one row per car per lap of each race:
    season, round, event_id, driver_number, lap, compound, tyre_age, lap_time_ms,
    track_temp, air_temp, rainfall, weather_n, source, neutral_frac, neutral, pit_out

Sources (neither needs an account; both are unofficial, so raw responses are cached):
- 2021-2022: FastF1 (https://docs.fastf1.dev), which reads the F1 live-timing archive from its
  own mirror. The official archive (livetiming.formula1.com/static) needs an F1 account
  (401/403 to plain requests, checked 2026-11-08), and the mirror only has 2021-2022.
  Cache: data/cache/fastf1.
- 2023 on: OpenF1 (https://openf1.org) laps, stints and weather. Free without a key except
  while a session is live; ~30 requests a minute (429 past that). Cache: data/cache/openf1.
- Race rounds and dates: Jolpica (the source of the lap times the model uses), so event_id
  matches `fetch_laps`'s ("<season>-<round, 2 digits>").

Weather comes about once a minute. A lap gets the mean track and air temperature of the
samples inside its time window and rainfall 1 if any of them shows rain (`weather_n` samples);
with none inside, the sample nearest the lap's midpoint (weather_n = 0). `compound` is the
source's label (SOFT, MEDIUM, HARD, INTERMEDIATE, WET; UNKNOWN or empty when not known);
SOFT/MEDIUM/HARD are relative to the race's allocation. `tyre_age` is the tyre's laps
including those it had done before the stint (as the source counts them).

Neutralisations (#210): both sources give the times a safety car, VSC or red flag started and the track was declared
clear again. `neutral_frac` is the share of the car's own lap inside such a period, `neutral` 1 where that is over
NEUTRAL_SHARE. It is per car: a lapped car meets the safety car on a different lap number from the leader.
`pit_out` is 1 on a lap that began in the pit lane, from the timing itself; recorded tyre changes are checked against
it (`align_stints`: Miami and Belgium 2025).
Laps missing from OpenF1 (Miami 2025 lacks laps 2 to about 25) get their times from Jolpica's.

Needs: pip install fastf1 (3.9 tested), run from the repository root.
"""
import bisect
import csv
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "data", "cache")
OUT = os.path.join(ROOT, "data", "conditions", "lap_conditions.csv")
FIELDS = ["season", "round", "event_id", "driver_number", "lap", "compound", "tyre_age", "lap_time_ms",
          "track_temp", "air_temp", "rainfall", "weather_n", "source", "neutral_frac", "neutral", "pit_out"]
NEUTRAL_SHARE = 0.05
FASTF1_SEASONS = range(2021, 2023)      # the FastF1 mirror's seasons; OpenF1 from 2023


def log(*a):
    print(*a, flush=True)


def get_json(url, path, min_interval):
    """GET url as JSON, cached at path; backs off on 429/5xx."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    delay = 5.0
    for attempt in range(8):
        time.sleep(min_interval)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Diomedes (github.com/aleccrowell/diomedes)"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(data, f)
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 429 or e.code >= 500:
                log(f"  HTTP {e.code} for {url}; retrying in {delay:.0f}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            log(f"  {e} for {url}; retrying in {delay:.0f}s")
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError(f"giving up on {url}")


def jolpica_races(season):
    url = f"https://api.jolpi.ca/ergast/f1/{season}/races.json?limit=100"
    d = get_json(url, os.path.join(CACHE, "openf1", f"jolpica_races_{season}.json"), 0.5)
    return [(int(r["round"]), dt.date.fromisoformat(r["date"])) for r in d["MRData"]["RaceTable"]["Races"]]


def lap_weather(t0, t1, wt, wrows):
    """Mean temperatures and any rain over the samples with time in [t0, t1] (seconds); else the nearest."""
    if t0 is None or not wt:
        return (math.nan, math.nan, math.nan, 0)
    if t1 is None or t1 < t0:
        t1 = t0
    i, j = bisect.bisect_left(wt, t0), bisect.bisect_right(wt, t1)
    sel = wrows[i:j]
    if sel:
        tt = [w[0] for w in sel if not math.isnan(w[0])]
        at = [w[1] for w in sel if not math.isnan(w[1])]
        return (sum(tt) / len(tt) if tt else math.nan, sum(at) / len(at) if at else math.nan,
                float(max(w[2] for w in sel)), len(sel))
    mid = (t0 + t1) / 2
    k = bisect.bisect_left(wt, mid)
    cand = [c for c in (k - 1, k) if 0 <= c < len(wt)]
    c = min(cand, key=lambda c: abs(wt[c] - mid))
    return (*wrows[c], 0)


# ---- neutralisations and stints, the same for both sources ----------------------------------
def neutral_periods(events):
    """[(start, end)] from `events`, time-ordered (time, kind): kind "on" when a safety car or VSC is deployed or a red
    flag shown, "off" when the track is clear again. A period without an end runs to the finish."""
    out, open_ = [], None
    for t, kind in sorted(events):
        if kind == "on":
            open_ = t if open_ is None else open_
        elif open_ is not None:
            out.append((open_, t)); open_ = None
    if open_ is not None:
        out.append((open_, math.inf))
    return out


def neutral_share(t0, t1, periods):
    """Share of the lap from t0 to t1 (seconds) inside the neutral periods; nan without lap times."""
    if t0 is None or t1 is None or t1 <= t0:
        return math.nan
    return sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in periods) / (t1 - t0)


# Races whose tyre record runs one stop ahead: the stints are right in order, and each begins at the next pit exit.
# Belgium 2025: a wet start behind the safety car, on intermediates until the stops on laps 11-13; the slicks fitted
# there were entered from lap 2.
STINTS_ONE_STOP_AHEAD = {"2025-13"}


def align_stints(laps, eid):
    """One car's tyre stints against its pit exits. `laps`: the car's rows (dicts), changed in place.

    A recorded tyre change within a lap of a pit exit is right. Between two such changes, others move to the pit
    exits if there are as many of them (Miami 2025: changes entered at lap 33 for stops on laps 25-29). A change in
    the first 3 laps without a pit exit is a tyre fitted before the start: the car had it from lap 1. Any other
    stays (tyres changed under a red flag). Returns the changes made, as (kind, recorded lap, lap used)."""
    laps.sort(key=lambda x: x["lap"])
    known = [x for x in laps if x["compound"]]
    if not known:
        return []
    starts = [b for a, b in zip(known, known[1:])
              if b["compound"] != a["compound"] or b["tyre_age"] < a["tyre_age"]]
    exits = [x["lap"] for x in laps if x["pit_out"] and x["lap"] > 1]
    stints = [(known[0]["lap"], known[0]["compound"], known[0]["tyre_age"])] + \
             [(x["lap"], x["compound"], x["tyre_age"]) for x in starts]
    moves = []
    if eid in STINTS_ONE_STOP_AHEAD:
        new = [stints[0]] + [(e, c, a) for e, (_, c, a) in zip(exits, stints[1:])]
        moves = [("order", a[0], b[0]) for a, b in zip(stints[1:], new[1:]) if a[0] != b[0]]
    else:
        fixed = [0] + [x["lap"] for x in starts if any(abs(x["lap"] - e) <= 1 for e in exits)] + [10**6]
        new = [stints[0]]
        for lo, hi in zip(fixed, fixed[1:]):
            loose = [s for s in stints[1:] if lo < s[0] < hi]
            free = [e for e in exits if lo + 1 < e < hi - 1]
            for k, (l, c, a) in enumerate(loose):
                if len(free) == len(loose):
                    new.append((free[k], c, a)); moves.append(("moved", l, free[k]))
                elif l <= 3:                                # fitted before the start: replaces what came before
                    new = [(stints[0][0], c, a)]; moves.append(("start", l, 1))
                else:
                    new.append((l, c, a))
            new += [s for s in stints[1:] if s[0] == hi]
    if moves:
        for x in laps:
            on = [s for s in new if s[0] <= x["lap"]]
            if on:
                l, c, a = on[-1]
                x["compound"], x["tyre_age"] = c, a + x["lap"] - l
    return moves


def finish_race(out, periods, eid):
    """Neutral share and stints of a race's rows, from their lap windows (`t0`, `t1`, dropped here)."""
    for x in out:
        x["neutral_frac"] = neutral_share(x.pop("t0"), x.pop("t1"), periods)
        x["neutral"] = int(x["neutral_frac"] > NEUTRAL_SHARE)
    cars = {}
    for x in out:
        cars.setdefault(x["driver_number"], []).append(x)
    moves = {n: m for n, v in cars.items() if (m := align_stints(v, eid))}
    if moves:
        log(f"  {eid} tyre changes corrected (car: kind, recorded lap, lap used): {moves}")
    return out


def fnum(x):
    try:
        v = float(x)
        return v if not math.isnan(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


# ---- 2021-2022: FastF1 ---------------------------------------------------------------------
def fastf1_race(season, rnd):
    import fastf1
    s = fastf1.get_session(season, rnd, "R")
    s.load(laps=True, weather=True, telemetry=False, messages=False)
    w = s.weather_data.sort_values("Time")
    wt = [x.total_seconds() for x in w["Time"]]
    wrows = [(fnum(a), fnum(b), float(bool(c))) for a, b, c in zip(w["TrackTemp"], w["AirTemp"], w["Rainfall"])]
    # track status: 1 clear, 2 yellow, 4 safety car, 5 red flag, 6 VSC deployed, 7 VSC ending
    ts_ = [(t.total_seconds(), str(c)) for t, c in zip(s.track_status["Time"], s.track_status["Status"])]
    periods = neutral_periods([(t, "on" if c in "456" else "off") for t, c in ts_ if c in "1456"])
    sec = lambda v: v.total_seconds() if v == v else None
    out = []
    for _, r in s.laps.iterrows():
        t0, lt = sec(r["LapStartTime"]), sec(r["LapTime"])
        t1 = t0 + lt if t0 is not None and lt is not None else sec(r["Time"])
        tt, at, rain, n = lap_weather(t0, t1, wt, wrows)
        comp = r["Compound"] if isinstance(r["Compound"], str) and r["Compound"] not in ("nan", "None") else ""
        out.append(dict(driver_number=int(r["DriverNumber"]), lap=int(r["LapNumber"]), compound=comp,
                        tyre_age=fnum(r["TyreLife"]), lap_time_ms=lt * 1000 if lt is not None else math.nan,
                        track_temp=tt, air_temp=at, rainfall=rain, weather_n=n, source="fastf1",
                        pit_out=int(sec(r["PitOutTime"]) is not None), t0=t0, t1=t1))
    return finish_race(out, periods, f"{season}-{rnd:02d}")


# ---- 2023 on: OpenF1 -----------------------------------------------------------------------
OPENF1 = "https://api.openf1.org/v1"


def openf1(endpoint, query, name):
    return get_json(f"{OPENF1}/{endpoint}?{query}", os.path.join(CACHE, "openf1", f"{name}.json"), 2.1)


def ts(s):
    return dt.datetime.fromisoformat(s).timestamp() if s else None


def openf1_sessions(season):
    s = openf1("sessions", f"year={season}&session_name=Race", f"sessions_{season}_race") or []
    return [x for x in s if not x.get("is_cancelled")]


def message_events(msgs):
    """(time, "on"/"off") from OpenF1's race-control messages. The flag field is read, not the text: "RED FLAG" is
    also part of "CHEQUERED FLAG". Messages after the chequered flag don't count."""
    out = []
    for m in sorted(msgs, key=lambda x: x["date"]):
        msg = (m.get("message") or "").upper()
        if m.get("flag") == "CHEQUERED":
            break
        if m.get("flag") == "RED" or (m.get("category") == "SafetyCar" and "DEPLOYED" in msg):
            out.append((ts(m["date"]), "on"))
        elif m.get("flag") == "CLEAR" and m.get("scope") == "Track":
            out.append((ts(m["date"]), "off"))
    return out


def jolpica_lap_times(season, rnd):
    """{driver_number: [lap time (s), ...]} from the Jolpica responses `fetch_laps` cached (none fetched here)."""
    def page(path, offset):
        url = f"https://api.jolpi.ca/ergast/f1/{path}.json?limit=100&offset={offset}"
        f = os.path.join(CACHE, "jolpica", hashlib.sha1(url.encode()).hexdigest() + ".json")
        return json.load(open(f))["MRData"] if os.path.exists(f) else None
    def races(path):
        off, total = 0, 1
        while off < total:
            d = page(path, off)
            if d is None:
                return
            total = int(d["total"])
            yield from d["RaceTable"]["Races"]
            off += 100
    num = {x["Driver"]["driverId"]: int(x["number"]) for r in races(f"{season}/results") if int(r["round"]) == rnd
           for x in r["Results"]}
    laps = {}
    for r in races(f"{season}/{rnd}/laps"):
        for L in r["Laps"]:
            for t in L["Timings"]:
                p = [float(x) for x in t["time"].split(":")]
                laps.setdefault(num.get(t["driverId"]), {})[int(L["number"])] = sum(x * 60**k for k, x in enumerate(reversed(p)))
    return laps


def openf1_race(key, season, rnd):
    laps = openf1("laps", f"session_key={key}", f"laps_{key}") or []
    periods = neutral_periods(message_events(openf1("race_control", f"session_key={key}", f"race_control_{key}") or []))
    stints = openf1("stints", f"session_key={key}", f"stints_{key}") or []
    weather = sorted(openf1("weather", f"session_key={key}", f"weather_{key}") or [], key=lambda w: w["date"])
    wt = [ts(w["date"]) for w in weather]
    wrows = [(fnum(w.get("track_temperature")), fnum(w.get("air_temperature")), float(bool(w.get("rainfall"))))
             for w in weather]
    tyre = {}
    for st in stints:
        if st.get("lap_start") is None or st.get("lap_end") is None:
            continue
        for L in range(st["lap_start"], st["lap_end"] + 1):
            age0 = st.get("tyre_age_at_start")
            tyre.setdefault((st["driver_number"], L),
                            (st.get("compound") or "", age0 + (L - st["lap_start"]) + 1 if age0 is not None else math.nan))
    # each car's laps: start and time; laps OpenF1 lacks are placed from its next one with Jolpica's lap times
    cars = {}
    for r in laps:
        cars.setdefault(int(r["driver_number"]), {})[int(r["lap_number"])] = (
            ts(r.get("date_start")), r.get("lap_duration"), int(bool(r.get("is_pit_out_lap"))))
    jol = jolpica_lap_times(season, rnd)
    out, filled = [], 0
    for n, v in cars.items():
        for L in sorted(set(v) | set(jol.get(n, {})), reverse=True):
            t0, lt, po = v.get(L, (None, None, 0))
            lt = lt if lt is not None else jol.get(n, {}).get(L)
            nxt = v.get(L + 1, (None,))[0]
            if t0 is None and nxt is not None and lt is not None:
                t0 = nxt - lt
            filled += L not in v
            v[L] = (t0, lt, po)
        for L, (t0, lt, po) in sorted(v.items()):
            t1 = t0 + lt if t0 is not None and lt is not None else v.get(L + 1, (None,))[0]
            tt, at, rain, k = lap_weather(t0, t1, wt, wrows)
            comp, age = tyre.get((n, L), ("", math.nan))
            out.append(dict(driver_number=n, lap=L, compound=comp, tyre_age=age,
                            lap_time_ms=lt * 1000 if lt is not None else math.nan, track_temp=tt, air_temp=at,
                            rainfall=rain, weather_n=k, source="openf1", pit_out=po, t0=t0, t1=t1))
    if filled:
        log(f"  {season}-{rnd:02d}: {filled} laps missing from OpenF1 placed from Jolpica's lap times")
    return finish_race(out, periods, f"{season}-{rnd:02d}")


def main():
    first, last = 2021, dt.date.today().year
    if len(sys.argv) > 1:
        first, last = map(int, sys.argv[1].split("-"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if any(s in FASTF1_SEASONS for s in range(first, last + 1)):
        import fastf1
        os.makedirs(os.path.join(CACHE, "fastf1"), exist_ok=True)
        fastf1.Cache.enable_cache(os.path.join(CACHE, "fastf1"))
        fastf1.set_log_level("ERROR")
    rows, missing = [], []
    today = dt.date.today()
    for season in range(first, last + 1):
        races = [(r, d) for r, d in jolpica_races(season) if d < today]
        sess = openf1_sessions(season) if season not in FASTF1_SEASONS else []
        for rnd, date in races:
            eid = f"{season}-{rnd:02d}"
            t = time.time()
            try:
                if season in FASTF1_SEASONS:
                    laps = fastf1_race(season, rnd)
                else:
                    # the OpenF1 race session within a day of Jolpica's (local) race date
                    m = [x for x in sess if abs((dt.datetime.fromisoformat(x["date_start"]).date() - date).days) <= 1]
                    if len(m) != 1:
                        raise RuntimeError(f"{len(m)} OpenF1 race sessions near {date}")
                    laps = openf1_race(m[0]["session_key"], season, rnd)
            except Exception as e:
                log(f"{eid} FAILED: {type(e).__name__}: {str(e)[:200]}")
                missing.append(eid)
                continue
            if not laps:
                log(f"{eid} no laps")
                missing.append(eid)
                continue
            for x in laps:
                rows.append(dict(season=season, round=rnd, event_id=eid, **x))
            known = sum(1 for x in laps if x["compound"] not in ("", "UNKNOWN", "TEST_UNKNOWN"))
            wet = sum(1 for x in laps if x["compound"] in ("INTERMEDIATE", "WET"))
            log(f"{eid} {len(laps):5d} laps, compound known {known / len(laps):.2f}, inter/wet {wet / len(laps):.2f}, "
                f"rain laps {sum(x['rainfall'] == 1 for x in laps)}, ({time.time() - t:.0f}s)")
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
    log(f"wrote {len(rows)} laps to {OUT}; races without data: {', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
