# WRC reference tables

Rally covariates the WRC timing API lacks or records unevenly
([#82](https://github.com/aleccrowell/diomedes/issues/82)): each round's surface, and drivers' birth dates.
Both are built by scripts in `scripts/wrc/` from cached responses (`data/cache/wrc`, `data/cache/wikipedia`,
`data/cache/wikidata`). Fetch the WRC data first (`fetch_results(WRCTiming(), 2018:2026)`).

## `surfaces.csv`: each WRC round's surface, 2018–2026 (generated)

`python3 scripts/wrc/build_surfaces.py`, one row per round of the API's calendar (`event_id` as in the
timing API).

- **Source:** the English Wikipedia season articles ("2018 World Rally Championship" … "2026 …", calendar table,
  Surface column and its footnotes). The API's own `surfaces` field is kept beside it (`api_surfaces`). It is
  blank for 12 events and inconsistently labelled ("Asphalt" for tarmac; "Snow, Ice", "Tarmac & Ice", …).
- **Matching:** rounds are matched to Wikipedia's rows by the rally's name, not by round number, because
  cancelled rounds shift the numbers. Ypres 2020 is in the API's calendar, but it was cancelled and has no
  Wikipedia row, so it is left out (112 of 113 rounds).
- **Columns:**
  - `surface`: `gravel`, `tarmac`, `snow` or `mixed`.
  - `winter`: Monte Carlo every year, "run on a tarmac and snow surface"; `surface` is tarmac and `winter`
    marks the snow and ice.
  - `split`: rallies that ran some stages on gravel and some on tarmac, with per-stage surfaces in
    `stage_surfaces.csv`.
  - `wikipedia_surface`, `wikipedia_note`, `wikipedia_page`: the source.
- 2018–2026: 67 gravel, 25 tarmac, 9 tarmac in winter conditions (Monte Carlo), 9 snow, 2 split.
- The API and Wikipedia differ once beyond labels: Rally Chile 2019 is "Gravel, Tarmac" in the API and gravel
  on Wikipedia, which is kept.

## `stage_surfaces.csv`: per-stage surface of the split rallies (generated)

Rally Catalunya 2018 and 2019, 35 stages. The API's stage names carry the surface ("Gandesa 1 (gravel)",
"Savallà 1 (asphalt)"). They agree stage by stage with Wikipedia's "2018 Rally Catalunya" itinerary and with
the 2019 season article's note: first leg on gravel, second and third on tarmac. The 2018 Barcelona super
special (SS1) was tarmac. No other WRC round 2018–2026 has surfaces in its stage names.

## `driver_ids.csv`: one id per person (generated)

`python3 scripts/wrc/build_driver_ids.py`, used by `fetch_results(WRCTiming(), …)`
([#201](https://github.com/aleccrowell/diomedes/issues/201)). The timing API gave every driver a new id for 2026:
none of that season's 197 ids was used before, and 139 of them are returning drivers. A few drivers have several ids
in earlier seasons. The table maps 164 ids to the person's earliest one (866 ids, 702 people in the top two tiers).

- **Matched** on name and country, or by hand with the reason given (`basis`). No two merged ids are ever in one rally.
- **Kept apart:** two people called Jorge Martínez, two called Francisco López, and fathers entered as "Sr.".
- **Undecided, kept apart:** Matías Domínguez (S.), and Miguel Ángel Zaldivar, who may be Miguel Zaldivar Sr. Each has
  one or two rallies.
- **A new season:** add its rounds to `surfaces.csv` and rerun; the script stops on a shared name it can't decide.

## `birth_dates.csv`: drivers' birth dates (generated)

`python3 scripts/wrc/build_birth_dates.py`, for the career slopes and an age curve.

**Rows:** drivers of the top two tiers (Rally1/WRC, Rally2/R5) 2018–2026 with a birth date, keyed by the
timing API's `driver_id`. `stage_times` counts their completed, driven (`source == "Default"`) stage times.

**Source:** Wikidata (CC0), in three passes. `method` records which:
1. **Name:** everyone with occupation rally driver and a birth date, matched on the driver's name, ignoring
   accents, case and hyphens (English label or alias).
2. **Exact name:** for the rest, humans whose label or alias is exactly one of a few spellings of the name, in
   the main entrants' languages, who are drivers by Wikidata's statements (occupation, sport) or description,
   with a day-precision birth date.
3. **Search:** Wikidata's name search for the rest, with the same tests.

A name that matches several people is left out (see below). `birth_dates_manual.csv` (`driver_id`,
`birth_date`, `wikidata`, `source`) takes precedence when it exists.

**Coverage:**

| drivers with | matched | share of their stage times |
|---|---|---|
| ≥ 1 stage time | 210 of 674 | 69% |
| ≥ 100 | 84 of 115 | 83% |
| ≥ 300 | 36 of 43 | 90% |
| ≥ 1,000 | 10 of 10 | 100% |

**Known gaps (2026-12-10):**
- **Not on Wikidata with a birth date** (≥ 300 stage times): Eamonn Boland, Mauro Miele, Miguel Díaz Aboitiz,
  Joshua McErlean, Fau Zaldivar. A Wikipedia search for them is still to do: Wikimedia's rate limit stopped
  it. They need `birth_dates_manual.csv` rows with a cited source.
- **Ambiguous, left out:** 11 drivers matched more than one candidate. Some are two people (Gerardo Rosselot,
  father and son; Jorge Martínez). Some are one item with two conflicting dates (Štěpán Vojtěch; Ricardo
  Triviño, 1972 or 1973). Rachele Somaschini has two items. The full list is in the builder's output.
- **1 January dates:** Rossel, Verschueren, Llarena, Miguel María García and Tukiainen (5–87 stage times) have
  1 January dates, possibly year-only, so their age may be off by up to a year.
- **One row per person:** `driver_id` is the person's id from `driver_ids.csv`.
- **Rate limits:** Wikidata and Wikipedia rate-limit fast clients. The builder caches every response, spaces
  requests, and waits out HTTP 429 (Retry-After).
