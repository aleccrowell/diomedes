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
none of that season's 197 ids was used before, and 142 of them are returning drivers. A few drivers have several ids
in earlier seasons. The table maps 171 ids to the person's earliest one (866 ids, 695 people in the top two tiers).

- **Matched** on name and country, or by hand with the reason given (`basis`), for nicknames and short names. No two
  merged ids are ever in one rally.
- **Kept apart:** two people called Jorge Martínez and two called Francisco López. A father entered as "Sr." is not
  merged with his son.
- **A new season:** add its rounds to `surfaces.csv` and rerun; the script stops on a shared name it can't decide,
  and prints people who share part of a name and a co-driver.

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
| ≥ 1 stage time | 304 of 667 | 85% |
| ≥ 100 | 104 of 115 | 96% |
| ≥ 300 | 43 of 43 | 100% |
| ≥ 1,000 | 10 of 10 | 100% |

**Known gaps (2026-12-28):**
- **Every driver with ≥ 300 stage times has a date.** `birth_dates_manual.csv` holds the hand-checked ones: from an
  official page (WRC, a team, the driver's own site), or from two that agree. Sports and rally databases may copy each
  other, so two of those are weaker evidence than they look.
- **Researched down to 22 stage times.** 17 undated drivers with 20 or 21 were not looked up. Hand-checked
  dates come from an official page or two sites that agree; some pages could only be read through search results.
- **Only one usable source, so not used** (eWRC-results unless noted): Fukunaga (6 December 1970), Trentin (21 January
  2007), Mille Johansson (29 April 2005), Vasilakis (16 March 1969, the-sports.org), Marrone (7 March 1963, Eurosport),
  Pozzo (1 May 1959), Joakim Roman (24 August 1964), Francisco Teixeira (26 November 1964), Miguel Zaldivar, the son
  (22 January 1998), Jylhä (5 August 1991), Göttig (7 March 1965), McCormack (3 April 1971), Gino (28 May 1982),
  Rytkönen (15 November 1979), Duffy (17 March 1977), Frisiero (24 September 1962), Mosca (31 March 2002), Rieu
  (25 July 1981), Peralta (24 September 1975), Anear (27 April 1977).
- **Same, fewer than 50 stage times:** Ganguet (23 December 1973), Romagna (17 December 1974), Kechagias (3 October 1985),
  Cordero (15 April 1982), Karppanen (2 November 1969), Guex (21 September 1961), Linari (7 November 1959), Donetto
  (1 April 1991), Koik (5 January 1983), Coyne (7 June 1950), Zanotto (24 January 1980, source unclear), Pistachi
  (19 March 1966), Martell (12 April 1997), Strobl (21 May 1963), Bancher (2 July 1963, pintarally.com), Enok
  (12 December 2005), Carlos Moreno (8 July 1977), Spanos (31 January 1961), Locatelli (19 August 1973), Jonasson
  (20 November 1967, doubtful), Raith (29 April 1994), Marenco (18 July 1966), Adielsson (11 May 1991), Uger
  (21 January 1967, doubtful), Ribaudo (20 April 1990), Manty (7 March 1974), Paccagnella (29 March 1968), Laffey
  (16 January 1990), Plagos (7 July 1979), Patera (12 March 1967, doubtful), Karanikolas (6 July 1986), Jouni Virtanen
  (21 June 1971), Poizot (18 January 1996), Stampaert (26 January 1982), Skantz (18 February 1978), Pahlitzsch
  (21 December 1956), Squarcialupi (7 October 1974), Zrinski (9 November 1972).
- **Sources disagree:** Chiarani, 25 February 1971 (WRC) or 1972 (eWRC-results); Philip Allen, 10 January 1984 (FIA ERC)
  or 26 February 1992 (databases); Puskádi, 18 or 19 January 1978; Bertolotti, 4 or 5 May 1985.
- **No date found, ≥ 50 stage times:** Granados, Alejandro Mauro, Villanueva, Hoelbling, Morato, Tuuri, and Jorge
  Martínez of Peru (July 1965, day unknown). "Pedro" and "Piano" race under pseudonyms and are left out on purpose.
- **No date found, 20–49 stage times:** Dejean, Al-Atya (not Nasser Al-Attiyah), Miguel Ángel Zaldivar, Forné, Daniel
  Salin, Samman Singh Vohra, Pedotti, Vidaurre, João Ramos, Patrick O'Brien, Karellis, Riccio, Oldrati, Chalkias,
  Marújo, Zapag, Blomberg, Singh Rai, Mauricio González, Pavlidis, Klemenčič, Viitanen, Huuhka, Cancio, Bendotti,
  Panteli, Barneaud, Soininen, Velanis, Zoltan Szabo, Eamonn Kelly, Leckey, Kovacs, Sigurðarson, Arceluz.
- **Namesakes:** a Wikidata person matched to more than one driver is wrong for at least one of them, so all are dropped
  unless a hand-checked row settles it. Both Jorge Martínezes had matched a motorcycle racer, and Diego Domínguez his
  father. Both Francisco Lópezes are left out.
- **Conflicting dates:** Gerardo Rosselot is 10 January 2002, from his own site; Wikidata has the 20th, without a source.
  Štěpán Vojtěch and Ricardo Triviño have two dates each on Wikidata; the table has April 1977 and 1973, as Wikipedia.
- **1 January dates:** Rossel, Verschueren, Llarena, Miguel María García and Tukiainen (5–87 stage times) have
  1 January dates, possibly year-only, so their age may be off by up to a year.
- **One row per person:** `driver_id` is the person's id from `driver_ids.csv`.
- **Rate limits:** Wikidata and Wikipedia rate-limit fast clients. The builder caches every response, spaces
  requests, and waits out HTTP 429 (Retry-After).
