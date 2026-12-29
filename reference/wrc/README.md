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
`birth_date`, `wikidata`, `evidence`, `source`) takes precedence when it exists.

**Evidence:** the `evidence` column says how well a date is supported.

| evidence | drivers | share of all stage times | meaning |
|---|---|---|---|
| `wikidata` | 202 | 68% | matched automatically, Wikidata only |
| `confirmed` | 154 | 19% | looked up: an official page, or two sites that agree |
| `single` | 162 | 7% | looked up: one source, and none found against it |

**Coverage:**

| drivers with | have a date | share of their stage times |
|---|---|---|
| ≥ 1 stage time | 518 of 667 | 94% |
| ≥ 100 | 108 of 115 | 98% |
| ≥ 300 | 43 of 43 | 100% |
| ≥ 1,000 | 10 of 10 | 100% |

**Known gaps (2026-12-28):** every driver without a date was looked up at least once.
- **Limits of the evidence:** eWRC-results and many official pages can't be opened automatically, so their dates
  were read from search results. Sports and rally databases may copy each other, so two that agree are weaker
  evidence than they look.
- **Sources disagree, left out.** Same year: Puskádi (18 or 19 January 1978), Bertolotti (4 or 5 May 1985),
  Dalmazzini (28 May, 8 or 20 September 1993), Rusce (6 or 26 October 1972), Hodenius (19 or 29 March 1972),
  Sciessere (9 May or 5 September 1985), Lemaitre (10 June or 6 October 1967), Uger (1 or 21 January 1967).
  Different years: Chiarani (25 February 1971 or 1972), Philip Allen (10 January 1984 or 26 February 1992), Güral
  (1978 or 1970), Semenuk (2 February 1991 or 1992, or 2 March 1991), Patera (1967; ages in the press suggest 1969).
- **Left out for other reasons:** Jörgen Jonasson (the date found may be another driver's) and Mattias Jirvelius
  (the same person as Mattias Monelius, #209). "Pedro", "Piano" and Knapick race under pseudonyms.
- **No full date found (131):** Miguel Granados, Alejandro Mauro, Alexander Villanueva, Jorge Martínez, Luca
  Hoelbling, Jari Tuuri, Patrick Dejean, Maurizio Morato, Vasileios Velanis, Marko Viitanen, Efthymios Chalkias,
  Nasser Khalifa Al-Atya, Miguel Ángel Zaldivar, Zoltan Szabo, Daniel Salin, Diogo Marújo, Jari Huuhka, Antonio
  Forné, Eamonn Kelly, César Pedotti, Samman Singh Vohra, Alejandro Cancio, Cristobal Vidaurre, João Ramos, Robert
  Blomberg, Petros Panteli, James Leckey, Gianpietro Bendotti, Patrick O'Brien, Amaanraj Singh Rai, Mauricio
  González, Nikolaos Pavlidis, Chrysostomos Karellis, Eduardo Kovacs, Daniel Sigurðarson, Christophe Barneaud, Luis
  Arceluz, Davide Riccio, Arto Soininen, Óscar Ral, Tiago Silva, Miguel Ortega, Sebastián Barchini, Francisco
  Delgado, Mitja Klemenčič, Eugen Gotze, Johan Holmberg, Miguel Ángel García, Sebastián González, Pasi Lyytikäinen,
  Giancarlo Terzi, Carlos Salas, Didier Thoral, Luis Ortega, Johnny Andersson, Eli Evans, Anton Eriksson, Kimmo
  Kurkela, Alexander Rzhevkin, Maurizio Mauri, Kevin Hommes, Juan Jose Abia, Etienne Verbeke, Maxime Soete, Brendan
  Cumiskey, Juuso Metsälä, Petr Kačírek, Jirí Jirovec, Andy Martin, Jonathan Michellod, Renaud Dolce, Flavio Brega,
  Giovanni Galleni, Raana Horan, Nicola Tali, Conor Wilson, Roberto Rodríguez, Stefano Mella, Fabrizio Galanti,
  Martin Grigg, Tiziano Gecchele, Danilo Scanzi, Giuseppe Messori, Didier Arias, Dimitrios Drivakos, Olivier
  Capanaccia, Michel Branca, Vicente Israel, Samuel Israel, Pierre Davroux, Antonio Corda, Dave Wallingford, Stefano
  Gibellini, Agustín Alonso, Kathia Renucci, Barry Mckenna, Harry Bouillon, Jussi Keskiniva, Adrian Chwietczuk,
  Panagiotis Chatzitsopanis, Kingsley Jones, Wojciech Musiał, Deniz Fahri, Takemi Matsuno, Germán Lyon, Davide
  Maggi, Romano Pasquali, Giuseppe Barbati, Louis Antonini, Michele Degani, Georgios Athanasopoulos, Marios
  Xanthakos, Juha Liimatainen, Hugo Lopes, Felipe Rossi, Giancarlo Pusceddu, Robert Simonetti, Benjamín Israel,
  Tomás Etcheverry, Manuel Castro, Davide Biancu, Matías Domínguez, Claude Carret, Franck Sias, Tadeo Rosselot,
  Alexandre Verbeke, Georgios Filippidis, Dai-Wei Yein, Petr Hlavatý, Tejveer Rai, Christian Windischberger. For
  some, only a year or a month is known.
- **Namesakes:** a Wikidata person matched to more than one driver is wrong for at least one of them, so all are dropped
  unless a hand-checked row settles it. Both Jorge Martínezes had matched a motorcycle racer, and Diego Domínguez his
  father. The two Francisco Lópezes are
  different people, born 15 September 1975 (Chile) and 1978 (Spain).
- **Conflicting dates:** Gerardo Rosselot is 10 January 2002, from his own site; Wikidata has the 20th, without a source.
  Štěpán Vojtěch and Ricardo Triviño have two dates each on Wikidata; the table has April 1977 and 1973, as Wikipedia.
- **1 January dates:** Rossel, Verschueren, Llarena, Miguel María García and Tukiainen (5–87 stage times) have
  1 January dates, possibly year-only, so their age may be off by up to a year.
- **One row per person:** `driver_id` is the person's id from `driver_ids.csv`.
- **Rate limits:** Wikidata and Wikipedia rate-limit fast clients. The builder caches every response, spaces
  requests, and waits out HTTP 429 (Retry-After).
