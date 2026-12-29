# F1 result corrections (#210)

`race_time_corrections.csv`: official race times before 1996 that are wrong in Jolpica. A time is corrected only where
F1DB (v2026) and Wikipedia's race page agree with each other against Jolpica (checked 2026-12-29).
- `field = winner`: the winner's time in `seconds`; the other finishers keep their gaps, so their times move with it.
- `field = gap`: that finisher's gap to the winner.

17 more finishers' times differ between Jolpica and F1DB, and are kept: there Wikipedia has Jolpica's time.

From 1996 no table is needed: finishing times come from the cars' laps (`lap_race_times`), which also takes out
time penalties added after the race.

`pit_lane_starts.csv`: cars that started from the pit lane, 2021 on (F1DB, grid position "PL"). Jolpica gives them grid 0
only until late 2022, and a slot at the back of the grid after that. They are left out of the starts.
