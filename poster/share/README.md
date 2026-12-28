# Poster and arena results (Dec 27 and 28, 2026)

- `arena_conclusions_group8_1227.pdf`: the conclusions of the arena run (key 2026, 861 cells, 107,520 trips), in Chinese, 10 pages.
  Made by `make_report.py POSTER_DIR PREDICTIONS_JSON OUT_DIR` from `poster/data/arena/`; every result number is read from those files.
- `EV_group8.pdf`: the final poster as printed for the session of Dec 28, 2026 (one A0 page). Built by `poster/build.py` from
  `poster/poster.src.html`; every number on it is filled in by the build.
- `EV_group8_DRAFT_v0.5.pdf`: an early draft with the real arena data (still marked DRAFT), kept for the record.
- The data: `poster/data/arena/` holds everything the run wrote: `arena.csv`, `arena_sides.csv`, `arena_meta.json`, `manifest.json`,
  the 861 trip files in `trips/` (one file per cell, one line per trip: outcome, time, end event, the bar's path at 5 Hz; 204 MB),
  the computed `arena_stats.json`, and `SHA256SUMS.txt` (the trip files are listed there by bare name: check them from inside `trips/`).
- How the results are read was fixed before the run: `poster/ARENA_METRICS.md`. The runner: `experiments/arena/`.
