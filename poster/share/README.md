# For the team: arena results (Dec 27, 2026)

- `arena_conclusions_group8_1227.pdf`: the conclusions of the arena run (key 2026, 861 cells, 107,520 trips), in Chinese, 10 pages.
  Made by `make_report.py POSTER_DIR PREDICTIONS_JSON OUT_DIR` from `poster/data/arena/`; every result number is read from those files.
- `EV_group8_DRAFT_v0.5.pdf`: the poster draft with the real arena data (one A0 page, still marked DRAFT).
- The data: `poster/data/arena/` (`arena.csv`, `arena_sides.csv`, `arena_meta.json`, the computed `arena_stats.json`, and
  `SHA256SUMS.txt` with the hashes of the 861 trip files, which are not in the repo: 205 MB).
- How the results are read was fixed before the run: `poster/ARENA_METRICS.md`. The runner: branch `crasni/arena`, `experiments/arena/`.
