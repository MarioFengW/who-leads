# Arena, key 2026: the deep look

A close reading of the 861 cells (107,520 trips) of the arena of Dec 27, 2026, made after the results were opened.
Everything here is exploratory.

- `arena_deep_report_1227.pdf`: the report (54 pages, Traditional Chinese, with figures).
- `FINDINGS.md`: each finding with its counts, what it rests on and what would make it wrong.
- `CHECKS.md`: file integrity and which numbers were counted twice.
- `scripts/`: the code behind every table and figure (`01` to `19`: from the trip files in `poster/data/arena/trips`;
  `21` to `28`: from the step-by-step replay; `make_*.py`: the report).

Not in the repository: the tables (about 200 MB), the figures as single files and the replay traces (2 GB). The scripts
write them again; their paths point at the folder they were written in and need changing first.
