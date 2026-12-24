# Evaluation v4 (rule: `docs/rolecarry/EVAL_V4.md`, results: `../SUMMARY.md` AD)

- `v4.py` runs episodes, `score4.py calib | keys | v3` scores them, `sense.py run | score` is the sensing test (part C).
- `episodes.tar.gz` holds every raw episode of Dec 22; unpack it here before scoring.
- `episodes_p5.tar.gz`: raw episodes of the `P5F` and `P5G` reads and of the 48-scene opening (`P3S`, `P5F`, `P5G`); unpack it one level up, in `diag/`.
- The `P5H` / `P5C` episodes and training curves are in `../AJ_ending/episodes_p5h.tar.gz`; unpack it in the repository root. `read_p5h.log` is the registered read.
- `calib1.log` (first calibration, four checks failed), `calib2.log` (after the repairs, all pass), `read_*.log` (first read).
- `locked.sha256`: the scripts when the rule was locked. `score4.py` later got the `keys` and `v3` reports. Later versions (`p5f`, `p5g` verdicts) are appended there; the last line per file counts.
