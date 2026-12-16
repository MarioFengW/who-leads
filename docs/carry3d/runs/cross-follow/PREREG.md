# Cross-seed follow test (eval only) — pre-registered Dec 17, before any data

**Crux:** an untold robot follows a *stranger* who knows the side, not only its own twin.
If following happens only between twins, the "follow" is a private handshake and the
adaptive-role idea is dead in its current form.

## Setup
- Script: two-spec copy of `scripts/doorway/sidetold_eval.py` (end0 and end1 run different saved
  policies; everything else unchanged). One-Post BLOCKED scenes, fresh eval key **20261717**
  (not the zoo key 20261999, not 20261917, not the test key 20261216).
- Checkpoints: OPstsym @10M, OPstsym_s1 @10M (8M if 10M is missing; say so).
- n = 64 BLOCKED scenes per pairing × z in {left, right} × told end in {end0, end1}
  = 256 one-told trips per pairing. Plus "none" and "both told" (descriptive).
- Pairings (end0 + end1, both seat orders are covered by "told end"):
  1. OPstsym + OPstsym (twin baseline)
  2. OPstsym + OPstsym_s1 (strangers; covers s0 told/s1 untold and s1 told/s0 untold)
  3. OPstsym_s1 + OPstsym_s1 (twin baseline 2)

## Measure
Told-side share = (passes on the told side) / (all passes past the post), over one-told trips.
Reported split by which run is told. Also: no-pass rate, near-tie subset (descriptive).

## Rule (written before data, never amended)
- **Handshake (kill current form):** in pairing 2, told-side share < 60% for *both* told-run directions.
- **Transfers:** in pairing 2, told-side share >= 60% in both directions AND within 10 points of the
  told run's own twin baseline.
- Anything else: mixed; report as such.
- Fewer than 40 passes in a direction: that direction is "too few passes", not scored.
Same model family note: designed by Claude; skeptic (if called) is also Claude.
