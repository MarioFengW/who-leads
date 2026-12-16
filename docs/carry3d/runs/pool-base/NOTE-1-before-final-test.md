# Pool base: note before the final test (Dec 17 ~03:20 Taipei, before any final-test data)

PREREG.md and ADDENDUM-1.md stay unedited. This note records two facts openly before the 10M test runs.

1. **Test key touched (small, no decision).** At 03:08 a helper agent preparing the final test ran a load check with
   the 4M checkpoint of POOLsym_s11 on the reserved key 20261718: 2 BLOCKED + 1 CLEAR scenes, self-play and vs
   OPq8_n4096_pgf. Those are the first scenes of the final set. Nothing was decided from it; later checks used key
   424242. Output kept in the session scratchpad (`smoke/out`). The rule and the key are not changed: the 10M models
   were not involved and 3 scenes of 64 + 32 per order cannot steer a fixed rule. Reported to the user.
2. **Which file is "10M" (clarification, not an amendment).** The rule does not name the file. We use
   `checkpoints/model_10000000_steps.zip` (+ its normalizer), the same 10M checkpoint convention as every panel
   robot, not the end-of-run `model.zip` (one more update, 10,027,008 steps). "Above both baselines" is read as
   strictly greater. Baselines are scored in this same eval (same key and scenes), not taken from the zoo.
