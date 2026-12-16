# Pool base (step 1) — pre-registered Dec 17, before any data

**Crux:** a robot that practises with many *different* frozen partners learns a way of carrying that works with
partners it has never met, instead of a private habit shared only with its twin.

## What "partner" means here (user's concern: is this cheating?)
- **Practice partners** (the pool): frozen robots from other runs, plus their left/right mirror images. They are
  fixed (not learning), never share a role label or any signal with the learner, and are only seen in practice.
- **Test partners** (held out): independently trained robots that are **never** in the pool and never were the
  starting point of a pool robot. Success is only counted with these.
- Not allowed: testing with a pool robot, any shared label/role at test time, choosing the held-out set after seeing
  results. This is the standard zero-shot-coordination setup (Fictitious Co-Play, ad hoc teamwork): practice
  partners may be anything we make ourselves; the claim is only about never-seen partners.
- Known weakness: pool and test robots come from the same simulator and similar recipes ("same family"). Stronger
  tests later: other recipes, scripted probe partners, humans.

## Split (fixed now)
- **Pool (9, each also mirrored):** OPu_big75r, OFbig75r_s1, OPu_big75r_s2 (plain75); OPu_big85, OPu_big85_s1
  (big85); OPq8_n4096_pgf, OPpgf_s1 (pgf); OPstsym, OPstsym_s1 (stsym; side input held at 0). All 10M models.
- **Held out (6):** OPsym75, OPsym75_s1, OPsym75_s2 (sym75); OPpgf75, OPpgf75_s1 (pgf75); OPmaug75. All 10M models.
- Excluded from both (derived from pool robots): OPc85_s0, OPc85_s1, OPpgf_c.

## Runs
POOLsym_s0, POOLsym_s1: OPsym75's exact recipe (`--symmetric --task onepost --both-informed-frac 1.0 --gamma 0.998
--trip-progress --eval-modes both --route-progress --route-margin 0.70 --robot-steps 10000000 --lanes 16
--n-steps 4096 --batch-size 16384 --post-radius-max 0.70 --blocked-share 0.125 --blocked-share-ramp 8000000
--blocked-share-final 0.75`) + partner pool (all lanes pool, partners drawn per block, half mirrored) +
`--torch-threads 4` (speed only). Seeds 0 and 1.

**Guess:** expect held-out BLOCKED success 50–70% (best zoo recipe today 36.5% with strangers). If <= 37%, partner
variety does not carry over on this task and the stranger problem is deeper than private habits.

## Stop lines (training; loose, disaster only)
- 2M: stop if training success with pool partners < 5% and not rising.
- 5M: look only (trend + paths).

## Final test and rule (10M; never amended)
- Eval key **20261718** (fresh). Learner vs each held-out robot, both bar-end orders, 64 BLOCKED + 32 CLEAR scenes
  per order: 768 BLOCKED trips per learner seed. Same scenes, same eval, also run for the 3 plain75 robots vs the
  same 6 held-out robots (baseline).
- S = mean BLOCKED success over the 6 held-out robots, both orders.
- **Works:** both POOLsym seeds S >= 50% AND each above every plain75 robot's S.
- **Fails:** either seed S <= 37%.
- Otherwise: mixed, report as such. Also reported (description only): CLEAR, 8 cm docking, passing sides, self-play.
Designed by Claude; any skeptic is the same model family.
