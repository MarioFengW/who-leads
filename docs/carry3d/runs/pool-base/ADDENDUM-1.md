# Pool base — ADDENDUM-1 (Dec 17 ~02:20, before any POOLsym data; nothing launched yet)

**Why:** the final stranger zoo (co-carry-lab ledger `EVzoo1`) found that the training **seed**, not the recipe,
sets compatibility: robots from different recipes that share seed 0 succeed together 61% of the time, seed 1 33%,
different seeds ~20%. Same seed = identical starting weights and early randomness, so a shared habit. With the
original split, every held-out robot's seed family was also in the pool, and the learner itself used seed 0, so
held-out scores could be inflated by a shared family habit rather than real stranger skill.

## Changes (replace the PREREG's split, seeds and rule; everything else unchanged)
- **Learner seeds: 11 and 12** (POOLsym_s11, POOLsym_s12), used by no robot in the panel.
- **Pool (5, each also mirrored), seed families 1 and 2 only:** OFbig75r_s1, OPu_big75r_s2, OPu_big85_s1,
  OPpgf_s1, OPstsym_s1.
- **Held out, unseen family (7, all seed 0):** OPu_big75r, OPu_big85, OPq8_n4096_pgf, OPstsym, OPsym75, OPpgf75,
  OPmaug75.
- **Held out, seen family (3):** OPsym75_s1, OPsym75_s2, OPpgf75_s1 (seeds 1/2, never in the pool).
- Excluded (derived from other robots): OPc85_s0, OPc85_s1, OPpgf_c.

## Rule (key 20261718, 64 BLOCKED + 32 CLEAR per order, both bar-end orders; never amended)
- **S_unseen** = mean BLOCKED success over the 7 unseen-family robots (primary). **S_seen** over the 3 (secondary).
- Baseline, same eval and scenes: OFbig75r_s1 and OPu_big75r_s2 (plain75, families 1/2) vs the same 7 robots.
- **Works:** both learner seeds S_unseen >= 50% AND each above both baseline robots' S_unseen.
- **Fails:** either seed S_unseen <= 37%.
- Otherwise mixed. S_seen, CLEAR, docking, sides and self-play reported as description.
Stop lines unchanged (2M: stop if pool training success < 5% and not rising).
