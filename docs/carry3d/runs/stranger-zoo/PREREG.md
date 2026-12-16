# Stranger zoo, one-post floor: pre-set comparison rule (written Dec 16 2026 ~21:35, before any zoo data)

Question: which training recipe makes robots that carry the Bar well with a partner from a DIFFERENT run
(first meeting), compared with the user's plain 75%-blocked recipe? This is a comparison, so the rule is
relative (ranking with seed spread), never an absolute score bar (user, Dec 16).

## Robots (final 10M-step model of each run; all `--both-informed-frac 1.0`)
Ranked panel P (15 robots, 7 recipes, at least 2 seeds each):

| recipe | runs |
|---|---|
| plain75 (baseline) | OPu_big75r, OFbig75r_s1, OPu_big75r_s2 |
| big85 | OPu_big85, OPu_big85_s1 |
| sym75 (mirror-symmetric brain) | OPsym75, OPsym75_s1 |
| maug75 (mirror augmentation) | OPmaug75, OPmaug75_s1 |
| st50 (side-told training) | OPst50_s0, OPst50_s1 |
| stsym (side-told + symmetric) | OPstsym, OPstsym_s1 |
| pgf (post in Bar-goal frame) | OPq8_n4096_pgf, OPpgf_s1 |

Side-told robots play untold here (no side hint for anyone), the normal stranger situation.
Extra robots, description only, each played against P but never part of P: OPc85_s0, OPc85_s1 (16M steps),
OPpgf75, OPpgf_c. `--lookahead` robots cannot be cross-played and are left out.

## Episodes
`scripts/doorway/onepost_cross_eval.py` (dev/onepost, rev 53ba837 or later with the same eval code), key
**20261999** (never used before), 64 BLOCKED + 32 CLEAR scenes, info mode both, deterministic actions. Every
ordered pair (robot A on Bar end 0, robot B on end 1, and swapped) plus each robot with itself.

## Measures
- Episode success = the cross-eval `success` flag (held inside 25 cm for 2 s).
- Pair score = BLOCKED success rate averaged over both end orders.
- Robot stranger score S_r = mean pair score over all partners q in P, q from a different run than r.
- Recipe score = mean S_r over the recipe's runs.

## Comparative rule (each recipe vs plain75)
- **better than plain75**: recipe score > plain75 score AND every run of the recipe has a higher S_r than
  every plain75 run (seed ranges do not overlap).
- **worse than plain75**: the mirror image.
- Otherwise **no clear difference**.
- Chance level, said in advance: with 2 vs 3 seeds and no real difference, "better" happens by luck 1 time in
  10 (and "worse" 1 in 10). With 6 recipes about one luck call is expected. These are dev results, not claims.
- Also reported, in the same table: the ranking of all 7 recipes by recipe score with each run's S_r as a dot.

## Description only (no rule)
Self-play score; stranger minus self gap; same-recipe strangers (different seeds of one recipe) vs
other-recipe strangers; CLEAR scenes; crash vs timeout split; passing side habits; the full pair matrix;
the extra robots' scores against P.

## Timing
Pairs run as each robot's 10M model appears. The rule is applied only to the complete 15 x 15 matrix. If a
recipe's second seed has no 10M model by Dec 17 12:00 Taipei, that recipe is description only and the rule
covers the rest. Partial matrices may be looked at and shown, but they never change this file.
