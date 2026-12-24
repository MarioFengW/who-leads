# Findings (2026-12-24)

Numbers: `results/report.md` (registered rules) and `results/references.json`. Items marked
*post hoc* were looked at after the results.

1. **T1 holds.** Adaptive x adaptive: 92.4% [88.3, 95.9] over 1,024 trips on new scenes, with eight
   Ryan seeds (90 to 95% each). Same-line pairs on the same scenes (*post hoc*): P3S 93%, S2IB 84%,
   G2 x W4c 86%. In T1 there is no visible cost of meeting a stranger.
2. **T4 and T8 do not hold.** 45.0% [34.7, 55.2] and 6.0% [2.2, 10.6]. *Post hoc*: Ryan's own pairs
   reach 74 to 75% (T4) and 41 to 45% (T8); Lucas's G2 x W4c reaches 28% and 0%. Lucas's robots
   were trained with one obstacle, so the drop is at least partly task range, not strangeness.
3. **Force is needed, but this does not show what for.** By the rule: needed (91.2% to 0%). *Post hoc*:
   with the wrong force on both robots half of the trips lose the bar within 0.9 s, before any
   choice of side. The test shows that the policies need force to hold the bar. It does not show
   that they read the partner's role from it. With only one robot swapped, success is 34% (Lucas)
   and 10% (Ryan).
4. **G2 against W4c with a rigid partner: the registered rule passes narrowly, its explanation does not
   fit.** Difference of gaps +16.1 points [0.7, 31.1]. But W4c does not do worse in conflict scenes
   (20% against 17%), and both robots end on the rigid robot's side in 90 to 99% of the passes.
   *Post hoc*: the difference is later in the trip. 208 of W4c's 303 failures come after the post
   (median failure 17 s); for G2 it is 15 of 129. G2 fails early (median 4.5 s).

Limits: one training seed per Lucas policy; T1 has one obstacle; conflict scenes are defined per
robot, so G2 and W4c are not compared on identical scene sets in E3.
