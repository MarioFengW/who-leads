# carry3d research direction (agreed with the user, Dec 17 2026 ~02:00)

**Question.** Can two robots that never practised together carry an object past obstacles without talking, by
reading each other's intent through the object, with whoever knows more taking the lead?

**Problem shown (dev evidence).** Robots that practise only with themselves invent a private way of carrying;
strangers fail even at basic carrying: 84–89% of trips never pass the post between two seeds of one recipe
(`EVcrossfollow`); every recipe scores 27–32% BLOCKED with strangers vs 38–100% with itself, no recipe differs from
plain, and the training *seed* sets compatibility (same seed 0 across recipes: 61%; different seeds ~20%) (`EVzoo1`).

**Principle 1 — remove arbitrary choices.** Build in facts, not answers: mirror symmetry (the mirror image of any
situation is equally valid; no left/right labels anywhere) and obstacles seen from my own goal line (ahead distance,
signed sideways offset, size per obstacle). Practise with varied partners. Expected result: robots that carry with
strangers. Test: pool base (`runs/pool-base/`), judged only with an unseen seed family.

**Principle 2 — knowledge decides who leads.** In practice, robots may hold a *private waypoint* and practice
partners differ in firmness. One brain should learn to lead when it knows and follow when it does not, with no roles
built in. Measured from behaviour (Mario's heading authority / yield latency with probe partners), with held-out
robots, later humans.

**Team framing (who-leads).** Form 1 "nobody yields" -> varied partners incl. firmness. Form 2 "a tie nothing
breaks" -> mirroring plus *private information instead of assigned roles* (works with strangers and humans).
Answer to "who decides": whoever knows more, worked out silently through the object.

## Design decisions (user, Dec 17)
1. Intent model = Read-and-Insist brain, **Option A**: no explicit leading-level output; leading is measured from
   behaviour. **Option B** (a learned, self-set leading level 0..1 that blends own plan with compliance) is shelved;
   research says it is redundant and tends to collapse unless the "comply" part is a fast low-level reflex
   (`findings/authority-dial-and-ppo-practice.md`).
2. Partner body input stays zero (partner known only through the bar).
3. No firmness input to the learner; firmness never assigned at test. Firmness exists only in practice partners.
4. No hand-wired "slow lead, fast yield"; measure it.
5. Guess (optional, last): where the partner wants the bar to go next (direction + sureness), graded in practice only.
6. **Private waypoint** (replaces the told side, no left/right labels): a point on the floor one robot privately
   wants the bar to pass through on the way to the goal; input = 2 numbers in my goal-line frame + yes/no. The holder
   earns a bonus if the bar passes within ~0.4 m of it, on top of the shared goal reward; for practice partners,
   firmness = the size of that bonus. Per trip, randomly: our robot has one, the partner has one, both (different
   points = a real disagreement), or nobody.
7. **Symmetric brain + goal-line view together: approved** (code refuses the combination today; the sideways value
   already flips sign under the mirror; needs an exact mirror test).
8. **Scenes:** keep long trips (about 3.5–6 m, any heading), post anywhere between start and goal but not too close to
   either (at least ~1 m from each, "OK close" allowed), BLOCKED share stays 75%. Every such scene is inside what the
   existing robots practised, so pool/test robots stay valid partners.
9. Keep the decision rate at 25 Hz (changing it breaks compatibility with all frozen partners).
10. 1–2 extra obstacles: later, after strangers can carry and intent reading shows a signal on one post (to discuss
    with the who-leads env owner).
11. Every stranger test must use partners whose training seed family the learner never practised with.

## Build order
0. Pool base, no memory (running: POOLsym_s11/s12).
1. Sym + goal-line view + scene mix + private waypoint + firmness practice partners; add the Reader (memory) and
   compare against the same setup without memory. Check-in before training.
2. Guess head only if a probe shows the Reader does not hold the partner's intent.
3. More obstacles; scripted probe partners; humans.

Poster: framing deferred by the user.
