# carry3d ideas: alive and dead (Dec 17, 2026)

Distilled from co-carry-lab `docs/findings/IDEAS.md` @ c68431a, the Dec 16 takeover notes (candidate
directions A/B) and the run ledger. Numbers and evidence tags: `../RESULTS.md`.

## The user's goal (their words, Dec 14)
"Some high level playbook that designs RL on some policy that can collaborate well ZSC, perhaps with other
agents, or human. Goal is to provide some generalizable insight to robotics training, but should be extremely
difficult and bounded." Not task-specific mechanisms, not "more diverse data" (like MimicGen). Open to changing
the zero-shot coordination (ZSC) setting itself (e.g. in-context adaptation).

## Alive
1. **Read-and-Insist brain (active).** One brain per robot: a memory Reader of bar forces, a guess of where the
   partner wants the Bar to go in the next ~1 s (+ sureness), a driver; private waypoint as the information gap;
   firmness only inside practice partners. See `read-and-insist-brain.md` (decisions at top) and
   `intent-model-structure.md`.
2. **Partner pool as the base (step 1).** Frozen other seeds, half mirrored; judged by pass rate with other
   seeds. Best Open Floor stranger partner so far (+12.7 dev; 97.2 vs 88.5 in LT2, description only); the
   literature's strongest lever (populations beat partner models).
3. **Symmetry built into the policy** (`--symmetric`). Removes private left/right habits by design; on One-Post it
   learns faster early and passes on both sides. Lost locked test 2 on Open Floor (no tie to break there);
   the zoo tests it on the post. Prior art: Other-Play, equivariant coordination.
4. **Goal-line view of obstacles** (`--post-goal-frame`, generalised to all obstacle slots in the new design).
   Removes the bad travel direction where it works; one of two pgf75 seeds failed, so not yet reliable.
5. **Memory / in-context adaptation, at a tie.** No gain on Open Floor (reacting through the Bar suffices); the
   post is the first place where the side must be chosen before contact, so memory still has room there.
   Metric idea: stranger success on carry 1 vs carry 3, and time to settle a tie.
6. **Measure, don't wire, "slow to take, fast to yield".** Time-to-yield vs time-to-take against scripted pushers.
   Hand-coded in every human-tested system; learned emergence is open ground.
7. **Front/back mirror** as an exact symmetry for training or eval (the bad-travel-direction hole); never built.
8. **Corridor stranger pair**: `CR_warm` (keeps right) × `CR_warm_s1` (keeps left) is a ready-made opposite-habit
   pair; corridor is the user's preferred harder setting.
9. **Human partner (demo + small test).** Keyboard-driven Bar end vs a learned robot; blind rounds; log passage,
   Detach, time, 1–5 ease. The user chose keyboard if built. Only after robots show they read the partner.
10. **Parked by the user, not decided:** redraw the goal area so no goal sits closer than ~0.8 m to an end wall
    (Open Floor one-blind collisions were all end-wall touches).

## Dead (one line each on why)
- **Partner-prediction head as an aux loss only** (Pillar "Playbook"): two null results. (The new guess head
  differs: its output feeds the policy and it is trained with a varied partner pool.)
- **Mirror-partner training at centred ties without memory**: unwinnable by construction (a mirrored copy always
  pushes the opposite way; 4.7% passes in training).
- **Test-time side adapter and shared side rule**: worked (37 → 60%, 36 → 67%) but are pillar-specific hand
  conventions; the user rejected them.
- **Role-mix shared brain with scripted leaders/followers**: 98% with scripted partners, 8% with learned strangers.
- **Hidden-Goal Doorway task**: stacked too many constraints before learnability (0/60); dropped Dec 15.
- **Blind practice, FCP, a scripted stubborn partner** (Open Floor): no stranger gain; FCP faded.
- **Pool + symmetric, pool with mixed families** (Open Floor): under their pre-set bars.
- **Plain side-told training** (st50): the untold robot does not follow (both seeds killed at 8M).
- **Touch as language via plain training**: robots ignore a push (3–8% followed).
- **Firmness as a learner input / test-time dial**: dropped by the user Dec 17 (it would be a role label).
- **Mirror augmentation alone** (`--mirror-aug`): stays one-sided; seed 1 collapsed.
- **Learner-setting sweeps** (entropy, LR, KL, epochs, soft end, near-post starts, SAC, MAPPO critic,
  self-imitation, one central network): ~25 runs, all at or below R3; the lever was blocked share.
- **100% blocked practice**: CLEAR collapses.
- **64+ lanes**: does not fit the lab cap (peaks near 39 cores).
- **Dev-seed tuning gains without a fresh-seed check** (lesson 0018).
