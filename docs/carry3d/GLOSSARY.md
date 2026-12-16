# carry3d glossary: domain terms and run-name key

Distilled from co-carry-lab `GLOSSARY.md` @ c68431a, the run ledger (`runs/ledger-co-carry-lab.jsonl`) and the
Dec 16 report draft. Only terms still in use are kept; the Pillar-era playbook letters and the dropped
Hidden-Goal Doorway terms are listed at the end for reading old notes.

## Physical world

| Term | Meaning |
|---|---|
| **Bar** | The rigid object the two robots carry: 1.20 m long, 1.92 kg, load-limited. Its two ends (`minus_end`, `plus_end`) are marked so geometry is clear, but no end is a "leader" by design. Avoid: pane, rod. |
| **Mover** | One of the two robots: an 8 kg planar disk base with a mast, holding one Bar end through a compliant 6-axis wrist. Avoid: carrier, endpoint. In `who_leads` terms the learning Mover is the *focal agent*. |
| **Step / Decision step** | One physics step = 20 ms (50 Hz, 10 substeps of 2 ms). One decision = 2 steps = 40 ms (25 Hz). Policies see the last 4 frames (0.16 s) of a 120-number observation plus time left, and output a twist (vx, vy, turn). |
| **Detach** | Grip release (episode ends, failure) when either wrist sees > 35 N force or > 2 N·m torque for 20 ms straight. Always reported next to success. |
| **Post** | One round obstacle (test radius 0.25–0.45 m; practice up to 0.70 m in the user's recipe). |
| **Open Floor** | Easiest task (user's name, Dec 15): 8 x 8 m box, no obstacle, start and goal 0.75–3 m apart (`--any-direction`). Success measure there: **ok25** = Bar ends within 25 cm of the goal without crash/Detach. |
| **One-Post Floor** | Same box with one post in a new random place each trip; the Bar must stay parked at the goal for 2 s (`--task onepost`). |
| **BLOCKED / CLEAR** | One-Post scene types. BLOCKED: the post sits on the start–goal line, so the pair must agree on left or right. CLEAR: the post is off to the side. The dev **gate** = 32 BLOCKED + 32 CLEAR scenes (key 20261216), reported "BLOCKED x/32, CLEAR y/32". The 32-trip gate is about **±10 points noisy** (EVplateau). |
| **Blocked share** | Fraction of practice trips that are BLOCKED. User's recipe ramps 12.5% → 75% over 8M steps. |
| **Corridor** | 8 x 2.2 m corridor with one post near the centre line (offset ≤ 0.12 m); trips go east or west, 50/50, all blocked (`--task corridor`, eval key 20261227, gate of 64 trips). |
| **Passage** | Pillar task (old): Bar past x = 2.95 m intact; doorway: x ≥ 2.20 m. On One-Post, "pass" = the Bar got past the post. |
| **8 cm docking** | Bar held within 8 cm of the goal. Reported next to success; learned robots are weak at it. |
| **Habit / side habit / convention lock** | A trained pair's fixed private choice (always pass the post on its right, etc.), arbitrary per seed. The core cause of stranger failures. |
| **Bad travel direction ("forward hole")** | Each plain One-Post robot fails mainly in one trip direction relative to the Bar's start frame (goal ahead or goal behind), worst when the post is 0.7–1.1 m from the start. |

## Partners and evaluation

| Term | Meaning |
|---|---|
| **Own pair / self-play** | The two actors trained together in one run. Self-play scores are not stranger evidence. |
| **Stranger** | Any partner not from the same training run: another seed of the same recipe, another recipe, a scripted partner, or (later) a human. |
| **Cross-play / zoo** | Pair every robot with every other robot (both Bar-end orders). The **stranger zoo** (`runs/stranger-zoo/PREREG.md`) is the One-Post cross-play of the 10M models of 7 recipes, key 20261999. |
| **Stranger score S_r** | Zoo measure: mean BLOCKED pair score of robot r over all panel partners from a *different run*. Recipe score = mean S_r over its seeds. "Better than plain75" = higher recipe score AND every seed's S_r above every plain75 seed. |
| **Told / untold; side-told** | In side-told practice (`--side-told FRAC`), one or both robots get a private side z ∈ {left, right} for a BLOCKED trip and the team only succeeds on that side; the untold robot must read it through the Bar. **Told-side share** = passes on the told side / all passes. |
| **Both told / one blind / blind practice** | Open Floor goal visibility. "Both told" = both see the goal. Blind practice (`A1`) = only 30% of practice trips have both robots told the goal (`--both-informed-frac 0.3`); in the rest one robot is not told. |
| **Push (nudge) test** | Eval only: a scripted sideways push on the Bar (2 s; mild 0.225 m/s, strong 0.45 m/s) at the start of BLOCKED trips; does the robot pass on the pushed side? |
| **Locked test** | Claim-mode test: frozen code and robots, rules and win bar written before data, fresh key. Two were run on Open Floor; both lost (`runs/locked-test-2/`). |
| **Dev number** | Any score from a gate, dev key or one seed. Never a claim. |
| **Eval key** | Integer seed that fixes the test scenes. Never reuse a key for a new question. Keys used: 20261216 (One-Post gate), 20261999 (zoo), 20261223 (locked test 2), 20261717 (cross-follow), 20261777 (push tests), 20261917 (side-told test), 20262101 (EVplateau), 20261227 (corridor). |

## Training recipes and options (co-carry-lab `scripts/doorway/sb3_pair.py`)

| Term | Meaning |
|---|---|
| **IPPO pair** | Two independent PPO learners (Stable-Baselines3), one per Mover, trained together. Default for everything. |
| **sym / symmetric brain** (`--symmetric`) | Mirror-symmetric policy: the network is averaged over the observation and its left/right mirror, so it cannot hold a left/right habit. |
| **maug / mirror augmentation** (`--mirror-aug`) | Every practice step also trains on its left/right mirror image. Does not enforce symmetry. |
| **pgf / goal-line view** (`--post-goal-frame`) | The post given in the Bar-to-goal frame (along, lateral, radius). Removes the bad travel direction in the seeds where it works. |
| **MPool / partner pool** (`--partner pool`) | Learner trained next to frozen robots from other runs (half mirrored). Best open-floor stranger partner so far. |
| **FCP** | Fictitious co-play: practice with frozen earlier saves of yourself (`--fcp-lanes`). |
| **Memory / recurrent** (`--recurrent`) | LSTM policy; memory pilots (`MP_*`) keep memory across 3 carries with the same partner. |
| **Warm start** (`--init-from`) | Start from another run's saved model. |
| **Lanes** | Parallel simulated worlds per run (16 standard; one CPU core per lane at peak). |
| **Read-and-Insist brain** | The active design (proposal): a memory "Reader" of bar forces + a guess of where the partner wants the bar to go + the driver; see `findings/read-and-insist-brain.md`. |
| **Private waypoint** | Generalised told side: a point a robot privately wants the Bar to pass through (2 numbers + yes/no). |

## Run-name key

`_sN` = seed N (no suffix = seed 0). Numbers like `10M` = robot-steps. Ids are co-carry-lab ledger ids.

| Prefix / token | Meaning |
|---|---|
| `A0…` | Open Floor, goal never hidden ("never blind"). `A0any6` = any direction, 6M. |
| `A1…` | Open Floor, blind practice (`--both-informed-frac 0.3`). `A1u50…` = untold share varied. |
| `lr6` | 6M steps with learning-rate decay. `A0lr6sym`, `A1lr6sym` = symmetric versions (3M). |
| `MP_…` | Memory pilot (recurrent, 3-carry blocks). `MPool_nomem` / `MPool` / `MPool_sym` / `MPool_mix` = partner pool without / with memory / symmetric / mixed families. |
| `FCP0/1` | Fictitious co-play on the A0 / A1 recipe. `FZ_…` = falsifier evals. `LT…` = locked tests. |
| `OP…` | One-Post run. `OF…` = One-Post runs launched by the former open-floor orchestrator (still One-Post task, e.g. `OFbig75r_s1`, `OFm_mappo`). |
| `OPq8_m70` = **R3** | Old reference recipe (route margin 0.70 m, blocked share ramped to 50%). `n4096` = big-batch version (n-steps 4096, batch 16384), base of everything after. |
| `OPu_big75r` = **plain75** | User's recipe: practice posts up to 0.70 m, blocked share 12.5% → 75% over 8M. `big85` / `big50` / `big100` = other final shares. |
| `sym75`, `maug75`, `pgf75` | User's recipe + symmetric brain / mirror augmentation / goal-line view. `pgf` alone (`OPq8_n4096_pgf`, `OPpgf_s1`) = goal-line view on the 50% recipe. |
| `st50`, `stsym` | Side-told 50% on the user's recipe; + symmetric brain. |
| `c85`, `pgf_c` | Continued training from a 10M model (`c85` = blocked share to 85%). |
| `CR_…` | Corridor. `CR_warm` / `CR_warm_s1` = warm-started from `OPu_big75r` / `OFbig75r_s1`. |
| `EV…` | Eval-only runs (`EVplateau`, `EVnudge_*`, `EVcross_onepost`, `EVcrossfollow`, `EVzoo1`). |
| `OFm_mappo`, `OFsil`, `OFsac`, `OFc6_central` | Other learners: critic sees both robots, self-imitation, SAC, one network drives both. |

## Old terms (only for reading archived notes)
Pillar task playbook letters: `N` plain, `K` classical scripted controller, `C` coverage (pushes, delays),
`Y` yield (partner-prediction head), `P`/`S` role-mix / self-only shared brain. Hidden-Goal Doorway:
Information Mode (Informed / Blind / Both / Stale Goal), History Swap. These tasks are no longer active.
