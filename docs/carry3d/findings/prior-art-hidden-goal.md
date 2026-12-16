# Prior art check: hidden-goal co-carrying and zero-shot coordination

> Copied from co-carry-lab `docs/findings/prior-art-hidden-goal.md` @ c68431a (branch dev/doorway-learnability). Mentions of `RESULTS.md`, `IDEAS.md`, `../reviews/`, `sb3_*.py` or run ids refer to co-carry-lab; for results use `../RESULTS.md` here, for run ids `../GLOSSARY.md`.

Written Dec 14, 2026. Every claim below comes from a source that was opened. The mark next to each source says how much of it was read.

## Summary (bottom line first)

1. I found no paper where two *learned* agents carry one object, only one knows the goal, and the team is tested with partners it never trained with. In that narrow sense the setup looks new, but my search was not exhaustive.
2. The single closest work is Losey, Li, Bohg, Sadigh (CoRL 2019). It is a table carry with private information and implicit signalling through motion. But the hidden information was *obstacles*, not the goal, the roles were hand-designed, and nothing was learned with RL. Our review files describe it wrongly.
3. A goal-blind robot that follows through force alone is well established. In every case the follower was trained against a *scripted or sampled* leader force (PAINT, COLA, H2-COMPACT, Force-ANTS), never against a co-learning partner.
4. The one RL paper on two robots carrying a rod through a doorway (Zhang et al. 2020) gave both robots full state. It reports that PPO (Proximal Policy Optimization) and DDPG failed and that no leader-follower pattern emerged. Our current "ignores the goal" failure matches known patterns too: goal misgeneralization, and "listeners" that ignore a signal.
5. Zero-shot coordination (ZSC) work is almost entirely discrete (Hanabi, Overcooked). A clean cross-play result in a physical, continuous task would be useful to that community. The hidden goal by itself does not remove arbitrary habits, though: the doorway rotation direction is still a coin flip.

## Q1. Closest prior work: one partner knows, the other must infer through the object

**Losey et al. 2019 is not what our review files say.** The agy review says "dynamic leader/follower roles emerge when partners hold private goals." The paper says something different. Two simulated point robots (and two real Panda arms) carry a table or rod to a goal that *both know*. Each robot sees only some of the obstacles. Each robot also directly observes its partner's current action. Nothing is trained with reinforcement learning (RL). Planning uses potential fields. The "listener" inverts the "speaker's" field to locate the hidden obstacle. Roles are assigned by hand and swapped on a fixed timer. Main findings: swapping roles every step nearly matches a team with explicit messages (0.995 vs 1.0 success with 2 obstacles, falling to 0.924 with 8). Fixed roles can make the team unstable (speaker–speaker 0.757 to 0.305). Slow switching (every 16 steps) can be worse than a fixed speaker–listener pair. On real robots, only the switching team placed the rod; both fixed-role teams hit the obstacle.

**Learned "blind follower" robots exist, but the leader is never learned.**
- *PAINT* (Cao, An, Li, Coros, Hutter, 2026): legged robots carry a payload. The partner's intent is a planar force plus a yaw torque, estimated from the robot's own arm joint history. During training there is no leader model at all: each episode samples a random push (±40 N, ±10 N·m) and ramps it up and down. PPO teacher–student training uses an asymmetric actor-critic (the critic sees extra information that the actor does not). The same policy runs on 2–4 robots without retraining. In 2/4/8 kg tests, "intent alignment" was 0.92/0.92/0.78, against 0.61/0.62/0.47 for a damped-arm baseline. Stated failure: purely reactive, so the robot can drive into walls or narrow gaps.
- *COLA* (Du et al., ICRA 2026): a humanoid carries objects with a human, using only its own joint sensing. The human is simulated by a scripted support body whose velocity is sampled and perturbed. PPO teacher, then a cloned proprioception-only student. Results include 23-person user-study ratings. The paper gives two different effort-reduction numbers (24.7% and 31.47%). One telling detail: the follower starts moving once the push exceeds about 15 N and treats smaller forces as balance cues.
- *H2-COMPACT* (Bethala et al., arXiv 2025): a humanoid follows a human leader. The robot does not know the route. A behavior-cloning model maps wrist force/torque to walking commands. It was trained on demonstrations where a *blindfolded human* followed a human leader (3 dyads, 96 trials). It matched human-follower path deviation (0.129 m vs 0.111 m) but took twice as long.
- *Force-ANTS* (Wang & Schwager, IJRR 2016), no learning: followers align their force with the object motion they measure locally, amplifying a leader (robot or human) who alone knows where to go. Tested with up to 1,000 simulated robots, 4 real robots, and with humans.
- *Ants* (Gelblum et al., Nature Communications 2015): in real ant teams, newly attached "informed" ants steer the load for about 5–20 s, while the others align with the net force they feel. Too much conformity or too much individuality both reduce the steering power of an informed ant. This is the natural-science version of our idea.

**Learned two-agent carrying where both agents learn.**
- *Zhang, Xiong, Ma, Wang (arXiv 2020)*: two robots carry an oversized rod out of a room through a doorway. Each observes both robots' and the rod's poses and velocities (full state, no hidden goal). Decentralized DQN (Deep Q-Network) reached 0.966 success over 1,000 trials. Reported as failing: "no leader-follower pattern was formed," PPO and DDPG gave no positive result, and DDPG was "extremely brittle."
- *CoLF* (Despature, Shibata, Matsubara, arXiv 2026, abstract only): states that independent symmetric learners "often" produce "symmetric or unstable behaviors" without built-in role biases. Their fix is a hand-built asymmetric leader/follower design.
- A WPI thesis (Mukherjee 2023, abstract read) describes robots that "communicate implicitly through the aggregate push-and-pull forces," but every robot senses the goal. CooHOI (Gao et al., NeurIPS 2024) makes a similar "object dynamics as communication" claim; I saw it only in search results.

**Human studies.** Takai et al. 2023: pairs moving a virtual beam formed consistent leader–follower roles *only* with haptic coupling (400 or 200 N/m), and not with vision alone. Both participants had the same target. Yang & Mavrogiannis (HRI 2025): a human and a robot negotiate *which side of an obstacle to pass*. This is exactly our pillar "habit" problem. They solve it with a hand-built inference over passing strategies inside model predictive control (MPC), not with RL. Ng, Liu, Kennedy (ICRA 2023) learned a table-carrying planner from human–human demonstrations. Success on unseen maps was 62.7% vs 24% for a decentralized RRT (Rapidly-exploring Random Tree) planner. It is not stated who knew the goal.

| Work | Task | Who knows what | Training method | Result | Status |
|---|---|---|---|---|---|
| Losey, Li, Bohg, Sadigh, CoRL 2019 | 2 point robots / 2 Panda arms carry table or rod past obstacles | Goal shared; each sees only some obstacles; each sees partner's action | No RL. Potential fields, hand-designed speaker/listener roles swapped on a timer | Fast role swaps ≈ explicit messages (0.995 vs 1.0); fixed roles unstable | read |
| Zhang et al., arXiv 2020 | 2 robots carry rod through doorway | Both see full state incl. partner | Decentralized DQN, sparse+dense reward | 0.966 success; no leader-follower emerged; PPO/DDPG failed | read |
| PAINT, Cao et al., arXiv 2026 | Legged robots carry payload with human or robots | Robot blind to goal; leader intent = wrench on payload | PPO teacher–student, privileged critic; leader = random sampled wrench | Alignment 0.92 vs 0.61 baseline; 2–4 robots zero-shot | read |
| COLA, Du et al., ICRA 2026 | Humanoid + human carry box/desk/stretcher | Robot blind to goal (follower mode); proprioception only | PPO teacher + cloned student; human = scripted support body | Better than baselines in 23-person study; ~15 N follow threshold | read |
| H2-COMPACT, Bethala et al., arXiv 2025 | Humanoid + human carry box | Robot blind to route; wrist force/torque | Behavior cloning from blindfolded-human-follower demos + PPO walking | Path deviation 0.129 m vs human 0.111 m | read |
| Force-ANTS, Wang & Schwager, IJRR 2016 | N robots push/pull planar object | Only leader knows goal; followers sense local motion | No learning; analytic controller | Up to 1,000 sim robots; human leader demo | abstract only |
| Gelblum et al., Nat. Comm. 2015 | Ant teams carry food | Briefly informed ants steer; others follow felt force | Biology + physics model | Informed ant steers ~5–20 s; conformity trade-off | read |
| Takai et al., Sci. Rep. 2023 | Human pairs move virtual beam | Same target; no sight of partner | Human learning, 3 stiffness levels | Stable roles only with haptic coupling | read |
| Yang & Mavrogiannis, HRI 2025 | Human + mobile manipulator carry object past obstacle | Goal shared; passing side negotiated | Hand-built strategy inference in MPC | More fluent than baselines (N=24) | read (workshop version) |
| Ng, Liu, Kennedy, ICRA 2023 | Human + robot 2D table carry | Not stated | Recurrent generative planner from human–human demos | 62.7% vs 24% unseen maps | read |

## Q2. Zero-shot coordination outside card games

**Shown in continuous or physical tasks?** Only rarely, in what I found. Searches for Other-Play, equivariant networks or population methods applied to continuous robot control returned only discrete benchmarks (Hanabi, Overcooked, Level-Based Foraging). The exceptions:
- *Bullard et al. (arXiv 2020)*: simulated bodies "talk" by moving their joints. Independently trained pairs scored 0.97 with their own partner and 0.15 ± 0.12 with strangers. Adding an energy cost and an uneven prior over intents raised the stranger score to 0.58 ± 0.22. This is the closest published analogue of our "convention lock" in a continuous, embodied setting. Their fix works by making one signal "cheaper", which grounds it.
- *Szot et al. (arXiv 2023, abstract only)*: two simulated robots doing household rearrangement. Prior ZSC methods generalized poorly. Their diversity method (Behavior Diversity Play) gave 35% higher success with new partners.
- *He et al. (CoRL 2022)*: a robot must infer a simulated human's hidden target (itch location) through contact. Partners were generated by jointly training human and robot with PPO and varying the target and effort cost. On held-out humans the scores fell from ~0.72 to 0.38–0.48, even with their best method. Limitation they state: generating a diverse, realistic human population.

**Methods and how well they did.** Other-Play (Hu et al., ICML 2020) and equivariant networks (Muglich et al., NeurIPS 2022) need the symmetry to be known in advance. Treutlein et al. (ICML 2021) argue that some tie-breaking is unavoidable. Population methods (FCP, MEP, HSP, UPD, ROTATE) all report gains in Overcooked or Level-Based Foraging only. None of the population papers I opened has a physical coupling task.

**Policies that ignore an observable cue.** Yes, this is documented.
- *Goal misgeneralization* (Langosco et al., ICML 2022): a CoinRun agent trained with the coin always at the level's end runs to the end and ignores the coin. A maze agent goes to the training corner and ignores the cheese. Randomizing the coin in just 2% of training levels helped a lot.
- *Emergent communication*: Lowe et al. (AAMAS 2019) found messages that carried information but had no effect on the listener. They proposed "causal influence of communication": swap the message and measure how much the listener's action changes. Eccles et al. (NeurIPS 2019) added training biases that push agents both to send useful signals and to respond to them.

Our goal is already randomized 1/3 each, so Langosco's fix does not directly apply. Lowe's swap test is a direct, cheap diagnostic for our current bug: swap the goal input and check whether the action changes.

## Q3. Citation check

| Citation as we had it | Verdict | Correct details | Link |
|---|---|---|---|
| Treutlein, Foerster, Rocktäschel, Simpkins, ICML 2021 | Exists, wrong authors | Johannes Treutlein, Michael Dennis, Caspar Oesterheld, Jakob Foerster. "A New Formalism, Method and Open Issues for Zero-Shot Coordination." ICML 2021, PMLR 139 | https://proceedings.mlr.press/v139/treutlein21a.html |
| Takai, Fu, Santello et al., Sci. Rep. 2023 | Exists, details differ | Takai, Fu, Doibata, Lisi, Tsuchiya, Mojtahedi, Yoshioka, Kawato, Morimoto, Santello. "Learning acquisition of consistent leader–follower relationships depends on implicit haptic interactions." Sci. Rep. 13:3476. Simulated beam; both had the same target; roles formed only with haptic coupling | https://pmc.ncbi.nlm.nih.gov/articles/PMC9977766/ |
| Hidden-Utility Self-Play, Yu et al., ICLR 2023 | Exists, title differs | Paper title: "Learning Zero-Shot Cooperation with Humans, Assuming Humans Are Biased." Yu, Gao, Liu, Xu, Tang, Yang, Wang, Wu. HSP is the method name. Overcooked only | https://arxiv.org/abs/2302.01605 |
| Unsupervised Partner Design, Ruhdorfer et al., ICML 2026 | Exists as cited | Ruhdorfer, Bortoletto, Oei, Penzkofer, Bulling. "Unsupervised Partner Design Enables Robust Ad-hoc Teamwork." PMLR 306. LBF, Overcooked | https://proceedings.mlr.press/v306/ruhdorfer26a.html |
| ROTATE, Wang, Rahman, Cui, Sung, Stone (NeurIPS 2026) | Exists, authors incomplete | Wang, Rahman, Nativi, Liu, Cui, Sung, Stone. NeurIPS 2026 poster; earlier RLC 2025 workshop. Overcooked, LBF | https://arxiv.org/abs/2505.23686 |
| COLA (Du et al., ICRA 2026) | Exists as cited | Du, Li, Jia, Lin, Zhou, Liang, Yang, Huang. "COLA: Learning Human-Humanoid Coordination for Collaborative Object Carrying." ICRA 2026 per project page | https://yushi-du.github.io/COLA |
| PAINT (Cao, An, Li, Coros, Hutter, 2026) | Exists as cited | "PAINT: Partner-Agnostic Intent-Aware Cooperative Transport with Legged Robots." arXiv 2604.12852; no venue stated | https://arxiv.org/abs/2604.12852 |
| Decision-Pretrained Transformer, Lee et al., NeurIPS 2023 | Exists, title differs | "Supervised Pretraining Can Learn In-Context Reinforcement Learning." Lee, Xie, Pacchiano, Chandak, Finn, Nachum, Brunskill | https://papers.neurips.cc/paper_files/paper/2023/hash/8644b61a9bc87bf7844750a015feb600-Abstract-Conference.html |
| Asymmetric Actor-Critic, Pinto et al., RSS 2018 | Exists as cited | "Asymmetric Actor Critic for Image-Based Robot Learning." Pinto, Andrychowicz, Welinder, Zaremba, Abbeel. RSS XIV | https://roboticsproceedings.org/rss14/p08.html |
| Losey et al. 2018 review, intent detection in pHRI | Exists | Losey, McDonald, Battaglia, O'Malley. "A Review of Intent Detection, Arbitration, and Communication Aspects of Shared Control for Physical Human–Robot Interaction." Applied Mechanics Reviews 70(1), 2018 | https://collab.me.vt.edu/pdfs/losey_amr2018.pdf |
| LILI, Xie, Losey, Tolsma, Finn, Sadigh, CoRL 2020 | Exists; content overstated | "Learning Latent Representations to Influence Multi-Agent Interaction." PMLR 155. Tested in simulation and real air hockey. The abstract mentions no force or haptic probing, so the review's "gentle nudges" wording is not supported | https://proceedings.mlr.press/v155/xie21a.html |
| Losey, Li, Bohg, Sadigh, CoRL 2019 | Exists; content misdescribed | PMLR 100:752–765. Private info = obstacles, goal shared; roles hand-designed, not emergent; no RL | https://arxiv.org/abs/1910.07613 |

## Q4. Bottom line

**Is it new?** As a ZSC test it looks new: I found no paper that combines two learned agents, a shared rigid object, a one-sided hidden goal, and cross-play against strangers. Each piece exists separately. Losey 2019 has the information asymmetry and the "roles" idea. PAINT/COLA/H2-COMPACT have the blind force follower. Bullard 2020 has embodied cross-play.

**Closest single prior work:** Losey, Li, Bohg, Sadigh, CoRL 2019 (https://arxiv.org/abs/1910.07613). For the learned-RL side, PAINT is closest.

**(a) Can a goal-blind partner learn to follow through force alone?** Yes, when it trains against a leader whose force points toward the goal: PAINT samples random pushes, COLA uses a scripted carrier, H2-COMPACT learns from blindfolded humans. Nobody I found got this to emerge with *both* partners learning from scratch. The evidence that exists is discouraging. Zhang 2020 saw no leader-follower split and failed with PPO. CoLF reports symmetric or unstable behavior. Losey shows that fixed roles can destabilize. This disagrees with the spec's hope that leading and following "emerge inside one shared policy" without help. A safer staging, consistent with the literature: first train the blind follower against a sampled-force leader (as PAINT does), then add the learned leader.

**(b) What would count as interesting?** Three results, in order of value:
1. A cross-play matrix in a continuous physical task. Show that the hidden-goal pair stays compatible with independently trained, scripted, and human leaders, while the symmetric pillar pair does not (20% vs 95–100%). Explain *why*: physical coupling grounds the signal, because pulling toward the goal is not an arbitrary code. That matches Bullard's "grounded signal" result and the ant story.
2. Honest negative or boundary results: where the arbitrary choice comes back. The likely case is the ±90° rotation direction at the doorway, the same passing-side problem Yang & Mavrogiannis faced.
3. A causal check that the blind partner really uses force: Lowe-style swap tests and force-zeroed controls (already in the spec as History Swap and Bar-motion-only).

A method that just mixes in more partner types would add little: UPD, ROTATE and HSP already cover that ground in discrete games.

## Not verified

These entries in `LITERATURE.md` were not marked "(check)" and I did not open them: Muglich (equivariant), van der Pol, Off-Belief Learning, K-level reasoning, FCP, TrajeDi, MEP, Schelling, Stone 2010, RL², AdA, Algorithm Distillation, and the haptics papers (Reed & Peshkin, Evrard & Kheddar, Oguz, Mörtl, Kucukyilmaz, Groten, Madan, Jensen). I also did not open Sadigh IROS 2016 or Warrington ICML 2021 from the review files.

## Sources

- Losey, Li, Bohg, Sadigh 2019 — https://ar5iv.arxiv.org/html/1910.07613 — read
- Zhang, Xiong, Ma, Wang 2020 — https://arxiv.org/abs/2007.09243 — read
- PAINT — https://arxiv.org/html/2604.12852 — read
- COLA — https://arxiv.org/html/2510.14293v1 — read; venue from https://yushi-du.github.io/COLA
- H2-COMPACT — https://arxiv.org/html/2505.17627v1 — read
- Force-ANTS — https://msl.stanford.edu/bibliography/wang_force-amplifying_2016.html — abstract only
- Gelblum et al. 2015 — https://pmc.ncbi.nlm.nih.gov/articles/PMC4525283 — read
- Takai et al. 2023 — https://pmc.ncbi.nlm.nih.gov/articles/PMC9977766/ — read
- Yang & Mavrogiannis 2025 — https://motionpredictionicra2025.github.io/assets/papers/Yang2025.pdf (workshop version) — read; https://arxiv.org/abs/2502.03346 — abstract only
- Ng, Liu, Kennedy 2023 — https://ar5iv.labs.arxiv.org/html/2209.12890 — read
- CoLF — https://arxiv.org/abs/2602.07776 — abstract only
- Mukherjee 2023 WPI thesis — https://digital.wpi.edu/downloads/ks65hg637 — abstract only
- CooHOI — https://arxiv.org/abs/2406.14558 — not opened (search results only)
- Ternary force MARL, Bernard-Tiong et al. 2024 — https://arxiv.org/abs/2411.13942 — abstract only
- Bullard et al. 2020 — https://arxiv.org/abs/2010.15896 — read
- Szot et al. 2023 — https://arxiv.org/abs/2306.00087 — abstract only
- He et al. 2022 — https://ar5iv.labs.arxiv.org/html/2212.03175 — read
- Langosco et al. 2022 — https://arxiv.org/html/2105.14111v7 — read
- Lowe et al. 2019 — https://arxiv.org/abs/1903.05168 — abstract only
- Eccles et al. 2019 — https://proceedings.neurips.cc/paper/2019/hash/fe5e7cb609bdbe6d62449d61849c38b0-Abstract.html — abstract only
- Other-Play, Hu et al. 2020 — https://arxiv.org/abs/2003.02979 — abstract only
- Treutlein et al. 2021 — https://proceedings.mlr.press/v139/treutlein21a.html — abstract only
- HSP, Yu et al. 2023 — https://arxiv.org/abs/2302.01605 — abstract only
- UPD, Ruhdorfer et al. 2026 — https://proceedings.mlr.press/v306/ruhdorfer26a.html — abstract only
- ROTATE — https://neurips.cc/virtual/2026/poster/150582 — abstract only
- DPT, Lee et al. 2023 — NeurIPS proceedings page above — abstract only (title/authors)
- Asymmetric Actor-Critic — https://roboticsproceedings.org/rss14/p08.html — abstract only (title/authors)
- Losey et al. 2018 review — https://collab.me.vt.edu/pdfs/losey_amr2018.pdf — first page only
- LILI — https://proceedings.mlr.press/v155/xie21a.html — abstract only
