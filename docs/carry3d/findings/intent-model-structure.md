# Intent model structure: what to estimate, what to learn, which add-ons have evidence

> Copied from co-carry-lab `docs/findings/intent-model-structure.md` @ c68431a (branch dev/doorway-learnability). Mentions of `RESULTS.md`, `IDEAS.md`, `../reviews/`, `sb3_*.py` or run ids refer to co-carry-lab; for results use `../RESULTS.md` here, for run ids `../GLOSSARY.md`.

Dec 17, 2026. Primary sources, read from the paper PDFs unless marked. This note builds on `roles-and-partner-modeling.md`, `role-arbitration-phri.md` and `human-co-carry.md` and does not repeat them. It cites them as [Roles], [Arb] and [Hum].
Acronyms: RL = reinforcement learning; ZSC = zero-shot coordination (working with a partner never seen in training); AHT = ad hoc teamwork; SP = self-play; XP = cross-play; pHRI = physical human-robot interaction; RNN = recurrent neural network (memory); aux = auxiliary (extra training-only prediction loss).
Evidence marks: **[strong]** = several independent results, including human or unseen-partner tests. **[moderate]** = one solid result, or in-distribution only. **[weak]** = toy domain, planner rather than learned policy, theory only, or abstract or secondary source only.

## Summary

1. **The common structure is a belief filter plus a best response.** Every intent model we read is a recurrent encoder that compresses the partner's history into a latent "belief", and a policy that conditions on it. The models differ only in *what trains the latent* (RL return alone, predicting the partner's actions, or a train-only partner label) and *whether the latent carries uncertainty*. The useful split is MeLIBA's: a slow "who is this partner" latent and a fast "what does it want now" latent [B].
2. **Explicit belief modules beat a plain recurrent policy mostly on partners seen in training. On unseen partners the gain is small and rarely tested.** LIAM [C], MeLIBA [B] and CBAM [C] were all scored on their training partners. The clearest unseen-partner test (Hanabi) found +2.1 and +0.8 points out of 25 over a best response without the belief [G]. In an independent benchmark, partner modelling without a partner population (E3T) lost to population methods: 0.66 vs 0.75–0.81 [I]. **The partner population is the stronger lever** [strong] ([I, J], plus FCP in [Roles]).
3. **"Slow to take, fast to yield" is hand-coded in every human-tested system** [Arb]. Theory says it should *emerge* from uncertainty: a cooperative agent defers exactly when its own uncertainty is large compared with how reliable it thinks the partner is [P, Q]. Learned emergence appears only in a toy game (MeLIBA's "swerve until the partner reveals itself" [B]) and in planners (a car inching forward or backing up to probe [T]). **We found no learned continuous-control policy in which this asymmetry emerged and was measured.** That is open ground.
4. **Initiative and jams.** Planners with a belief invent probing moves on their own [T]. Learned agents break ties mostly by conventions, which strangers do not share, unless the scene breaks the tie [Roles, Hum]. The dual of the two-leader jam is a **two-follower stall**. Any "yield fast" rule makes it more likely, and population papers report learners failing against follower-type partners [BB].
5. **No paper we found trains against partners that vary in firmness or insistence.** Closest: random scripted pushes (PAINT, in `prior-art-hidden-goal.md`), biased hidden-utility partners (HSP [J]), and teammates that switch type mid-task [O]. A scripted passive, firm, wrong-but-firm and mind-changer zoo is new but well motivated.

## 1. Structures for learned intent inference

| Structure | What it models | Training partners | Beat plain recurrent on **unseen** partners? | Mark |
|---|---|---|---|---|
| **LIAM** [C] | Encoder on own observations; decoder reconstructs the partner's observations and actions (train-only targets) | 10 fixed policies per environment | **Not tested.** Scored against the training set Π only. Closer to the full-information upper bound than to the no-model RNN (NAM, an RL² (recurrent meta-RL)-style baseline). Numbers only in plots | moderate (in-distribution) |
| **CBAM** (baseline in [C]) | RNN classifies the partner's policy identity, a **train-only label** | same 10; also 100 | Not tested. Matches LIAM when the types are discretely different, worse otherwise, and much worse with 100 policies | moderate (in-distribution) |
| **MeLIBA** [B] | Variational belief with a permanent latent (partner "character") and a temporal latent (current state); decoder predicts the partner's future actions; the policy sees the mean and spread of the belief | 3 hand-coded partners per game | Not tested (meta-test draws from the same 3). Treasure Hunt: 10.1 vs RL² 7.7. An RNN hidden state *did* hold the partner type, but the policy did not use it. In Chicken, RL² matched MeLIBA | moderate (toy, in-distribution) |
| **ToMnet** [ToM] | Observer only: a character net (past episodes) and a mental-state net (current episode) predict the next action and false beliefs | "Species" of agents | Not an RL policy; no coordination test | weak for our use |
| **PLASTIC** [D] | Library of teammate models or policies with a belief over which one fits | Past teammates, or 4 hand-coded models | Yes vs "copy the teammate": 13.36 vs 9.97 captures per 500 steps with unseen student-built teams. Used **polynomial weights, not exact Bayes**, so a good-but-wrong model is not zeroed by one bad prediction | moderate |
| **ODITS** [E] | Learned latent of the "teamwork situation", made inferable from local observations by an information regulariser | 8 training policies; **7 held out** | Beat type-based libraries (PLASTIC, AATEAM, ConvCPD) on held-out teammates. Type libraries "hard to cooperate with new types". No recurrent model-free baseline (the "combined" baseline is a feedforward DQN (deep Q-network)) | moderate |
| **GPL** [F] | Graph-network teammate action model plus joint-action values | Heuristic teammate types | Generalises to new team *sizes and compositions*; teammate types appear to come from the training set (our reading) | weak for us |
| **Generalised belief** [G] | Transformer belief over hidden cards, trained over 6 policies | 6 of 13 (SAD) or 6 of 12 (OP) | **Yes, held-out policies:** best response with vs without belief, SAD 12.36 vs 10.29, OP 18.30 vs 17.49 (out of 25). Only the cross-group case is reported significant (p ≈ 0.045). We did not check whether the no-belief baseline is recurrent | moderate |
| **E3T** [E3] | Predicts the partner's *next action* from its last 5 state-action pairs; the policy is fed this prediction | Self-play mixed with random actions (no population) | Partner module alone beat SP on every layout (plots only). With proxies of human play: 114.1 vs MEP 89.7. **Independent rerun** [I], Google Research Football: SP 0.20, E3T 0.66, FCP 0.78, MEP 0.78, HSP 0.80 | moderate; strong that populations matter more |
| **Bayesian theory of mind** [M] | Inverse planning over sub-task intents | None (planner) | Best when paired with other agent types; matched human intent judgements (N = 45). No RL comparison | weak for us (planner) |
| **I-POMDP Lite** [N] | Partner as a nested MDP (models its intent, not its beliefs) | None (planner) | Loss bounded linearly by prediction error. Against a mismatched opponent: 15.18–24.67 vs −37.88 for the full I-POMDP | weak (abstract and snippets only) |
| **Privileged latent, teacher–student** (RMA [K]) | Encoder of privileged parameters; student estimates the latent from its own history | Randomised dynamics | Single-agent analogue. Success 73.5% vs 62.4% domain-randomised MLP; explicitly estimating the raw parameters (SysID) was *worse* (56.5%) | moderate, indirect |

**What this says about recurrent vs explicit belief.**
- **Theory.** A memory-based meta-learner trained over a distribution of tasks approximates the Bayes filter for that distribution [Y]. So an RNN trained against the right partner mix *can* be the belief. The explicit module is an inductive bias that makes this easier to learn, not a different function. In single-agent tasks, VariBAD beat RL² and RL² learned more slowly [X].
- **Practice.** The RNN may encode the partner but not *use* it (MeLIBA Treasure Hunt [B]). Prediction aux losses make the partner type decodable [B]. Raw-parameter estimation can hurt compared with a return-shaped latent [K].
- **Unseen partners.** Small gains [G], or a loss to population training [I]. Nothing we read shows explicit belief rescuing a narrow training pool.

**Privileged-label aux heads (train-only partner type or intent).**
- **Identity labels.** Fine when types are few and discrete; they degrade as the pool grows (CBAM [C]).
- **Labels to the critic only.** HSP feeds the partner's identity to the critic, never the actor [J]. This is the safe use: no test-time leak.
- **Grounded labels** (the partner's actions or observations, the true hidden state) beat identity labels [C, K].
- **Our own null result fits this pattern.** A 0.5 s partner-motion prediction head (Playbook) gave no stranger gain. Prediction pays only with a varied partner pool, and only when the prediction feeds a policy that needs it [Roles]. Whether Playbook's output was an input to the policy (as in E3T [E3] and MeLIBA [B]) or only an aux loss is worth checking.

## 2. "Slow to take, fast to yield": designed, shaped, or emergent?

- **Hard-coded [strong for humans, but encodes the answer].** Every pHRI system with people in the loop sets rate limits or force thresholds by hand. Examples: leadership falls 2–10x faster than it rises [Arb: Mörtl 2012], and the robot yields under persistent strong force [Arb: Li 2015]. These work, but they are the designer's answer.
- **Reward-shaped [no direct evidence found].** No paper we read produced the asymmetry from a conflict or effort cost. Indirect warning: effort or tension penalties can teach passivity, and a soft link carries less information [Hum]. A conflict cost pays *both* sides to yield, so it pushes toward stalls, not toward asymmetry.
- **Emergent from uncertainty [theory strong, learned evidence weak].**
  - *Off-switch game* [P]: whether the robot defers depends on its uncertainty about the objective weighed against how rational (reliable) the human is. A certain robot never defers; a robot facing a noisy human defers less.
  - *Obedience* [Q]: inferring the human's intent beats literal obedience when the human is imperfect. Misspecified models argue for "err on the side of obedience".
  - *pHRI as evidence* [Bj, S]: a push is an observation about the hidden objective. Learning from it cut human effort and interaction time (p < 0.0001, N = 10) [Bj]. Tracking the estimate's uncertainty sped up learning, though in simulation only [S].
  - *Humans* fuse the partner's force-estimated goal with their own [Hum: Takagi 2017].
  - *Learned:* MeLIBA's Bayes-optimal Chicken policy swerves (yields) until the partner reveals its type, then exploits it. RL² learned the same [B]. This is a toy matrix game.
  - *Animal contests* [W]: in the sequential assessment game, persistence reveals relative strength, the weaker side quits once its estimate is confident, and close matches last longer. This is theory, seen via secondary sources only.
- **Our reading (a hypothesis, not a fact).** The asymmetry should emerge if three things hold in training:
  - (a) A persistent push is *evidence of information*: partners who push long are more often the informed ones.
  - (b) Wrong-side commitment is costly.
  - (c) The agent's own confidence varies: told vs untold, near-tie vs clear geometry.

  Then "insist ∝ own confidence − belief about the partner's confidence" is the best response. If (a) fails because the training partners always push correctly, the learned rule is "always yield", which is just as encoded as a hand rule.

## 3. Initiative without two-leader jams

- **Designed "silence means go"** [Arb]: lead when partner force is near zero or agrees, back off when your own prediction is uncertain. Too much initiative made people stop taking it [Arb: Mörtl 2012].
- **People liked a proactive robot.** In a table-top study, people collaborated best with a robot that helped proactively (better team fluency), yet preferred keeping control of timing over a reactive robot (N = 18) [U]. This is not physical carrying [weak for us].
- **Probing emerges from planning with a belief** [T]. The car "inches forward at an intersection to see if [it] can go through, or it reverses to make the other car proceed first", from optimisation "without relying on hand-coded signaling". Active probing beat passive estimation in simulation and user studies. Bayes-optimal learners also probe first (Chicken [B]). [moderate for planners, weak for learned]
- **Jams are a tie-breaking problem.** Some tie-breaking is unavoidable [Roles: Treutlein 2021]. Fixed speaker–speaker roles were unstable (0.757 down to 0.305) [`prior-art-hidden-goal.md`: Losey 2019]. Learned navigation broke ties by reward-shaping a passing norm [V], which is a designed convention that strangers or other cultures may not share.
- **The dual failure: two followers.** If both agents yield fast and neither is confident, nobody leads. AHT learners trained on generated teammates lost their advantage against *teammate-following* heuristics [BB]. Hysteresis (a buffer against flip-flopping) [Arb] and geometry-first tie-breaking [Hum] are the known remedies. A learned policy needs passive and follower partners in training to learn to take over.

## 4. Training partners that teach intent reading

- **A diverse population beats a clever architecture** [strong]: FCP past checkpoints with humans [Roles]; ZSC-Eval [I] (the GRF numbers above).
- **Hidden-utility (biased) partners** [J]. Against unseen scripted partners, HSP scored 277.9 vs ≤ 23.3 for all baselines on one layout (Distant Tomato, Tomato Placement), and humans preferred it (N = 60). The scripted partners were used *only for evaluation*.
- **Choice of evaluation partners changes rankings** [I]. Rank correlation with human results: generated diverse partners 0.90/1.00, proxies of human play 0.90/0.60, trained SP agents 0.70/0.10.
- **Train/test split of partner policies** is standard in AHT: 8/7 [E], 6/7 and 6/6 [G]. Type libraries fail on new types [E]. BRDiv-generated teammates gave the most robust learners except against suboptimal or follower heuristics [BB].
- **Mind-changers.**
  - Plain Bayesian type posteriors are slow to flip after a switch; change-point detection beat Bayesian change-point detection algorithms in predator–prey [O].
  - MeLIBA's temporal latent tracked the partner's switching state [B].
  - LILI models a partner whose strategy shifts between episodes [Z; R].
  - PLASTIC's conservative update guards against a wrong model [D].
- **Firmness or insistence as an axis: not found.** Closest: PAINT's random push amplitude, COLA's scripted body, H2-COMPACT's human demos (all in `prior-art-hidden-goal.md`), and He et al.'s varied effort costs, where held-out humans scored 0.38–0.48 vs ~0.72 (same file).
- **Scripted vs learned partners.** Replayed forces and force-mimicking robots gave no benefit for humans [Hum]. Scripted partners are good *evaluation probes* [J] and cover modes that learned pools miss (suboptimal or follower [BB]). Train on both, and keep scripted probes that are never trained against.

## 5. Synthesis and recommendation

### Minimal structure (one brain per robot)
**Estimates.** The recurrent state should hold three things:
- *z*: the partner's intended side. Fast, can change.
- *k*: how much the partner knows or insists, i.e. how reliable its push is. Slow, per partner.
- *c*: own confidence, from being told and from the post geometry in the goal frame.

**Conditions on.** Own observations only: bar wrench (force and torque), bar velocity, post in the goal frame, told flag. Nothing about the partner at test time.

**Learned.** Everything inside the brain: the encoder, the belief and the policy. This is one RNN policy (`--recurrent`). The ledger suggests the side-told runs (OPst50 and OPstsym) are feedforward; verify. A feedforward policy can read "persistent" only through the bar's current state, which integrates past pushes physically, so it may be enough for constant pushes but not for "has pushed for 1 s".

**Designed.**
- The information gap (side-told).
- The training partner mix.
- Train-only targets for aux heads and the critic: the partner's side, the partner's told flag, the partner's firmness.
- Mirror symmetry (a general property [Roles]).

**Not designed.** Rate limits, yield thresholds, role labels.

**Why this shape.** Theory says a recurrent policy can be the Bayes filter for its training distribution [Y], and deference should follow relative confidence [P]. The literature's biggest lever is the partner distribution [I, J]. Explicit modules give modest, mostly in-distribution gains [B, C, G].

### Ranked add-ons (most evidence first)
1. **Partner zoo with an information axis.** Informed and firm, informed and soft, uninformed and firm (wrong pusher), passive, mind-changer, plus learned past checkpoints. **[strong for populations in general; the axes themselves are untested]** The "uninformed and firm" partner is essential: without it, "always yield to pushes" is optimal and the asymmetry is encoded, not inferred.
2. **Train-only privileged targets.** The partner's told flag and side go to the critic (HSP-style [J]) and to an aux head whose output *feeds the policy* (E3T [E3], MeLIBA [B]). **[moderate in-distribution, weak on unseen partners]** Use grounded targets such as the partner's side and told flag, not partner identity [C].
3. **Belief uncertainty as a policy input** (mean and spread, as in MeLIBA [B]). It is what lets "insist ∝ confidence" be expressed. **[weak; theory-motivated]**
4. **Forgetting or change-point capacity for mind-changers** [B, D, O]. **[moderate in grid worlds]**
5. **Designed arbitration law** (Li 2015, Mörtl continuous [Arb]) as a *baseline and scripted partner*, not as the brain. **[strong human evidence; encodes the answer]**

### Things that encode the answer (flagged)
- Hand-set "yield 2–10x faster than you take over" rate limits or force thresholds.
- A reward bonus for following the partner's push, or a penalty for opposing it.
- A zoo in which pushers are always right: this teaches "always yield".
- Any partner-type or role label given to the actor at test time. That is pre-coordination [Roles].
- A passing-side norm in the reward [V].
- Mirror symmetry is a designed prior, but a general one. It is allowed if ablated [Roles].

### Single cheapest experiment that would prove the core wrong
**Crux:** the untold robot treats the partner's push as *evidence*. Its follow rate should rise with how long and how hard the partner insists (dose-response), and should not depend on twin-specific cues.

**Test (eval only, existing checkpoints OPstsym and OPstsym_s1).** Pair each checkpoint, in the untold seat, with a scripted partner. The partner pushes sideways toward side *z* at about the force level the told twin uses, for T ∈ {0, 0.3, 1.0, 2.0} s, then turns compliant. Use 64 BLOCKED scenes × 2 sides × 2 seeds per T (256 trips per T). This complements the pre-registered cross-seed follow test (`docs/runs-dec17/cross-follow/PREREG.md`), which uses learned strangers.

**Kill bar** (to be written into a PREREG before data, if adopted):
- Kill if the follow share rises by less than 15 points from T = 0 to T = 2 s in both seeds. Then the policy does not accumulate evidence; its twin-following is a handshake, and the belief core in its current form is wrong.
- Also record the T = 0 pass rate (initiative when the partner is passive). The existing finding that a generic push moves the policy only 10–25 points already leans toward a kill, so this test is cheap and likely decisive.

If it passes, the next cheap check is a linear probe of the hidden state for *z*, as MeLIBA did for RL² [B]. A decodable but unused *z* means the bottleneck is the partner mix or reward, not inference.

## References (new in this note)
- [B] Zintgraf, Devlin, Ciosek, Whiteson, Hofmann. Deep Interactive Bayesian Reinforcement Learning via Meta-Learning (MeLIBA). arXiv:2101.03864 (2021; v2 2022). Venue not confirmed in the PDF.
- [C] Papoudakis, Christianos, Albrecht. Agent Modelling under Partial Observability for Deep Reinforcement Learning (LIAM; includes the CBAM and NAM baselines). NeurIPS 2021. arXiv:2006.09447. Code: github.com/uoe-agents/LIAM (not opened).
- [D] Barrett, Rosenfeld, Kraus, Stone. Making Friends on the Fly: Cooperating with New Teammates (PLASTIC). *Artificial Intelligence* 242, 2017. doi:10.1016/j.artint.2016.10.005
- [E] Gu, Zhao, Hao, An. Online Ad Hoc Teamwork under Partial Observability (ODITS). ICLR 2022.
- [F] Rahman, Höpner, Christianos, Albrecht. Towards Open Ad Hoc Teamwork Using Graph-based Policy Learning (GPL). ICML 2021. arXiv:2006.10412
- [G] Muglich, Zintgraf, Schroeder de Witt, Whiteson, Foerster. Generalized Beliefs for Cooperative AI. ICML 2022, PMLR 162:16062–16082. arXiv:2206.12765
- [E3] Yan, Guo, Lou, Wang, Zhang, Du. An Efficient End-to-End Training Approach for Zero-Shot Human-AI Coordination (E3T). NeurIPS 2023.
- [I] Wang, Zhang, Zhang, Dong, Chen, Wen, Zhang. ZSC-Eval: An Evaluation Toolkit and Benchmark for Multi-agent Zero-shot Coordination. NeurIPS 2024 Datasets and Benchmarks. arXiv:2310.05208
- [J] Yu, Gao, Liu, Xu, Tang, Yang, Wang, Wu. Learning Zero-Shot Cooperation with Humans, Assuming Humans Are Biased (HSP). ICLR 2023. arXiv:2302.01605
- [K] Kumar, Fu, Pathak, Malik. RMA: Rapid Motor Adaptation for Legged Robots. RSS 2021. arXiv:2107.04034
- [M] Wang, Wu, Evans, Tenenbaum, Parkes, Kleiman-Weiner. Too Many Cooks: Bayesian Inference for Coordinating Multi-Agent Collaboration. arXiv:2003.11778 (2020).
- [N] Hoang, Low. Interactive POMDP Lite: Towards Practical Planning to Predict and Exploit Intentions for Interacting with Self-Interested Agents. IJCAI 2013. arXiv:1304.5159. *Abstract and snippets only.*
- [O] Ravula, Alkoby, Stone. Ad Hoc Teamwork with Behavior-Switching Agents. IJCAI 2019, 550–556.
- [P] Hadfield-Menell, Dragan, Abbeel, Russell. The Off-Switch Game. IJCAI 2017. arXiv:1611.08219
- [Q] Milli, Hadfield-Menell, Dragan, Russell. Should Robots be Obedient? IJCAI 2017. arXiv:1705.09990
- [Bj] Bajcsy, Losey, O'Malley, Dragan. Learning Robot Objectives from Physical Human Interaction. CoRL 2017, PMLR 78:217–226.
- [S] Losey, O'Malley. Including Uncertainty when Learning from Human Corrections. CoRL 2018. arXiv:1806.02454
- [T] Sadigh, Landolfi, Sastry, Seshia, Dragan. Planning for Cars that Coordinate with People: Leveraging Effects on Human Actions for Planning and Active Information Gathering over Human Internal State. *Autonomous Robots* 42:1405–1426, 2018. doi:10.1007/s10514-018-9746-1
- [U] Baraglia, Cakmak, Nagai, Rao, Asada. Initiative in Robot Assistance during Collaborative Task Execution. HRI 2016 (read). Journal version: IJRR 36(5–7):563–579, 2017, doi:10.1177/0278364916688253 (not opened).
- [V] Chen, Everett, Liu, How. Socially Aware Motion Planning with Deep Reinforcement Learning. IROS 2017. arXiv:1703.08862
- [W] Enquist, Leimar. Evolution of Fighting Behaviour: Decision Rules and Assessment of Relative Strength. *J. Theor. Biol.* 102, 1983. *Secondary sources only.*
- [X] Zintgraf et al. VariBAD: A Very Good Method for Bayes-Adaptive Deep RL via Meta-Learning. ICLR 2020. arXiv:1910.08348
- [Y] Ortega et al. Meta-learning of Sequential Strategies. DeepMind tech report, arXiv:1905.03030 (2019).
- [Z] Xie, Losey, Tolsma, Finn, Sadigh. Learning Latent Representations to Influence Multi-Agent Interaction (LILI). CoRL 2020. arXiv:2011.06619
- [BB] Rahman, Fosong, Carlucho, Albrecht. Generating Teammates for Training Robust Ad Hoc Teamwork Agents via Best-Response Diversity (BRDiv). TMLR 05/2023. arXiv:2207.14138
- [ToM] Rabinowitz et al. Machine Theory of Mind. ICML 2018. arXiv:1802.07740
- Also read for this note: Off-Belief Learning (Hu, Lerer, Cui, Pineda, Brown, Foerster; ICML 2021; arXiv:2103.04000). It removes arbitrary conventions by treating partner actions as grounded. With a bot cloned from human play, OBL level 2 scored 14.09 vs Other-Play 12.18 (out of 25).
- Opened, not used above: Shih, Sawhney, Kondic, Ermon, Sadigh (ICLR 2021, arXiv:2104.02871). A shared task module plus per-partner modules adapt faster to new partners, but by fine-tuning, not zero-shot.
- Not checked: Schwarting et al. (PNAS 2019), which estimates other drivers' social value orientation online.
