<!-- source: co-carry-lab dev/doorway-learnability f9ebcbb docs/findings/authority-dial-and-ppo-practice.md -->
# Authority dial, PPO practice, and ZSC best practice

Dec 17, 2026. Primary sources. Most papers were read from the arXiv PDF text (sections named below); a few are marked *abstract only* or *search snippet only*. This note builds on `intent-model-structure.md` [Intent], `roles-and-partner-modeling.md` [Roles], `role-arbitration-phri.md` [Arb] and `training-methods-check.md` [TMC], and does not repeat them.

Acronyms: RL = reinforcement learning; PPO = proximal policy optimization; MAPPO / IPPO = multi-agent PPO with a centralized / independent (local) critic; ZSC = zero-shot coordination (working with a partner never seen in training); AHT = ad hoc teamwork; pHRI = physical human-robot interaction; SP / XP = self-play / cross-play; LN = layer normalization; L2 = weight-decay penalty; λ = the proposed "authority" or "leading level" output.
Evidence marks: **[strong]** = several independent results, including unseen-partner or human tests. **[moderate]** = one solid result, or in-distribution only. **[weak]** = toy domain, off-policy or non-RL evidence carried over, theory only, or abstract/snippet only. **[indirect]** = shown for a different algorithm or domain than ours.

## Summary

1. **A learned λ in [0, 1] that blends "own plan" with "go where pushed" has almost no precedent in deep RL, and none tested with unseen partners or humans in physical co-carrying.** The learned arbitration cases we found are a tabular Q-learner over 6 discrete role levels with one operator [Liu24], a DDPG arbiter tested only on simulated users that needed a shaped "disagreement" reward and pre-training to work [Oh21], and driving steering-weight papers seen only as snippets. Human-tested role blending is still hand-designed [Arb].
2. **Structured action spaces with a built-in feedback loop do help RL, but λ is not that kind of structure.** Impedance and PD action spaces beat torque spaces on sample efficiency [VICES, Varin, Peng, Bog]. They help because a fast, physically meaningful control loop runs *below* the policy. A λ whose "comply" branch the policy could equally produce from the force it already observes is **redundant**. Redundant terms get ignored or lose their meaning unless a regulariser forces meaning [Bog]. Gates in options and mixture-of-experts collapse in the same way [Harb, Shazeer].
3. **Verdict: not as a role or ZSC mechanism; maybe as an action-space change.** A compliance branch that runs at physics rate (an admittance loop on the felt force), with the policy choosing how compliant to be, is a defensible inductive bias for *learnability*. It should not be expected to fix strangers. The partner mix remains the main lever [Intent, ZSC-Eval]. The likely failure modes: λ→1 (ignore the partner, which is today's behaviour), and both robots at λ→0 (a two-follower stall).
4. **PPO practice that transfers to two-robot continuous control** (ranked in §B.3):
   - Value normalization, which MAPPO found "never hurts".
   - Fewer epochs, and few or no minibatch splits. MAPPO found 1 minibatch best on 22/23 maps.
   - A clip range at or below 0.2.
   - L2 on the policy network only. It improved PPO on 83% of hard MuJoCo tasks and never hurt when tuned [Liu21].
   - LN against plasticity loss when the partner pool shifts [Juliani].
   - **No dropout or batch norm in PPO** [Liu21].
5. **Seed variance is mostly outlier runs that fail early** [Bjorck, Henderson]. Treat it as a measurement problem: use interval estimates [Agarwal] and watch tanh saturation and feature collapse as early warnings [Bjorck, Moalla]. Its proven fixes (penultimate normalization, a control prior) come from off-policy work [indirect].

## A. An explicit, learned authority dial λ

### A.1 What exists

| Case | Is λ learned by RL? | Helped performance or interpretability vs unstructured? | Unseen partners or humans? | Mark |
|---|---|---|---|---|
| **Li et al. 2015 T-RO** continuous role adaptation (and Li 2016, 2019) [Arb] | **No.** The control share comes from a game-theoretic law driven by measured force; later work estimates the human's cost online and plays the equilibrium [Arb] | Lower error and effort than fixed roles [Arb] | Humans, but the law is designed | strong for humans; not learned |
| **Mörtl 2012, Evrard & Kheddar 2009** homotopy blending [Arb] | No. Hand-set rise/fall rates; Evrard's weight set externally | Blending lowest effort, least legible [Arb] | Humans (N = 18) | strong; not learned |
| **Liu et al. 2024, CMES** curtain-wall install [Liu24] | **Yes, but tabular Q-learning** over α ∈ {0.1, 0.2, 0.4, 0.6, 0.8, 1}, 625 fuzzy states, reward = −(force + jerk) | Lower force+jerk cost than every fixed α; no numbers in text, no variance, no comparison with designed adaptation | One operator, count not reported; 30 repeats | weak |
| **Dimeas & Aspragathos 2015** learned admittance damping [Arb] | Yes, fuzzy Q-learning of damping (compliance level, not authority) | Cut effort [Arb] | Humans | moderate; small RL |
| **Oh, Toussaint, Mainprice 2021** arbitration by RL [Oh21] | **Yes, DDPG** outputs the arbitrated action blending user and robot sub-policies | **Environment reward alone failed:** success *fell* over training. It reached > 90% only with an added reward for matching user or robot at "decision points", plus pre-training the arbiter to full robot authority, "essential" for sample cost | **Simulated users only**; authors list "lack of user interaction" as the limitation | weak |
| **Oh et al. 2019** hindsight arbitration [Oh19] | No, supervised. The optimal blend is computed in hindsight and an RNN is regressed onto it | — | 19 participants' data (RSS 2019 workshop) | weak |
| **Reddy, Dragan, Levine 2018** shared autonomy via deep RL [Reddy] | **No.** The tolerance α ∈ [0, 1] is a *hyperparameter*: the agent takes the action closest to the user's among those with Q ≥ (1−α)·Q* | Beat no-assist with humans | Humans: n = 12 (Lunar Lander), n = 4 (real quadrotor) | moderate; λ not learned |
| **Schaff & Walter 2020** residual shared autonomy [Schaff] | No explicit λ. A residual on the human action, trained to be minimal subject to constraints | Raised success with human pilots | Humans | moderate; implicit authority |
| **Cheng et al. 2019, CORE-RL** (ICML) [Cheng] | **No.** λ blends a control prior and the RL policy; set by hand or by a TD-error heuristic λ = λmax(1 − e^(−C·\|δ\|)) | **Intermediate or adaptive λ gave the best return and much lower run-to-run variance**. Small λ: high variance; large λ: over-constrained (DDPG; CartPole, car following, TORCS) | Single agent | moderate, indirect |
| **VICES, Martín-Martín et al. 2019** (IROS) [VICES] | Yes: PPO outputs per-axis stiffness each step (variable impedance in end-effector space) | Beat joint-space and low-fixed-gain spaces. **A well-chosen fixed medium gain learned door-opening faster and matched final success**; variable gain was the only end-effector space that cut energy without losing the task; transferred sim-to-real (8/10 wipes) | Single agent | moderate |
| **Bogdanovic et al. 2020** (RA-L) [Bog] | Yes, DDPG outputs joint gains + targets | Over 100 runs per arm, variable gain beat the best fixed gain on average (hopping). Gains learned a sensible profile (low before contact, spike at push-off) | Single agent | moderate |
| **ROMA / RODE** [Roles] | Learned role *embedding* or action subset, not a scalar authority | StarCraft gains | Training teammates only | weak for this question |
| **CoLF 2026** (preprint) [CoLF] | Leader/follower built in via an asymmetric policy plus a follower-predicts-leader objective | "Independent, symmetric agents often yield symmetric or unstable behaviours without explicit inductive biases" | Not reported | weak (abstract only) |
| Driving: TD3 steering-weight allocation (IEEE TVT), RL authority allocation [Drive] | Reported yes | Reported better than rule-based | Some human-in-the-loop tests | **search snippets only; not opened** |

**Bottom line for A.1:** we found no deep-RL policy that outputs its own continuous authority level against a physical partner and was evaluated with unseen partners or people. The closest learned case (Oh21) is evidence *against* the "just learn it from task reward" version: with task reward only, the arbiter got worse.

### A.2 Does structuring the action space help, hurt, or neither?

- **Helps, when the structure adds a fast and physically right feedback loop.**
  - Task-space impedance "significantly reduces the number of samples" across 3 tasks with both PPO and SAC [Varin, abstract].
  - PD targets beat torques for locomotion, because "action spaces which incorporate local feedback can significantly improve learning speed" [Peng].
  - The choice of action space changes sim-to-real more than simulated success does [Aljalbout].
  - [moderate, several groups]
- **Neither, once the policy can find the right setting itself.** In door opening, the fixed-medium-gain policy learned faster, and variable gain "end[ed] up learning a suitable impedance", reaching the same final success [VICES]. The gain shows up only on extra objectives (energy) or robustness under contact variation [VICES, Bog].
- **Redundant terms lose their meaning.** Bogdanovic et al.: "if we entirely decouple the feedback path from the feedforward one … the learned policy may realize the entire control through a single term, mostly ignoring the other one (our experiments … resulted in precisely that type of behavior) … there needs to be something incentivizing one choice over another. Only then can the individual terms have the intended physical meaning." They needed an extra tracking reward to keep targets and gains interpretable [Bog]. **This is the central risk for λ.** Our policy already observes the bar wrench. It can produce "go where pushed" inside its own-plan output, so λ is not identifiable unless something makes it so.
- **Learned gates collapse.**
  - Option-critic without a deliberation cost: options "learn to terminate at every step" [Harb].
  - Mixture-of-experts gates converge to "always … the same few experts"; the "imbalance is self-reinforcing" [Shazeer] (supervised) [indirect].
  - Both needed a designed regulariser.

### A.3 Failure modes to expect (with where they were seen)

| Mode | Mechanism | Seen in |
|---|---|---|
| **λ → 1 (ignore partner)** | Self-play twins never push wrongly, so own plan + implicit coupling is enough. This is our current "plain robots ignore a sideways push" finding (ledger `EVnudge_big75r`) | Self-play conventions [Roles]; Oh21 arbiter drifting from the user without shaped reward |
| **Both λ → 0 (stall)** | A conflict or effort cost pays both sides to yield; nobody drives | Two-follower stall [Intent]; "users would only seldom take initiative" [Arb: Mörtl]; "neither too timid … nor too aggressive" is "generally difficult" [Oh21] |
| **λ meaningless** | The policy reproduces compliance in its own-plan branch; λ wanders or saturates with no behavioural effect | Bogdanovic's decoupled control law [Bog] |
| **λ flip-flop** | No cost on switching | Options terminating every step [Harb]; hysteresis used by hand in pHRI [Arb] |
| **Slow start** | Random λ early on makes the partner "fight for control" and corrupts the learning signal | Oh21 needed pre-training "to lower the sample complexity" |

### A.4 Verdict and the form worth trying

- **As a learned "authority" for ZSC: not a good idea now.** It adds a redundant output that the literature says will be ignored, collapse or wander. Strangers' failure is about *when* to yield, and that comes from what the training partners do, not from having a knob [Intent §5, ZSC-Eval]. It also has no unseen-partner precedent.
- **As an action-space change for learnability: defensible, one Debug-mode test.** The general principle is "put a fast local feedback loop under the policy" [Peng, Varin, VICES]. A version that is not redundant:
  - The comply branch is an **admittance loop run every physics substep** on the felt wrench. Our `cocarry/roles.py` BarFollower already implements this law (1/200 (m/s)/N, 1/6 (rad/s)/(N·m)).
  - The policy (25 Hz) outputs own-plan velocity and λ (or simply an admittance gain, VICES-style), so the branch reacts faster than the policy can.
  - Initialise λ near 0.5 via the output bias: the initial policy has a "surprisingly high impact" [Andrychowicz].
  - Keep a time cost so both-at-0 does not pay.
  - Log λ per robot as a free legibility diagnostic, but do not claim interpretability unless a regulariser ties it down [Bog].
- **Crux (one sentence):** *with a physics-rate comply branch, robots learn to follow a partner's push at all, which the plain policy does not.* Test it first on the existing scripted-push probe (constant sideways push, follow share vs T) before any stranger claim. If follow share is no better than the plain policy's 10–25-point shift [Intent], kill it.
- **Not encoding the answer?** The admittance law is physics (general); λ is learned. A reward bonus for low λ under pushing would encode the answer [Intent "things that encode the answer"].

## B. PPO / MAPPO practice for cooperative continuous control

[TMC] already covers observation normalization, the initial action std, the discount, GAE, timeout bootstrapping and recurrent replay. This section adds what is new.

### B.1 Findings

| Practice | Shown for PPO? | Effect (numbers) | Targets seed variance? | Mark |
|---|---|---|---|---|
| **Value (target) normalization**, running mean/std of value targets [MAPPO §5.1] | Yes (MAPPO, SMAC/MPE) | "Never hurts training and often improves the final performance … significantly"; "critical" in MPE Spread (returns −200…0); on SMAC "improving final performance or … reducing the training variance". Andrychowicz: helps on some tasks, hurts Walker2d, so "check" [Andrychowicz] | **Yes** (training variance) | strong in MARL |
| **Few epochs, few minibatches** [MAPPO §5.3] | Yes | 15 epochs "consistently learns a suboptimal policy" on hard maps; 5–10 fine. **1 minibatch best on 22/23 maps; 4 minibatches "fails to solve any of the selected maps."** Easy tasks don't care. Hypothesis: limits non-stationarity from the partner changing | Indirectly | strong (MARL, discrete) |
| More epochs → stronger non-stationarity → feature-rank loss, dead units, actor collapse; PPO's clip "fails to prevent collapse" as representations degrade [Moalla, NeurIPS 2024] | Yes (Atari, MuJoCo, tanh MLPs) | Qualitative (plots). PFO (penalise change of penultimate pre-activations) removed collapse on two Atari games; Adam resets and β2 = β1 helped some but "not sufficient" | Lower-tail returns | moderate |
| **Clip ε ≤ 0.2** [MAPPO §5.4] | Yes | ε = 0.05: slower but "consistently high" and "smaller standard deviation"; 0.2–0.5 "often" suboptimal. Andrychowicz (single-agent): start 0.25, try both sides | **Yes** | moderate |
| **Large batch** [MAPPO §5.5] | Yes | "A sufficiently large batch-size is required" for best final performance; beyond that, sample efficiency can drop | — | moderate |
| **Centralized critic with agent-specific global state** [MAPPO §5.2] | Yes | Agent-specific global state (global plus own obs) beat a concatenation of local observations or the environment's global state alone on SMAC. But **IPPO matches or beats** joint methods on SMAC [IPPO], and in contact-rich MuJoCo MARL (Assistax) feed-forward IPPO and MAPPO "consistently rank among the top" [Assistax] | — | moderate; small gain for 2 agents |
| **Separate actor and critic, wide critic, tanh** [Andrychowicz] | Yes (MuJoCo) | Separate nets better on 4/5 envs; critic width has "no downside", policy width must be tuned; tanh best, ReLU worst. Two hidden layers enough. LR decay small except Ant (+15%) | — | strong (single-agent). **We already do this** |
| **Recurrent vs feed-forward** in MuJoCo MARL [Assistax] | Yes (IPPO/MAPPO, 16 seeds) | Recurrent PPO "do[es] not outperform" feed-forward and "actively degrade[s]" IPPO, despite partial observability (same in MABrax) | — | moderate; caution for `--recurrent` |
| **L2 / weight decay on the policy network only** [Liu21, ICLR 2021] | Yes (PPO, TRPO, A2C, SAC; MuJoCo/RoboSchool; 5 seeds, 10 for MuJoCo) | **PPO: L2 improved 33% of easy, 83% of hard tasks.** L2 "hurting" rate 0.0% over all algorithms. Regularising the value net usually doesn't help | Not measured | moderate–strong |
| **Dropout** [Liu21] | Yes | Improved PPO in 44% of tasks, but dropout hurt in 44% of all cases, "almost all … in on-policy" methods; useful only in off-policy SAC (and DroQ) | — | moderate: **avoid in PPO** |
| **Batch norm** [Liu21] | Yes | "Not useful at all" in A2C/TRPO/PPO; hurt 67% of cases | — | moderate: **avoid** |
| **LayerNorm, shrink-and-perturb, regenerative L2** under distribution shift [Juliani, NeurIPS 2024] | Yes (PPO; gridworld, CoinRun, Montezuma) | Plasticity loss is "pervasive under domain shift" in on-policy RL. CReLU and plasticity injection fail; continual regularisers (L2, shrink-and-perturb, regenerative) work. LN fixes training-side loss and "increases baseline performance", but alone hurt generalisation in one condition. **Soft shrink-and-perturb + LN best** | — | moderate, indirect (discrete, distribution shift by design) |
| LN + weight decay together [Lyle24] | No (DQN/Rainbow, synthetic) | Single fixes are insufficient; LN + weight decay "highly effective" | — | indirect |
| **SimBa** (input norm + residual blocks + LN; ICLR 2025) [SimBa] | PPO only on Craftax (discrete, 1B steps, 5 seeds) | "Significantly enhances performance". Continuous control shown with SAC, not PPO. Its value is in *scaling up* parameters | — | weak for us (indirect) |
| **Penultimate-feature normalization** [Bjorck, ICLR 2022] | No (DrQ, pixel continuous control) | Outlier runs that "completely fail to learn" dominate variance and separate early; cause: saturating nonlinearities. Normalising penultimate features plus other fixes cut average std **> 3×** across 21 tasks | **Yes** | moderate, indirect |
| **Control prior** λ-blend (CORE-RL) [Cheng] | No (DDPG) | Intermediate/adaptive λ: best return and lowest variance | **Yes** | moderate, indirect |
| **Reporting** [Henderson, AAAI 2018; Agarwal, NeurIPS 2021] | General | Two sets of 5 seeds of the same TRPO config gave "statistically different distributions"; few-run point estimates mislead; use interval estimates (IQM, stratified bootstrap) and performance profiles | Measurement | strong |
| **37 implementation details** [Huang22, ICLR blog track] | Yes | Continuous-control defaults: state-independent log-std init 0, separate 64×64 tanh nets, running obs norm clipped ±10, reward scaling by the std of a rolling discounted return. Their validation used 3 seeds | — | reference |

### B.2 Which ones target seed variance

- **Directly shown:** value normalization [MAPPO], small clip [MAPPO], penultimate normalization [Bjorck, off-policy], and a control prior [Cheng, off-policy].
- **Indirectly:** fewer epochs and no minibatch splits (stability under non-stationarity) [MAPPO, Moalla].
- **Not shown to reduce variance**, though they help performance: L2, LN, SimBa.
- **Diagnose before fixing.** Bjorck's finding means variance should first be split into "a few dead runs" and "spread among working runs". Pre-tanh saturation, dead units and feature rank are the recommended early signals [Bjorck, Moalla].

### B.3 Ranked for our setting (two separate PPO agents, 256×256 tanh, SB3)

1. **Value normalization plus MAPPO-style data use:** ≤ 10 epochs, 1–2 minibatches per epoch, clip ≤ 0.2 [MAPPO]. Strongest multi-agent evidence, and the only item shown to cut training variance in MARL.
   - Check our SB3 config first. SB3's default `batch_size=64` splits each rollout into many minibatches, the opposite of MAPPO's advice. SB3 has no value-target normalization; `VecNormalize(norm_reward=True)` is reward scaling, not the same thing.
2. **L2 on the actor only** [Liu21]: 83% of hard PPO tasks improved, never hurt when tuned. Cheap: one weight-decay group, or AdamW on the actor.
3. **LayerNorm in actor and critic** (± soft shrink-and-perturb), aimed at plasticity loss when the partner pool changes during training [Juliani]. On-policy evidence, but from discrete domains; treat as moderate.
4. **Seed hygiene and early-warning logging:** ≥ 2 seeds with interval estimates [Agarwal, Henderson]; log pre-tanh saturation, dead units and feature rank, and drop dead outlier runs early by a pre-written rule [Bjorck, Moalla].
5. **Critic input:** give each critic both robots' states, i.e. agent-specific global state (CTDE-legal, centralized training with decentralized execution) [MAPPO]. Expect a small gain; IPPO is competitive [IPPO, Assistax].

**Do not:** add dropout or batch norm to PPO [Liu21]. Do not assume recurrence helps in MuJoCo MARL [Assistax].

## C. ZSC best practice, one line each

Detailed numbers for most of these are in [Roles] and [Intent]; new reads are marked.

| Method / finding | One line | Evidence |
|---|---|---|
| **Other-Play** (ICML 2020) | Train with partners relabelled by the game's symmetries so arbitrary conventions stop paying; humans scored 15.75 with it vs 9.15 with the best SP bot (Hanabi) [Roles] | strong (humans); needs known symmetries. Our mirror flip is this |
| **Off-Belief Learning** (ICML 2021) | Interpret partner actions as if made by a fixed base policy, which removes arbitrary conventions; scored 14.09 vs Other-Play 12.18 with a human-clone bot [Intent] | moderate (discrete, needs belief model) |
| **Fictitious Co-Play** (NeurIPS 2021) | Best-respond to many SP partners *and their past checkpoints*; beat all baselines with 114 humans, and checkpoints were critical [Roles] | strong |
| **MEP** (AAAI 2023) | Max-entropy-regularised population, prioritised sampling of hard partners. Beat SP, PBT, FCP and TrajeDi on average with real humans (Mechanical Turk), "on par" with human-human. But SP/PBT human results reused from Carroll 2019, no significance test (read §Q5) | moderate |
| **TrajeDi** (ICML 2021) | Population diversified by a Jensen-Shannon trajectory-divergence term. Better Hanabi XP than unregularised populations (PMLR abstract, no numbers) | weak–moderate |
| **LIPO** (ICLR 2023) | Generate partners that are good in SP but *incompatible* in XP; finds more distinct solutions; makes generalists more robust in multi-recipe Overcooked (abstract) | moderate |
| **HSP** (ICLR 2023) | Partners with randomised hidden reward biases; scored 277.9 vs ≤ 23.3 against unseen scripted partners on one layout, and humans preferred it (N = 60) [Intent] | strong |
| **E3T** (NeurIPS 2023) | SP mixed with random actions plus a partner-action predictor, no population. Independent rerun: 0.66 vs FCP/MEP/HSP 0.78–0.80 [Intent] | moderate; populations stronger |
| **CoMeDi** (NeurIPS 2023; read) | Maximise SP while minimising XP with earlier conventions, plus "mixed-play" so partners stay in good faith. 25 humans: 3.68 vs XP 2.48, SP 2.08 (Coordination Ring), and above an expert human (p = 0.045) | moderate–strong |
| **ZSC-Eval** (NeurIPS 2024 D&B; read) | Co-play/population methods win most layouts and improve with population size. **Simple layouts (Forced Coord., Asymm. Adv.) do not separate methods; SP does fine.** Differences appear only with more coordination or task complexity. The choice of evaluation partner changes rankings [Intent] | strong (benchmark) |
| **Physical / continuous ZSC** | **Assistax** (RLJ 2026; read): MuJoCo-MJX assistive tasks with contact; robot trained against 5 humanoid partners, tested on 625 held-out ones, shows a "coordination gap" that "drops significantly" with more or more varied training partners. **HOLA** (2026 preprint; abstract only): drones and quadrupeds, unseen teammates, real hardware. Earlier co-carry examples (PAINT, COLA, H2-COMPACT, He et al.) are in `prior-art-hidden-goal.md` | moderate (Assistax); weak otherwise |

**Practice distilled:**
- **Population over architecture** [ZSC-Eval, FCP, HSP; Intent].
- **Include past checkpoints** [FCP].
- **Diversify by incompatibility or hidden preferences, not just seeds** [LIPO, CoMeDi, HSP].
- **Hold out evaluation partners, including scripted probes** [Assistax, Intent].
- **Make sure the task actually needs coordination**, or every method looks equal [ZSC-Eval].

## References (new in this note)

- [Aljalbout] Aljalbout, Frank, Karl, van der Smagt. On the Role of the Action Space in Robot Manipulation Learning and Sim-to-Real Transfer. arXiv:2312.03673 (v2 2024). Read: abstract, discussion, conclusion.
- [Agarwal] Agarwal, Schwarzer, Castro, Courville, Bellemare. Deep RL at the Edge of the Statistical Precipice. NeurIPS 2021. arXiv:2108.13264. Read: abstract.
- [Andrychowicz] Andrychowicz et al. What Matters in On-Policy RL? A Large-Scale Empirical Study. ICLR 2021. arXiv:2006.05990. Read: §3 recommendations.
- [Assistax] Hinckeldey, Fosong, Rubavicius, Miller, McInroe, Zhang, Wollstadt, Albrecht, Ramamoorthy. Assistax: A Multi-Agent Hardware-Accelerated RL Benchmark for Assistive Robotics. RLC/RLJ 2026. arXiv:2507.21638. Read: §3 baselines and AHT.
- [Bjorck] Bjorck, Gomes, Weinberger. Is High Variance Unavoidable in RL? A Case Study in Continuous Control. ICLR 2022. arXiv:2110.11222. Read: abstract, §3–5.
- [Bog] Bogdanovic, Khadiv, Righetti. Learning Variable Impedance Control for Contact Sensitive Tasks. IEEE RA-L 5(4), 2020. arXiv:1907.07500. Read: method, results, discussion.
- [Cheng] Cheng, Verma, Orosz, Chaudhuri, Yue, Burdick. Control Regularization for Reduced Variance Reinforcement Learning (CORE-RL). ICML 2019, PMLR 97. arXiv:1905.05380. Read: §4–6.
- [CoLF] Despature, Shibata, Matsubara. CoLF: Learning Consistent Leader-Follower Policies for Vision-Language-Guided Multi-Robot Cooperative Transport. arXiv:2602.07776 (2026). *Abstract only.*
- [CoMeDi] Sarkar, Shih, Sadigh. Diverse Conventions for Human-AI Collaboration. NeurIPS 2023. arXiv:2310.15414. Read: user study.
- [Drive] RL authority allocation in shared steering: "Human-machine Authority Allocation in Indirect Cooperative Shared Steering Control with TD3 RL" (IEEE TVT, per repository page ro.uow.edu.au/test2021/10512, 403 on fetch) and arXiv:2512.23220. *Search snippets only.*
- [Harb] Harb, Bacon, Klissarov, Precup. When Waiting is not an Option: Learning Options with a Deliberation Cost. AAAI 2018. arXiv:1709.04571. Read: Amidar analysis.
- [Henderson] Henderson, Islam, Bachman, Pineau, Precup, Meger. Deep RL that Matters. AAAI 2018. arXiv:1709.06560. Read: seed section.
- [Huang22] Huang, Dossa, Raffin, Kanervisto, Wang. The 37 Implementation Details of Proximal Policy Optimization. ICLR 2022 Blog Track. iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
- [IPPO] de Witt, Gupta, Makoviichuk, Makoviychuk, Torr, Sun, Whiteson. Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge? arXiv:2011.09533 (2020). Read: abstract.
- [Juliani] Juliani, Ash. A Study of Plasticity Loss in On-Policy Deep RL. NeurIPS 2024. arXiv:2405.19153. Read: §4, discussion, conclusion.
- [Liu21] Liu, Li, Kuang, Darrell. Regularization Matters in Policy Optimization: An Empirical Study on Continuous Control. ICLR 2021. arXiv:1910.09191. Read: Tables 1–2 text, §5.
- [Liu24] Liu, Wang, Zhao, Hao, Yu. Role Dynamic Allocation of Human-Robot Cooperation Based on RL in an Installation of Curtain Wall. CMES 138(1):473–487, 2024. techscience.com/CMES/v138n1/54258. Read (via fetch summary).
- [Lyle24] Lyle, Zheng, Khetarpal, van Hasselt, Pascanu, Martens, Dabney. Disentangling the Causes of Plasticity Loss in Neural Networks. arXiv:2402.18762 (2024). Read: abstract, RL setup.
- [MAPPO] Yu, Velu, Vinitsky, Gao, Wang, Bayen, Wu. The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. NeurIPS 2022 Datasets & Benchmarks. arXiv:2103.01955. Read: §5.
- [MEP] Zhao et al. Maximum Entropy Population-Based Training for Zero-Shot Human-AI Coordination. AAAI 2023. arXiv:2112.11701. Read: Q5.
- [Moalla] Moalla, Miele, Pyatko, Pascanu, Gulcehre. No Representation, No Trust: Connecting Representation, Collapse, and Trust Issues in PPO. NeurIPS 2024. arXiv:2405.00662. Read: setup, interventions, conclusion.
- [Oh19] Oh, Toussaint, Mainprice. Learning Arbitration for Shared Autonomy by Hindsight Data Aggregation. RSS 2019 workshop. arXiv:1906.12280.
- [Oh21] Oh, Toussaint, Mainprice. Learning to Arbitrate Human and Robot Control using Disagreement between Sub-Policies. arXiv:2108.10634 (2021; venue not listed in the PDF). Read: §II, results, conclusion.
- [Peng] Peng, van de Panne. Learning Locomotion Skills Using DeepRL: Does the Choice of Action Space Matter? SCA 2017. arXiv:1611.01055. Read: introduction.
- [Reddy] Reddy, Dragan, Levine. Shared Autonomy via Deep Reinforcement Learning. RSS 2018. arXiv:1802.01744.
- [Schaff] Schaff, Walter. Residual Policy Learning for Shared Autonomy. RSS 2020. arXiv:2004.05097. Read: abstract, method.
- [Shazeer] Shazeer et al. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR 2017. arXiv:1701.06538. Read: load-balancing section.
- [SimBa] Lee, Hwang, Kim, Kim, Tai, Subramanian, Wurman, Choo, Stone, Seno. SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL. ICLR 2025. arXiv:2410.09754. Read: abstract, PPO/Craftax section. (SimbaV2, arXiv:2502.15280, uses SAC; PPO only as a baseline.)
- [Varin] Varin, Grossman, Kuindersma. A Comparison of Action Spaces for Learning Manipulation Tasks. IROS 2019. arXiv:1908.08659. *Abstract only.*
- [VICES] Martín-Martín, Lee, Gardner, Savarese, Bohg, Garg. Variable Impedance Control in End-Effector Space: An Action Space for RL in Contact-Rich Tasks. IROS 2019. arXiv:1906.08880. Read: §V results, conclusion.
- [ZSC-Eval] Wang et al. ZSC-Eval. NeurIPS 2024 D&B. arXiv:2310.05208. Read: §5 empirical findings.
- TrajeDi: Lupu, Cui, Hu, Foerster. Trajectory Diversity for Zero-Shot Coordination. ICML 2021, PMLR 139:7204–7213. *Abstract only.* LIPO: Charakorn, Manoonpong, Dilokthanakul. ICLR 2023. *Abstract and project page only.* HOLA: Li et al., arXiv:2607.04972 (2026). *Abstract only.*

Same-model note: this survey was compiled by one Claude agent; no independent skeptic reviewed it.
