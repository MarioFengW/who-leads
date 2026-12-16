# Designed roles vs learned partner modelling: what the literature says

> Copied from co-carry-lab `docs/findings/roles-and-partner-modeling.md` @ c68431a (branch dev/doorway-learnability). Mentions of `RESULTS.md`, `IDEAS.md`, `../reviews/`, `sb3_*.py` or run ids refer to co-carry-lab; for results use `../RESULTS.md` here, for run ids `../GLOSSARY.md`.

Dec 16, 2026; primary sources only (numbers quoted from the paper PDFs). Acronyms: RL = reinforcement learning; MARL = multi-agent RL; ZSC = zero-shot coordination (working with a partner never seen in training); SP = self-play; XP = cross-play (pairing separately trained agents); HRI = human-robot interaction.

## Summary
- **The field fixes "strangers clash" mainly through the training partners, not role machinery.** Other-Play (symmetry-relabelled partners) and Fictitious Co-Play (a pool of partners and their past checkpoints) both use one plain network and beat self-play with real humans [3, 4].
- **Designed partner types are a legitimate, published approach.** Ad hoc teamwork defines the problem as "no pre-coordination" [1], and PLASTIC's library of teammate models/policies was published in *Artificial Intelligence* [2]. The line not to cross: giving both robots a shared role label at test time. That is pre-coordination, not inference.
- **Predicting the partner helps when the target is grounded and the partner pool is varied.** Examples: partner actions as an auxiliary task [8], partner representations from your own observations [9], a latent strategy for partners who change [7]. A hand-written partner model helps only if it is exactly right [5].
- **Learned roles (ROMA, RODE) mean one network conditioned on a learned role vector or action subset, not separate networks** [11, 12]. Switching among a library exists (PLASTIC-Policy [2]) but is rarer in recent RL.
- **Leader–follower is one role structure among several.** Human pairs carrying a simulated beam form consistent leader–follower roles only under strong haptic coupling [18], roles swap over time [16], and the standard taxonomy lists four role types [26]. Built-in symmetry gets published when it is a general principle with guarantees and ablations [3, 13], although the bitter lesson warns against building in "multiple agents, or symmetries" [21].

## 1. Zero-shot coordination and ad hoc teamwork
- Ad hoc teamwork: cooperate with unknown teammates "without pre-coordination", judged across a range of teammates [1].
- **Explicit types.** PLASTIC plans with models of past teammates (PLASTIC-Model) or picks among policies learned for past teammates (PLASTIC-Policy). Tested with 40+ unknown pursuit teams and 7 RoboCup 2D teams by independent developers [2].
- **Emergent, symmetry-based.** Other-Play relabels the partner by designer-supplied symmetries so arbitrary conventions stop paying. Hanabi cross-play (max 25): base 2.52, +Other-Play 15.32, +grounded auxiliary prediction 17.65, both 22.07. Twenty human players scored 15.75 with the Other-Play bot vs 9.15 with the best self-play bot [3]. A follow-up shows that Other-Play alone does not break ties between incompatible optima [6].
- **Emergent, population-based.** Fictitious Co-Play best-responds to many self-play partners and their past checkpoints. With 114 humans in a cooking game it beat every baseline on score (all p < 0.001) and preference (all p < 0.05); past checkpoints were critical (p < 0.001) [4]. Trajectory Diversity [22], Maximum Entropy Population training (MEP) [23] and LIPO (learning incompatible policies) [24] diversify the pool differently. None uses explicit roles.
- Self-play agents coordinate poorly with a model of human play; gains came from adapting to the human [5].

## 2. Partner and intention modelling inside RL
- **ToMnet** meta-learns a prior over agent behaviour from a population, then infers a new agent's traits and beliefs from a few observations. Only the training population is designed [10].
- **LILI** (Learning and Influencing Latent Intent) conditions the policy on a learned latent of the partner's changing strategy. Real-robot air hockey: 91% blocks vs 44% for soft actor-critic (SAC); against an expert human 29/40 vs 18/40 [7].
- **Auxiliary partner-action prediction** stabilised learning and beat plain A3C (asynchronous advantage actor-critic) on a cooperative object-transport task [8].
- **Own-observation partner encoding:** an encoder–decoder trained on partner observations/actions as targets, using only the agent's own observations at run time, beat baselines in cooperative, competitive and mixed tasks [9].
- **When it helps.** Grounded targets (card playability [3], partner actions [8], partner strategy [7]) help; a hand-written model helped a planner only when exactly right [5]. In physical tasks people estimate the partner's goal from interaction force, and a robot built on that model helped as much as a human partner [17].

## 3. Role-based MARL
- **ROMA:** roles are not predefined. A stochastic role embedding, shaped by two regularisers, conditions one shared policy. In StarCraft, roles split by function: the healer's role separated by 6M steps, and on another map two units learned to walk forward one at a time to set off enemy suicide units while the rest waited [11].
- **RODE:** clusters actions by effect into role action spaces; a slower selector picks roles. Best on 9 of 14 StarCraft maps (ICLR abstract; arXiv draft says 10), transfers to 3x the agents [12].
- **Hierarchical skills:** a high level picks complementary latent skills learned with a decodability reward, no hand-made skill rewards [25].
- In all three, the *number* of roles or skills is a designed choice, but their *content* is learned.

## 4. Leader–follower (Stackelberg) structure
- In MARL, Stackelberg search targets asymmetric games (security games, mechanism design); a contextual follower (one network conditioned on the leader's policy) was far more sample-efficient. The leader is fixed by the game, not inferred [14].
- In HRI, Sadigh et al. let the robot "play first and force a best response from the human" as a shortcut to avoid infinite regress, not a claim about people [19]. Kwon et al. model leader–follower graphs that *emerge* in human teams [20].
- **Human co-manipulation.** Human pairs on a crank developed distinct roles through touch alone; a human-imitating robot passed as human but showed no role split and no team gain [27]. In a simulated beam carry, consistent leader–follower roles emerged only under strong haptic feedback [18]. In robot–human load transport, dynamic role allocation beat static allocation objectively, with a subjective trade-off [15].
- **One structure among several.** Jarrassé et al.'s taxonomy derives roles from each agent's cost and lists co-activity, master–slave, teacher–student and partner–partner collaboration [26]. Human pairs switch who leads during a task [16].

## 5. Designed inductive bias vs pure learning
- Sutton argues that general methods that use computation win in the long run, and that we should build in "only the meta-methods", not knowledge such as "multiple agents, or symmetries" [21].
- Yet symmetry structure is published at top venues: Other-Play (ICML) [3], equivariant ZSC networks (NeurIPS; guarantees, state-of-the-art Hanabi XP) [13]. Our reading of what got accepted (not a stated rule): structure counts as a contribution when it (a) encodes a general property such as symmetry or "no pre-coordination" rather than task-specific behaviour, (b) uses no privileged test-time information, (c) is ablated against the learned alternative, and (d) is evaluated with unseen partners.

## What this means for us
**Is a designed role/state machine cheating?** No, if each robot infers its state from its own sensing (bar force, partner motion) and it is reported as a design choice against a plain-RL baseline [2, 7, 15]. Yes, for a ZSC claim, if both robots get a shared or consistent role label at test time: that is pre-coordination [1]. Weaker science if the states hard-code the answer ("left robot always leads").

**One network for both roles, or switching networks?** One network conditioned on an inferred role/partner latent [9, 11, 14]. Separate networks need a switching rule whose failure is two strangers both picking "leader" (our leader × leader = 0/840, `ROLE-PLAN.md`), and humans swap leadership mid-task [16].

**What to predict about the partner?** Grounded, short-horizon targets: its intended side around the post [17] and its next action or bar force [8], from own observations only [9]. Our earlier "partner prediction does not help" is consistent with this: prediction pays off only once the partner pool is varied, so test it after diversity exists.

**What to test first.** Crux: *one policy trained against a varied partner pool coordinates with strangers better than self-play.* Cheapest, eval-only: the cross-play matrix of existing checkpoints (SP minus XP gap; at least 2 seeds, 128 episodes per cell). Next single change (needs the 5-line check-in): an FCP-style pool with past checkpoints [4]. Then an auxiliary partner-side prediction head; a designed role state machine last, as a comparison arm.

## References
1. Stone, Kaminka, Kraus, Rosenschein. Ad Hoc Autonomous Agent Teams: Collaboration without Pre-Coordination. AAAI 2010. DOI 10.1609/aaai.v24i1.7529
2. Barrett, Rosenfeld, Kraus, Stone. Making Friends on the Fly: Cooperating with New Teammates. *Artificial Intelligence* 242, 2017. DOI 10.1016/j.artint.2016.10.005
3. Hu, Lerer, Peysakhovich, Foerster. "Other-Play" for Zero-Shot Coordination. ICML 2020, PMLR 119:4399–4410. arXiv 2003.02979
4. Strouse, McKee, Botvinick, Hughes, Everett. Collaborating with Humans without Human Data. NeurIPS 2021. arXiv 2110.08176
5. Carroll, Shah, Ho, Griffiths, Seshia, Abbeel, Dragan. On the Utility of Learning about Humans for Human-AI Coordination. NeurIPS 2019. arXiv 1910.05789
6. Treutlein, Dennis, Oesterheld, Foerster. A New Formalism, Method and Open Issues for Zero-Shot Coordination. ICML 2021, PMLR 139:10413–10423. arXiv 2106.06613
7. Xie, Losey, Tolsma, Finn, Sadigh. Learning Latent Representations to Influence Multi-Agent Interaction. CoRL 2020. arXiv 2011.06619
8. Hernandez-Leal, Kartal, Taylor. Agent Modeling as Auxiliary Task for Deep Reinforcement Learning. AIIDE 2019. arXiv 1907.09597
9. Papoudakis, Christianos, Albrecht. Agent Modelling under Partial Observability for Deep Reinforcement Learning. NeurIPS 2021. arXiv 2006.09447
10. Rabinowitz, Perbet, Song, Zhang, Eslami, Botvinick. Machine Theory of Mind. ICML 2018, PMLR 80:4218–4227. arXiv 1802.07740
11. Wang, Dong, Lesser, Zhang. ROMA: Multi-Agent Reinforcement Learning with Emergent Roles. ICML 2020. arXiv 2003.08039
12. Wang, Gupta, Mahajan, Peng, Whiteson, Zhang. RODE: Learning Roles to Decompose Multi-Agent Tasks. ICLR 2021. arXiv 2010.01523
13. Muglich, Schroeder de Witt, van der Pol, Whiteson, Foerster. Equivariant Networks for Zero-Shot Coordination. NeurIPS 2022. arXiv 2210.12124
14. Gerstgrasser, Parkes. Oracles & Followers: Stackelberg Equilibria in Deep Multi-Agent Reinforcement Learning. ICML 2023, PMLR 202:11213–11236. arXiv 2210.11942
15. Mörtl, Lawitzky, Küçükyılmaz, Sezgin, Başdoğan, Hirche. The Role of Roles: Physical Cooperation between Humans and Robots. *IJRR* 31(13), 2012. DOI 10.1177/0278364912455366
16. Losey, McDonald, Battaglia, O'Malley. A Review of Intent Detection, Arbitration, and Communication Aspects of Shared Control for Physical Human–Robot Interaction. *Applied Mechanics Reviews* 70(1), 2018. DOI 10.1115/1.4039145
17. Takagi, Ganesh, Yoshioka, Kawato, Burdet. Physically Interacting Individuals Estimate the Partner's Goal to Enhance Their Movements. *Nature Human Behaviour* 1, 0054, 2017. DOI 10.1038/s41562-017-0054
18. Takai, Fu, Doibata, Lisi, Tsuchiya, Mojtahedi, Yoshioka, Kawato, Morimoto, Santello. Learning Acquisition of Consistent Leader–Follower Relationships Depends on Implicit Haptic Interactions. *Scientific Reports* 13:3476, 2023. DOI 10.1038/s41598-023-29722-6
19. Sadigh, Sastry, Seshia, Dragan. Planning for Autonomous Cars that Leverage Effects on Human Actions. RSS 2016. DOI 10.15607/RSS.2016.XII.029
20. Kwon, Li, Bucquet, Sadigh. Influencing Leading and Following in Human-Robot Teams. RSS 2019. DOI 10.15607/RSS.2019.XV.075
21. Sutton. The Bitter Lesson. Blog post, March 13, 2019. http://www.incompleteideas.net/IncIdeas/BitterLesson.html
22. Lupu, Cui, Hu, Foerster. Trajectory Diversity for Zero-Shot Coordination. ICML 2021, PMLR 139:7204–7213
23. Zhao et al. Maximum Entropy Population-Based Training for Zero-Shot Human-AI Coordination. AAAI 2023. DOI 10.1609/aaai.v37i5.25758. arXiv 2112.11701
24. Charakorn, Manoonpong, Dilokthanakul. Generating Diverse Cooperative Agents by Learning Incompatible Policies. ICLR 2023. OpenReview UkU05GOH7_6
25. Yang, Borovikov, Zha. Hierarchical Cooperative Multi-Agent Reinforcement Learning with Skill Discovery. AAMAS 2020. arXiv 1912.03558
26. Jarrassé, Charalambous, Burdet. A Framework to Describe, Analyze and Generate Interactive Motor Behaviors. *PLoS ONE* 7(11): e49945, 2012. DOI 10.1371/journal.pone.0049945
27. Reed, Peshkin. Physical Collaboration of Human-Human and Human-Robot Teams. *IEEE Transactions on Haptics* 1(2):108–120, 2008. DOI 10.1109/TOH.2008.13

Not confirmed here: MEP's human-study numbers [23] (only qualitative claims were checked). The ToMnet, ROMA and RODE results are summarised from their abstracts and, for ROMA, from the paper text; none of these works was tested with humans.
