# Role arbitration and role switching in physical human-robot collaboration

> Copied from co-carry-lab `docs/findings/role-arbitration-phri.md` @ c68431a (branch dev/doorway-learnability). Mentions of `RESULTS.md`, `IDEAS.md`, `../reviews/`, `sb3_*.py` or run ids refer to co-carry-lab; for results use `../RESULTS.md` here, for run ids `../GLOSSARY.md`.

Question: should leader/follower switching be designed (state machine, rules) or learned? Sources: physical human-robot interaction (pHRI) papers, checked at full text or abstract (Dec 2026). Complements `human-co-carry.md` (human-human evidence).

## Summary

- **Every human-tested role switch we found uses a few hand-designed force rules:** lead when the partner is silent or pushes your planned way; yield when they push against you, or hard for long [Li 2015; Mörtl 2012; Thobbi 2011].
- **Continuous blending lowers effort but is invisible; discrete states are legible but abrupt.** In an 18-person table carry, blending gave the lowest effort and fastest times; three discrete states gave the least disagreement but the most effort and least comfort; users trusted a constant-role robot most [Mörtl 2012].
- **Yield faster than you take over.** Designed schemes drop leadership 2-10x faster than they gain it [Mörtl 2012]. Likewise, the robot leads by default and yields quickly on disagreement [Li 2015; Losey 2018].
- **Learned role switching exists, but no study we found tests it against designed arbitration with people physically in the loop.** Switching learned from demonstrations gave results "not very robust" [Evrard 2009, per Jarrassé 2013]. A recent reinforcement learning (RL) carrier sets its role by external command and compares only learned variants [Du 2025].
- **Taking initiative is usually "silence means go".** The robot slowly takes over when the partner is passive or agrees, takes over when the partner tires [Peternel 2018], and backs off when its prediction is uncertain [Medina 2015].

## 1. Reviews and frameworks

- Losey et al. (2018) split shared control into intent detection, arbitration and communication. Roles change by supervised classifiers (hidden Markov models, Gaussian mixtures) or by "performance metrics", mainly how hard the human pushes. Their reading: the robot gains authority as prediction confidence grows and gives it back on disagreement.
- Jarrassé, Charalambous & Burdet (2012): roles follow from each partner's cost function and the game equilibrium, not from labels.
- Jarrassé, Sanguineti & Burdet (2013) review role assignment; a three-state role machine gave "no statistically significant improvement" in task measures, though it felt more "human-like" [Oguz 2010].

## 2. Allocation and switching methods

- **Homotopy blending** (Evrard & Kheddar 2009): one weight smoothly mixes a stiff leader controller and a zero-force follower controller. The weight was set externally, not inferred [Losey 2018].
- **Dynamic role allocation** (Mörtl 2012, table transport). Roles act only along the free direction where both can push. Signal: does the human's force sign match the robot's expected force? Under 10 N counts as "silent agreement" and the robot's share ramps up. Continuous scheme: rise 0.02, fall 0.04 per newton-second. Three-state scheme: rise 0.2/s, fall 2/s, with hysteresis (a buffer against flip-flopping).
- **Game-theoretic adaptation.** Li et al. (2015) adapt the robot's control share from measured force: with no human force it leads and finishes; under "persistently" strong force it follows; mixed roles in between. Lower error and effort than fixed roles. Later work estimates the human's goal or control law online and plays the game equilibrium [Li 2016; Li 2019], or merges the force-estimated human target with the robot's own [Takagi 2020].
- **Confidence-based switching.** Thobbi et al. (2011) lead in table lifting when motion prediction is confident, else follow. Medina, Lorenz & Hirche (2015) use risk-sensitive optimal control so the robot helps less where human behaviour is uncertain; better perceived helpfulness and lower effort than other assistance schemes.
- **What failed.** Discrete switching raised effort and discomfort and caused speed-up/slow-down jerks [Mörtl 2012]; a three-state machine gave no clear gain [Oguz 2010]. Humanoid carrying switched roles by hand ("instantly at will"), left the rule as a plug-in, and ran no multi-user study [Agravante 2019].

## 3. Continuous blending vs discrete states

Mörtl 2012 is the only direct comparison found: 18 people, within-subject, three conditions.

| Measure | Continuous blend | Three discrete states | Constant role |
|---|---|---|---|
| Completion time | fastest (p<0.001) | not different from constant | - |
| Human work | least (p<0.001) | most (p<0.001) | between |
| Disagreement | same as constant | lowest (p<0.001) | - |
| Comfort | - | lowest (p<0.01 vs constant) | - |
| Predictability | - | lower than constant (p<0.05) | highest trust |

Smooth blending was "not consciously perceived"; the robot sat near maximum effort and "users would only seldom take initiative". Discrete states were readable and raised users' sense of control. Conclusion: "no single interaction scheme can satisfy every aspect of interaction". Separately, a force-threshold role exchange beat equal control, and cues showing the current role helped users exploit it [Kucukyilmaz 2013].

## 4. Learned approaches

- Gaussian mixtures learned from demonstrations switched leader/follower with uninstructed users [Evrard 2009], but results were not robust and unlike human pairs [Jarrassé 2013].
- Gaussian-process RL on a PR2 robot sharing a ball-on-plank task with a human needed about 1 minute of data; "equal role sharing" came from giving the robot the human's cost [Ghadirzadeh 2016].
- Learned stiffness from demonstration [Rozo 2016] and RL-tuned damping [Dimeas 2015] cut effort, without explicit roles.
- A recurrent planner trained on human-human table carrying beat a sampling planner with humans in the loop and seemed more human-like [Ng 2023].
- COLA (Du 2025, preprint), an RL humanoid carrier: "leader" vs "follower" is chosen by an external goal command (zero = follow); baselines are other learned policies; 23 participants rated videos.
- A classifier labelled human-human carrying as harmony, conflict or passive at 86% accuracy from force and velocity [Madan 2015]: passivity is readable.

## 5. Taking initiative

The robot leads unasked when (a) partner force is near zero [Li 2015; Mörtl 2012]; (b) partner force agrees with its plan [Mörtl 2012; Thobbi 2011]; (c) its prediction is confident [Medina 2015; Thobbi 2011]; or (d) the partner tires: it follows and learns first, then takes the heavy part at a preset fatigue level [Peternel 2018]. A humanoid guessed intent to join proactively, but its leading phase was joystick-driven [Bussy 2012]. Too much initiative backfires: people stopped taking initiative [Mörtl 2012].

## What this means for us

- **Discrete vs continuous.** Blend continuously inside, but make role changes legible. The human evidence is a trade-off: smooth blending wins on effort, discrete states win on agreement and readability [Mörtl 2012]. An RL policy blends implicitly, so test whether a partner can *tell* who leads, not just effort.
- **Designed vs learned.** We found no head-to-head human test, so learned arbitration is open ground, but it needs a designed baseline to beat: a scripted arbiter like Li 2015 or Mörtl's continuous scheme (lead on silence/agreement, yield on persistent opposing force, yield faster than you take over). It is cheap and doubles as a "human-like" test partner. The demo's "human is boss" rule is this asymmetric yield.
- **Signals to read.** The sign of the partner's push along the free direction compared with the robot's plan (agree or disagree); its size and duration (intent to lead); near-zero force (passive, so take initiative slowly); and the robot's own prediction confidence. All are available from bar forces or joint-target offsets [Du 2025].
- **Testing.** Against strangers (held-out policies and scripted arbiters), run three probes: a passive partner, a persistent pusher, and a partner who changes its mind halfway. Report effort (work), disagreement (Mörtl's measure: opposing interaction forces weighted by time, ignoring forces under 1 N), and success. For humans, follow Mörtl's design: within-subject, Latin-square order, about 18 people, NASA Task Load Index (NASA-TLX) plus predictability and trust ratings. Expect objective and subjective scores to disagree, and write both bars before collecting data.

## References

- Agravante, Cherubini, Sherikov, Wieber, Kheddar (2019). Human-humanoid collaborative carrying. IEEE Trans. Robotics 35(4):833-846. doi:10.1109/TRO.2019.2914350
- Bussy, Gergondet, Kheddar, Keith, Crosnier (2012). Proactive behavior of a humanoid robot in a haptic transportation task with a human partner. IEEE RO-MAN, 962-967. doi:10.1109/ROMAN.2012.6343874
- Dimeas, Aspragathos (2015). Reinforcement learning of variable admittance control for human-robot co-manipulation. IEEE/RSJ IROS, 1011-1016. doi:10.1109/IROS.2015.7353494
- Du, Li, Jia, Lin, Zhou, Liang, Yang, Huang (2025). Learning human-humanoid coordination for collaborative object carrying. arXiv:2510.14293 (preprint).
- Evrard, Kheddar (2009). Homotopy switching model for dyad haptic interaction in physical collaborative tasks. World Haptics, 45-50. doi:10.1109/WHC.2009.4810879
- Evrard, Gribovskaya, Calinon, Billard, Kheddar (2009). Teaching physical collaborative tasks: object-lifting case study with a humanoid. IEEE-RAS Humanoids, 399-404. doi:10.1109/ICHR.2009.5379513
- Ghadirzadeh, Bütepage, Maki, Kragic, Björkman (2016). A sensorimotor reinforcement learning framework for physical human-robot interaction. IEEE/RSJ IROS, 2682-2688. doi:10.1109/IROS.2016.7759417
- Jarrassé, Charalambous, Burdet (2012). A framework to describe, analyze and generate interactive motor behaviors. PLoS ONE 7(11):e49945. doi:10.1371/journal.pone.0049945
- Jarrassé, Sanguineti, Burdet (2013). Slaves no longer: review on role assignment for human-robot joint motor action. Adaptive Behavior 22(1):70-82. doi:10.1177/1059712313481044
- Kucukyilmaz, Sezgin, Basdogan (2013). Intention recognition for dynamic role exchange in haptic collaboration. IEEE Trans. Haptics 6(1):58-68. doi:10.1109/ToH.2012.21
- Li, Tee, Chan, Yan, Chua, Limbu (2015). Continuous role adaptation for human-robot shared control. IEEE Trans. Robotics 31(3):672-681. doi:10.1109/TRO.2015.2419873
- Li, Tee, Yan, Chan, Wu (2016). A framework of human-robot coordination based on game theory and policy iteration. IEEE Trans. Robotics 32(6):1408-1418. doi:10.1109/TRO.2016.2597322
- Li, Carboni, Gonzalez, Campolo, Burdet (2019). Differential game theory for versatile physical human-robot interaction. Nature Machine Intelligence 1:36-43. doi:10.1038/s42256-018-0010-3
- Losey, McDonald, Battaglia, O'Malley (2018). A review of intent detection, arbitration, and communication aspects of shared control for physical human-robot interaction. Applied Mechanics Reviews 70(1):010804. doi:10.1115/1.4039145
- Madan, Kucukyilmaz, Sezgin, Basdogan (2015). Recognition of haptic interaction patterns in dyadic joint object manipulation. IEEE Trans. Haptics 8(1):54-66. doi:10.1109/TOH.2014.2384049
- Medina, Lorenz, Hirche (2015). Synthesizing anticipatory haptic assistance considering human behavior uncertainty. IEEE Trans. Robotics 31(1):180-190. doi:10.1109/TRO.2014.2387571
- Mörtl, Lawitzky, Kucukyilmaz, Sezgin, Basdogan, Hirche (2012). The role of roles: physical cooperation between humans and robots. IJRR 31(13):1656-1674. doi:10.1177/0278364912455366
- Ng, Liu, Kennedy (2023). It takes two: learning to plan for human-robot cooperative carrying. IEEE ICRA, 7526-7532. doi:10.1109/ICRA48891.2023.10161386
- Oguz, Kucukyilmaz, Sezgin, Basdogan (2010). Haptic negotiation and role exchange for collaboration in virtual environments. IEEE Haptics Symposium, 371-378. doi:10.1109/HAPTIC.2010.5444628
- Peternel, Tsagarakis, Caldwell, Ajoudani (2018). Robot adaptation to human physical fatigue in human-robot co-manipulation. Autonomous Robots 42(5):1011-1021. doi:10.1007/s10514-017-9678-1
- Rozo, Calinon, Caldwell, Jiménez, Torras (2016). Learning physical collaborative robot behaviors from human demonstrations. IEEE Trans. Robotics 32(3):513-527. doi:10.1109/TRO.2016.2540623
- Takagi, Li, Burdet (2020). Flexible assimilation of human's target for versatile human-robot physical interaction. IEEE Trans. Haptics 14(2):421-431. doi:10.1109/TOH.2020.3039725
- Thobbi, Gu, Sheng (2011). Using human motion estimation for human-robot cooperative manipulation. IEEE/RSJ IROS, 2873-2878. doi:10.1109/IROS.2011.6094904
