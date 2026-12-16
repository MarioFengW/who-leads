# How humans co-carry without talking (literature note, Dec 16 2026)

> Copied from co-carry-lab `docs/findings/human-co-carry.md` @ c68431a (branch dev/doorway-learnability). Mentions of `RESULTS.md`, `IDEAS.md`, `../reviews/`, `sb3_*.py` or run ids refer to co-carry-lab; for results use `../RESULTS.md` here, for run ids `../GLOSSARY.md`.

How do two people carrying an object without talking share intent, pick roles, and break ties, and what does that mean for our RL (reinforcement learning) training? Every source was checked at its abstract or full text; numbers come from the papers.

## Summary

- **Touch carries real intent, but it is slow and ambiguous on its own.** Partners can read a goal direction through a handle at 83-87% accuracy (chance 8%), but only after practice and about 30 s per probe. Carrying with touch only (follower blindfolded) works but takes about 47% longer.
- **People treat the partner's push as evidence about the goal, not as a command.** The model that best fits human data has each person estimate the partner's target from the force. Replaying recorded forces, or a robot that only mimics forces, gives no benefit.
- **Roles come from the situation, not the person.** Stable leader-follower roles formed only with stiff coupling *and* an asymmetric task. In the symmetric version no consistent roles formed. Swapping people did not change which position led.
- **Ties: geometry first, then probing, then culture.** Pedestrians just steer around a partner who is offset more than 0.25 m to one side. Only head-on cases need a left/right decision, and there people slow down. Dyads carrying a tray settle left or right through push-pull "probing" bouts (49/51% split). Fixed side habits are learned cultural conventions, which strangers do not share.
- **Leaders make themselves readable.** A person who alone knows the goal spontaneously exaggerates and steadies their movement. Signalling costs effort, so it is used most when intent is ambiguous, and leaders tune it to past interactions.

## 1. Haptic (touch/force) communication of intent

- With no motion, a leader can communicate one of 12 directions by changing arm stiffness alone. Followers inferred it at 87.3% (with vision) and 83.3% (without vision) after practice, below 60% at first. Vision made no difference (p = 0.485). Each trial took about 30 s, which the authors call too slow for many uses [Mojtahedi 2017].
- Carrying a 10.3 kg, 1.22 m board with the follower blindfolded and no talking, all six tasks were completed. Completion time was about 47% longer, and orientation control was worse. Median interaction force on the largest axis was about 8 N [Jensen 2021].
- Internal forces are **not minimised**: partners keep pulling the object apart, and a torque "trigger" from the leader predicted the start of 75% (35/46) of lateral moves [Mielke 2017]. Pole-moving dyads produce more overlapping force than individuals, more so when coordination is harder. The authors read this as building a touch channel [van der Wel 2011].
- Small forces (10-30 N) act as cues, not help, in partner dance [Sawers 2017]. Linked groups of 2-4 coordinate "in seconds" [Takagi 2019]; a stiffer link carries more information [Takagi 2018].

## 2. Leader-follower roles

- Dyads in a target task beat individuals and show role specialisation in their force profiles that, per the authors, could only have been negotiated by touch. A robot mimicking human behaviour produced no specialisation and no dyad benefit [Reed & Peshkin 2008].
- In a simulated beam carry (24 dyads), consistent roles emerged only with strong haptic coupling (400 N/m), not with none. The left position always led, because of a small difference in lever arm. Swapping people did not change this, and a symmetric version (a companion study the paper cites) gave no consistent roles [Takai 2023].
- Roles and switching follow from each agent's cost and the task constraints [Jarrassé 2012]. In human-robot load carrying, force-based role switching beat a fixed role on objective measures, with trade-offs in user ratings [Mörtl 2012].

## 3. Breaking ties (which side to pass)

- Pedestrians simply steer when the other is to one side (|x| > 0.25 m); a left/right decision, with slowing, happens only head-on. A slight right bias grows when both move; the authors call it a self-reinforcing **convention**, not body asymmetry, whose direction differs by region (Japan: left) [Moussaïd 2009].
- In a two-person tray carry around an obstacle (112 trials), dyads went right or left 49/51%. They settled the choice through push-pull bouts ("negotiation with tension/compression") before committing. Force alone was ambiguous, and force plus velocity resolved it [Rysbek 2021]. The touch channel especially helps in shared-decision situations [Groten 2013].
- Theory: conventions solve coordination problems with several equally good equilibria, without agreement [Lewis 1969]; absent one, people pick a "focal point" each expects the other to pick [Schelling 1960], which differs from what they pick when not coordinating ("primary salience") [Mehta 1994].
- For extended objects, a sideways push at one end is ambiguous: it could mean "slide sideways" or "turn". Followers often guessed wrong and began turning until the leader added a torque cue [Mielke 2017].

## 4. Predicting the partner's goal; "two is better than one"

- Linked by a soft virtual spring, both the worse *and* the better partner track better. Replaying recorded forces made both worse. Only 2 of 54 people noticed they were linked to a person [Ganesh 2014].
- The best model is "interpersonal goal integration": estimate the partner's target from the force and fuse it with your own view. It beats "follow the better partner" and "no computation". A robot built on it helped humans as much as a human partner did, even when the robot was worse at the task (t(11) = 3.7) [Takagi 2017].

## 5. Signalling and readable movement

- Theory: signalling is a normal action altered to make your goal easy to tell apart, a cost-benefit trade-off used most when intent is ambiguous; their example is pushing a carried table to show where it goes [Pezzulo 2013; Pezzulo 2019].
- Leaders who alone know the goal exaggerate key features and reduce variability unprompted [Sacheli 2013], tune signals to past interactions [Candidi 2015], and make themselves predictable [Vesper 2011]. Partners who can see each other exaggerate curvature to signal timing [Vesper 2016]. "Legible" motion can conflict with "predictable" motion [Dragan 2013].

## 6. Human-robot co-carrying

- Robots that estimate human intent to take initiative or swap roles [Bussy 2012; Mörtl 2012; Kucukyilmaz 2013], whole-body humanoid carrying [Agravante 2019], and a goal-integration partner [Takagi 2017] all use hand-designed estimators. None learns tie-breaking with RL.

## Implications for our RL training

1. **Observe the wrench, not just net force.** Humans read torque and internal force. Force without velocity is ambiguous, and so is a sideways push at one bar end [Mielke 2017; Rysbek 2021]. Give each Mover grip force, torque and bar velocity, and check a push is distinguishable from a turn.
2. **Do not penalise internal force heavily.** Humans keep it non-zero because it carries information [Mielke 2017; van der Wel 2011]. An effort/tension penalty can teach Movers to go soft, and a soft link carries less information [Takagi 2018]: a cheap-to-test candidate cause of "ignores the partner's push".
3. **Make the partner's push necessary evidence.** People use force as evidence about the goal [Takagi 2017]. A follower reads pushes only if its own view cannot settle the goal, so train with an information gap (one Mover knows the side), not more varied data.
4. **Train against reactive partners, never replays.** Replayed forces hurt both partners, and force-mimicking robots gave no benefit [Ganesh 2014; Reed & Peshkin 2008]. Scripted pushers will not teach a closed-loop channel.
5. **Geometry first, a negotiation behaviour at exact ties.** Humans let the scene decide when it can and slow down and probe only head-on [Moussaïd 2009; Rysbek 2021]. A mirror-symmetric policy does the first part; at exact ties, do not penalise a short probing phase. Strangers share no convention [Lewis 1969].
6. **Let roles follow information and geometry, not identity.** Roles formed from task asymmetry and stayed with the position when people swapped [Takai 2023]. Role switching on force beat fixed roles [Mörtl 2012]. Do not hard-wire a leader index.
7. **Reward legibility indirectly.** Leaders signal when the follower's success depends on it [Sacheli 2013; Pezzulo 2013]. Tie the informed Mover's reward to joint success with a follower that must infer the side; an explicit "follower guessed right" bonus is the hand-made fallback.
8. **Partner-goal head.** An auxiliary prediction of the partner's intended side from the force history is the RL analogue of goal integration [Takagi 2017].

**Our current ideas against this evidence**
- *Touch as tie-break channel*: **supported, with costs**: slow, ambiguous, learned with practice, needs a stiff link and a live partner; humans mostly avoid needing it via geometry.
- *Mirror-symmetric brain*: **supported** as the "geometry first" layer [Moussaïd 2009; Takai 2023]. At true ties humans fall back on culture or negotiation, so symmetry alone leaves exact ties open.
- *Side-told leader*: **supported in form.** Human studies use this setup [Jensen 2021] and told leaders signal unasked [Sacheli 2013], but followers need practice and leaders signal only if it pays. Our "untold robot does not follow" fits a follower with no reason to read force (points 2-3).
- *Partner memory*: **weakly supported.** Leaders use interaction history [Candidi 2015] and conventions form over encounters [Moussaïd 2009], but the core mechanism is within-trial goal inference over seconds.

## Open questions / what we cannot test yet

- Humans also see the partner's body and gaze and can fall back on speech; vision changes their strategy [Vesper 2016].
- No study we found measures *how fast* human co-carriers resolve left or right around an obstacle, or which side they pick when the obstacle is off-centre. Rysbek 2021 is the closest, with 5 dyads and no timing reported.
- Shared culture (side conventions), trust, comfort, and the effect of walking-gait oscillation [Lanini 2017: gaits synchronise in more than 70% of stretcher trials] cannot be tested in simulation.
- Whether humans would read our Movers' pushes needs a human-in-the-loop study.

## References

- Agravante, Cherubini, Sherikov, Wieber, Kheddar (2019). Human-humanoid collaborative carrying. IEEE Trans. Robotics 35(4):833-846. doi:10.1109/TRO.2019.2914350
- Bussy, Gergondet, Kheddar, Keith, Crosnier (2012). Proactive behavior of a humanoid robot in a haptic transportation task with a human partner. IEEE RO-MAN, 962-967. doi:10.1109/ROMAN.2012.6343874
- Candidi, Curioni, Donnarumma, Sacheli, Pezzulo (2015). Interactional leader-follower sensorimotor communication strategies during repetitive joint actions. J. R. Soc. Interface. doi:10.1098/rsif.2015.0644
- Dragan, Lee, Srinivasa (2013). Legibility and predictability of robot motion. ACM/IEEE HRI, 301-308. doi:10.1109/HRI.2013.6483603
- Ganesh, Takagi, Osu, Yoshioka, Kawato, Burdet (2014). Two is better than one: physical interactions improve motor performance in humans. Sci. Rep. 4:3824. doi:10.1038/srep03824
- Groten, Feth, Klatzky, Peer (2013). The role of haptic feedback for the integration of intentions in shared task execution. IEEE Trans. Haptics 6(1):94-105. doi:10.1109/TOH.2012.2
- Jarrassé, Charalambous, Burdet (2012). A framework to describe, analyze and generate interactive motor behaviors. PLoS ONE 7(11):e49945. doi:10.1371/journal.pone.0049945
- Jensen, Salmon, Killpack (2021). Trends in haptic communication of human-human dyads: toward natural human-robot co-manipulation. Front. Neurorobot. 15. doi:10.3389/fnbot.2021.626074
- Kucukyilmaz, Sezgin, Basdogan (2013). Intention recognition for dynamic role exchange in haptic collaboration. IEEE Trans. Haptics 6(1):58-68. doi:10.1109/ToH.2012.21
- Lanini, Duburcq, Razavi, Le Goff, Ijspeert (2017). Interactive locomotion: investigation and modeling of physically-paired humans while walking. PLoS ONE 12(9):e0179989. doi:10.1371/journal.pone.0179989
- Lewis (1969). Convention: A Philosophical Study. Harvard University Press.
- Mehta, Starmer, Sugden (1994). The nature of salience: an experimental investigation of pure coordination games. Am. Econ. Rev. 84(3):658-673. (Content known only via abstract-level and citing sources.)
- Mielke, Townsend, Killpack (2017). Analysis of rigid extended object co-manipulation by human dyads: lateral movement characterization. RSS XIII. arXiv:1702.00733
- Mojtahedi, Whitsell, Artemiadis, Santello (2017). Communication and inference of intended movement direction during human-human physical interaction. Front. Neurorobot. 11:21. doi:10.3389/fnbot.2017.00021
- Mörtl, Lawitzky, Kucukyilmaz, Sezgin, Basdogan, Hirche (2012). The role of roles: physical cooperation between humans and robots. IJRR 31(13):1656-1674. doi:10.1177/0278364912455366
- Moussaïd, Helbing, Garnier, Johansson, Combe, Theraulaz (2009). Experimental study of the behavioural mechanisms underlying self-organization in human crowds. Proc. R. Soc. B 276:2755-2762. doi:10.1098/rspb.2009.0405
- Pezzulo, Donnarumma, Dindo (2013). Human sensorimotor communication: a theory of signaling in online social interactions. PLoS ONE 8(11):e79876. doi:10.1371/journal.pone.0079876
- Pezzulo, Donnarumma, Dindo, D'Ausilio, Konvalinka, Castelfranchi (2019). The body talks: sensorimotor communication and its brain and kinematic signatures. Phys. Life Rev. doi:10.1016/j.plrev.2018.06.014
- Reed, Peshkin (2008). Physical collaboration of human-human and human-robot teams. IEEE Trans. Haptics 1(2):108-120. doi:10.1109/TOH.2008.13
- Rysbek, Oh, Abbasi, Žefran, Di Eugenio (2021). Physical action primitives for collaborative decision making in human-human manipulation. IEEE RO-MAN. doi:10.1109/RO-MAN50785.2021.9515363
- Sacheli, Tidoni, Pavone, Aglioti, Candidi (2013). Kinematics fingerprints of leader and follower role-taking during cooperative joint actions. Exp. Brain Res. doi:10.1007/s00221-013-3459-7
- Sawers, Bhattacharjee, McKay, Hackney, Kemp, Ting (2017). Small forces that differ with prior motor experience can communicate movement goals during human-human physical interaction. J. NeuroEng. Rehabil. 14. doi:10.1186/s12984-017-0217-2
- Schelling (1960). The Strategy of Conflict. Harvard University Press.
- Takagi, Ganesh, Yoshioka, Kawato, Burdet (2017). Physically interacting individuals estimate the partner's goal to enhance their movements. Nat. Hum. Behav. 1:0054. doi:10.1038/s41562-017-0054
- Takagi, Usai, Ganesh, Sanguineti, Burdet (2018). Haptic communication between humans is tuned by the hard or soft mechanics of interaction. PLoS Comput. Biol. doi:10.1371/journal.pcbi.1005971
- Takagi, Hirashima, Nozaki, Burdet (2019). Individuals physically interacting in a group rapidly coordinate their movement by estimating the collective goal. eLife. doi:10.7554/eLife.41328
- Takai, Fu, Doibata, Lisi, Tsuchiya, Mojtahedi, Yoshioka, Kawato, Morimoto, Santello (2023). Learning acquisition of consistent leader-follower relationships depends on implicit haptic interactions. Sci. Rep. 13:3476. doi:10.1038/s41598-023-29722-6
- van der Wel, Knoblich, Sebanz (2011). Let the force be with us: dyads exploit haptic coupling for coordination. J. Exp. Psychol. Hum. Percept. Perform. 37:1420-1431. doi:10.1037/a0022337
- Vesper, van der Wel, Knoblich, Sebanz (2011). Making oneself predictable: reduced temporal variability facilitates joint action coordination. Exp. Brain Res. 211:517-530. doi:10.1007/s00221-011-2706-z
- Vesper, Schmitz, Safra, Sebanz, Knoblich (2016). The role of shared visual information for joint action coordination. Cognition 153:118-123. doi:10.1016/j.cognition.2016.05.002
