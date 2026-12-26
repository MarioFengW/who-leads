# How many bits help two arms cooperate?

## PC pilot

Run `bash demos.sh` and, after the data lock is taken, `bash pilot.sh` in a second session. Both use the patched PC RoboFactory checkout and its robofactory conda environment. The queue waits for the first prepared task, then runs training serially on the PC GPU. Each task gets 150 successful standard planner demonstrations, a 2% validation split, training seed 100 and roughly 35k optimizer updates per arm. Parallel planner workers may revisit a scene after failed attempts. The data script reports the distinct seed count and checks that held-out scenes are disjoint.

- Place Food tests whether sharing lid-opening progress helps the food arm place its object.
- Two Robots Stack Cube tests whether the second arm benefits from knowing the first arm's progress in placing the base cube.

The primary outcome is ordinary task success on paired scenes 1000–1049, with the same scene-specific diffusion seed and 200-decision cap. Run `python3 report.py` to see paired gains and losses. Only completed, valid pairs count. Check logs in ~/RoboFactory_rx/robofactory/comm. The generated datasets and checkpoints stay under that RoboFactory checkout.

Local and Peer have identical input shape and initialization. Local gets zero padding, Peer receives the partner's last three 8D commands, including gripper, at each chunk boundary. Both use their own camera history and last commands. On reset, use initial joint positions and open gripper. The stock converter uses action[t] as state[t] even though the RGB precedes that action. Both arms here use action[t-1] to prevent target leakage. Compare against the matched Local control. Historical scores are task selection evidence only.

## Follow-up design

This first comparison measures command sharing only. It cannot establish an upper bound for communication. Inspect per-arm effects by withholding messages in either direction at evaluation and use a shuffled-message control to check reliance on scene-specific information. For a trained capacity curve, send one discrete symbol from a vocabulary of 2^b per direction at fixed chunk boundaries. Count b bits per arm per decision, including repeated messages. Keep the receiver width fixed. Never send continuous logits. Compare 0, 1, 2, 4 and 8 bits with a continuous version of the same encoder. Repeat promising comparisons with additional training seeds. Report the smallest tested budget with reproducible gains, with paired uncertainty.

## Related work

[CLS-DP](https://arxiv.org/abs/2606.22982) infers implicit coordination locally. [CoDDP](https://arxiv.org/abs/2611.37396) couples diffusion policies on RoboTwin and estimates action dependence on messages. That statistic measures a different quantity from an enforced transmission budget. [Freed et al.](https://marmotlab.org/publications/26-IROS2020-MARL-sparseComms.pdf) already study discrete communication cost with imitation learning in navigation. [VLA-Fabric](https://nebulis-lab.com/VLA-Fabric/paper/VLA-Fabric.pdf) studies learned interactions between arm policies. [NetVLA](https://arxiv.org/abs/2612.17748) evaluates shared server reasoning with local action generation on RoboFactory. A hard capacity sweep in decentralized RoboFactory DP is a narrower empirical contribution. Priority is unverified.

## Expert substitution

Run `bash partners.sh` from the PC. It runs the restored Place Food pair first, then the new Local Stack Cube and Place Food pairs once trained. Results live under ~/rf_logs/partners. Use `python3 partner_report.py ~/rf_logs/partners/food-closed` for the first pair. Only full four-way matches contribute. D means diffusion and E means scripted expert. Order is food then lid, or base cube then top cube.

The solver runs in the live scene, providing commands for expert arms only. A learned arm follows the standard six-target diffusion chunk and TOPP interpolation. The expert holds each target during the partner's interpolation steps and holds its final command if its script ends first. The script may use privileged object locations and timing derived from both planned paths. Every learned pair uses the standard success check at chunk boundaries with a 200-decision cap. EE uses the final script result. Arm-specific diffusion noise is tied to scene and chunk across substitutions. Compare DD within this experiment because noise differs from the communication pilot.

Each trace row stores elapsed physics steps, lid joint displacement (null on Stack Cube), then xyz of both objects. The pot base stays fixed. The benchmark checks food position, with no explicit lid-opening requirement. Count scenes with EE, DE and ED successful but DD failing as candidates for interaction problems. Expert compensation, script timing and stochastic execution prevent a causal attribution or a claim about the theoretical policy ceiling.

The initial food-lid folder used a mismatched minimal shader and is excluded. Use food-closed with the stock camera shader and lid reset for all comparisons.

## Two-camera reference and remote training

The Vast training queue in vast_train.sh expects checksum-verified copies of the PC planner files under ~/inputs/<task>/motionplanning/d.{h5,json} and an <task>.ready marker in ~/inputs for each dataset. Run after the standard vast/setup.sh. It trains the Local and Peer arms on TwoRobotsStackCube, plus one Joint policy for each task. The PC trains the two PlaceFood pairs. Keep all comparisons on the same 150 trajectories per task.

Joint concatenates both cameras horizontally, encodes the panorama with one ResNet, and predicts a single chunk of 16D actions conditioned on both causal command histories. This is a centralized reference with a different parameter budget from two separate policies. The trained checkpoint from the remote job is linked under the PC checkpoint directory after verification. joint_eval.sh runs 50 fixed scenes per task with CPU inference and the same simulation and camera settings. Diffusion draws differ across architectures and devices.

Check comm/<task>/Joint for per-episode results. Summarize matched scenes with report.py. Synthetic integration-test artifacts are excluded from all scores.

## Stack Cube structured messages

This side experiment adapts the idea of an explicit partner trace in [CoDDP, sections IV–V](https://arxiv.org/abs/2611.37396). Its paper uses joint training, phase targets, affordance supervision and a transformer. We use fixed horizons and frozen independent U-Nets. A motion probability serves a different purpose from their agent-specific affordance logit.

1. Run `bash intent_cache.sh` on the PC. The two Local EMA policies encode the original 150 demonstrations, keeping the original 147/3 split. Observations use each arm's own RGB and previous command. Each history and training label stays inside one trajectory.
2. Run `bash intent_train.sh`. A separate predictor per arm learns the 3D hand position and commanded gripper closure at 6, 18 and 36 demonstration steps ahead. The activity label checks for over 1 cm of displacement within six steps. Simulator tool positions are training targets only. The predictor sees no object poses. Terminal labels repeat the last available sample.
3. One packet contains the latest eight normalized commands, one thresholded closure indicator, nine predicted 3D coordinates in 10 cm units, three future closure probabilities, and one motion probability. That is 22 float32 values, 704 payload bits per arm per decision without packing. The closure indicator is redundant with the gripper command. The forecast is a prediction of expert motion, with no guarantee that the learned policy follows it.
4. Both predictions are computed before either policy denoises. A small receiver adjusts the global conditioning vector, leaving the diffusion weights unchanged. It trains on predicted packets and the original denoising loss. Each sample randomly exposes either no partner information, the partner command plus closure indicator, or the full packet. All modes retain the arm's own forecast. This isolates packet contents at inference. The earlier Local and Peer models were trained separately.
5. Run `bash intent_launch.sh` to exercise the simulator with smoke weights, then wait for trained weights and the end of the main pilot. The closed-loop pilot uses scenes 1000–1009 with identical per-scene seeds and a 200-decision cap across all modes. Files live in ~/rf_logs/intent-stack/{self,state,full}. Exclude check/1100, which has a single decision and synthetic test conditions. Run `python test_intent.py` to check message masking.

### Replay and evaluation updates

Use matched_eval.sh for the PC GPU centralized queue. JointCPU contains the earlier CPU-only check and is excluded. The initial Place Food substitution folder food-default used the default shader but may inherit lid displacement between resets. Treat its counts as exploratory. partners.py now resets lid position and velocity before rendering. The new replay folders are PlaceFood-closed and TwoRobotsStackCube-rf under ~/rf_logs/contribution. Use contribution_report.py to exclude changed replay outcomes. Replaying fixed actions with one arm idle measures dependence on the arm's physical work. Live adaptation requires separate tests.

### Communication pilots on Stack Cube and Lift Barrier

Run `bash lift_fit.sh` once for Lift Barrier. This uses seed 100 epoch 150 vanilla policies with eight command inputs. The original Lift zarr state duplicates the action, so the adapter cache uses the preceding command and initializes from measured joints with an open gripper. Lift forecast targets use forward kinematics on recorded Panda joints in the arm base frame. The adapter pads each 520-dimensional feature to 528 and removes padding before denoising. Stack uses the frozen 16-input Local models described above. Compare treatments within each task.

Run `bash channel_run.sh stack` and `bash channel_run.sh lift`. Each task resumes by skipping completed scene files. The ten pilot scenes are 1000–1009 with the same diffusion seeds and 200-decision cap in each condition. Scene 1100 under check/ is excluded. Do not mix outputs from different checkpoints. Use `python3 channel_report.py` for paired counts. Positive counts mean the row wins and the reference fails on that scene. Reserve fresh scenes for confirmation.

* D tests self, full, 0to1 and 1to0. Numbers identify sender then receiver. Compare each direction with both self and full. Similar scores to full are meaningful only if communication helps. Ten scenes cannot demonstrate equivalence.
* B tests three consecutive decisions starting at the first receiver command below +0.75 (closing), below 0 (closed), or above +0.1 after closure (release, Stack only). The event names describe commands and do not assert physical contact. Each receiver opens its own window once. Only sends in the window, mute sends outside it. The random control starts independently per receiver within the median training demonstration duration measured in six-command chunks. Windows may overlap across conditions or be truncated. Keep trials without events and report trigger counts and actual messages.
* C sends one 1, 2, 4 or 8 bit index in each direction each decision. A fixed codebook per sender and budget is fit on standardized predictions from training episodes. Only the selected centroid reaches the receiver. Self and full provide the zero and uncompressed references. These are logical payload sizes excluding setup and transport overhead. The sweep measures compression of this fixed policy. Training a policy for each budget could give different results.

Each scene's JSON records starts (zero-based), packet counts and payload bits indexed by receiver. The older Stack launcher can also populate self and full scores without JSON. The report counts message statistics only for available logs.
