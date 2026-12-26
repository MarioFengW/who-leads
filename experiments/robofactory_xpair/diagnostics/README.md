# Lift Barrier failure screen

Run `bash run.sh` on the PC from this folder with the patched RoboFactory_rx checkout. Uses vanilla seed 100, epoch 150, CPU policy and CPU renderer. The CPU-only launcher bypasses a redundant CUDA synchronization inside ManiSkill. No checkpoints or simulator files are changed. Diffusion sampling and numeric behavior can differ from GPU runs. Compare paired scenes within this screen.

Scenes 1000–1009. Normal, arm 1 delayed six targets (late), arm 1 half speed (slow), arm 0 delayed six targets (reverse). The 40-decision cap matches the adapter screen. A timeout describes behavior through that cap only. Each decision has six targets, with variable numbers of physics steps. The recorded tick is the physics counter.

Use `python3 report.py` for per-scene CSV and `python3 summary.py` for counts. Both omit unfinished .part files. Optional first argument selects the output directory. Use a fresh OUT for a new configuration. A control named 1000_control.log checks the final outcome and iteration/physics counts against 1000_normal.log.

Each TRACE line samples the end of one sub-action. Distance measures TCP to the moving annotated grasp point. Close means the first non-positive commanded gripper value. Measured opening is the sum of finger positions. Grasp uses ManiSkill Panda.is_grasping on the barrier, requiring two contacts with sufficient force and appropriate directions. Overlap counts samples where both tests pass. These tests can miss short contacts or count a transient pinch. Inspect positions, forces and height alongside these labels. The simulator judges success by barrier height alone.

Failure signatures group which grasp tests ever fired (neither, only_arm0, only_arm1), whether both fired at separate times (disjoint), or whether simultaneous detection disappeared before timeout (lost_overlap) or was present at timeout (both_at_timeout). Use the paired subset that succeeds normally to prioritize timing interventions. These signatures cannot prove timing caused a failure.

## Timing question

Run `python3 pairs.py` to compare matching scene IDs. Count transitions in both directions. Normal successes lost under a timing perturbation are candidates for rescue. Both-fail scenes stay in the overall success denominator but do not establish sensitivity to delay. A rescue requires a repeat of the perturbed trial with a controller. A different timing also changes subsequent camera inputs. The stock evaluator skips a policy draw on a full held chunk, so its later random samples may shift. For causal follow-up, match diffusion noise by arm and policy call index and include a fixed-wait control.

The local pilot runs scene 1000 first. Starting `bash continue.sh` during that pilot waits for the rpl-failures tmux session to exit and checks the normal control before proceeding. It publishes report.csv, pairs.csv and summary.txt in ~/rf_logs/failure-lb after each complete scene. `python3 plot.py INPUT.log OUTPUT.png` charts a trace. Handle height gap is calculated from the object orientation and the 444 mm separation of the expert grasp points.
