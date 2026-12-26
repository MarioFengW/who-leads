# Fifty normal Lift Barrier scenes

Use the same controller settings as ORACLE.md. Each scene has three independent rollouts using the same model pair, scene and diffusion seed, with no gate, B (lift) or C (both). Test 40 policy decisions at most. Count success only at the evaluator's decision boundaries.

- On the PC, `bash extend50.sh` reuses the seed-100 CPU pilot and adds scenes 1010–1049 for lockstep. The first ten scenes influenced threshold selection. Check the 40 additional scenes separately.
- On meow2, compare lockstep seed 200 (150 epochs) and reactive seed 200 (121 epochs), with all three modes evaluated on the same GPU backend for each family. Use only within-family paired gains and losses to estimate the controller effect. The seed-100 GPU smoke test is excluded. CPU and GPU trajectories can differ.
- The PC seed-200 training queue has separate cap-100 evaluations. Never substitute these as controls in this screen.

## Execution

The PC staging script `stage50.sh` exports local EMA weights without optimizer state, checks tensor equality and verifies remote SHA-256 hashes. It waits for each training output. The remote directory is /tmp2/USER/RPL/oracle50. It contains gates.py, oracle.py, trace.py, score.py, report.py, normal50.py, meow50.sh and submit50.sh.

The workstation's gpuq runs a smoke copy of meow50.sh with family=smoke for a single scene on existing checkpoints. After smoke/complete and each family's verified ready marker, submit50.sh submits one job per family to the existing worker. The queue serializes GPU access and each job runs one evaluator at a time. The job waits for an idle device before starting. The RX job can wait behind LS even when RX weights are ready. Completed logs can be resumed. Avoid modifying a queued experiment's settings or input files.

## Results

`sync50.sh` copies the small result tables and progress files, leaving raw GPU traces on the workstation. Local tables are under ~/coop-lift/logs/oracle50/{pc-ls100,meow2/LS,meow2/RX}/report.md with scene-level data in normal.csv. Only complete matched triples count. The GPU version hashes the CPU and CUDA RNG states before each policy call. The validator checks equality through the common draw prefix and exact pre-intervention trace agreement. A mismatch stops the affected job for inspection.
