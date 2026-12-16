# carry3d lessons: reusable traps

Distilled from co-carry-lab `docs/lessons/` (0001–0058 @ c68431a; 0059 on `dev/openfloor` @ 0d023c4; 0060–0061 on
`dev/onepost` @ 53ba837) plus a few traps that were recorded only in the run ledger (marked "ledger").
Numbers in brackets are the original lesson ids. One-off run outcomes and doorway-only diagnostics are left out
(`MIGRATION.md`). Grep this file by symptom before debugging, launching runs, or changing training/eval code.

Adding a lesson: reusable code, infra, physics, eval or RL-math traps only; run outcomes go in `RESULTS.md` or
the run table [0053]. To correct a lesson, add a new line that says what it supersedes; do not silently rewrite.

## Process and claims
- **Dev-seed gains never count.** Picking the best of several variants on one dev seed overfits; a ~15-point
  dev gain did not replicate on a fresh seed. Only a pre-registered fresh-seed check over all actor-index ×
  Bar-end assignments counts [0018].
- **Easy baseline first.** Stacking hidden goals, sensor noise, narrow geometry and partner transforms before
  basic learnability gave 0/60. Prove a stripped-down baseline learns (>80% in ~5 min), look at 2D trajectories,
  then add one realism constraint at a time [0052].
- **Lessons are for traps, not run logs**; a flooded lesson log buries the reusable traps [0053].
- **Small gates are noisy.** A 32-trip gate moves about ±10 points; rank only with ≥ 128 episodes and ≥ 2 seeds
  (ledger `EVplateau`). Seeds of one recipe spread 11–32 of 32.
- **Never judge a method on its own practice partners** — Open Floor symmetric +18–28 there vs +1.4 on fresh
  partners (ledger `FZ_sym_falsifier`).
- **Self-play is not stranger evidence**: two seeds of the same recipe could not carry the Bar together even
  though each scored well with itself (ledger `EVcrossfollow`).
- **Training is deterministic per seed**: a "variant" whose new option never binds (`--min-std 0.3` stayed below
  the realized noise) reproduces seed 0 exactly and is not new evidence; check the option actually acted
  (ledger `OFbig75r_ms3`; same idea as [0029]: passing a cap check only shows the cap was not hit).
- **Unattended loops lie with exit 0.** A driver reported exit 0 for rounds that hit a usage limit and wrote
  nothing. Verify artifact/log growth each round and stop after 2 empty rounds [0037].
- **Do not edit `src/` while a long test suite or run is importing it** — subprocesses mix old and new code [0002].

## Evaluation
- **Seed families (Dec 17, zoo `EVzoo1`):** robots that share a training seed share a habit even across recipes (seed-0 pairs 61% vs ~20% for different seeds): same seed = identical initial weights and early randomness. Every stranger test must use partners whose seed family the learner never practised with; give new learners unused seeds.
- **Score the coordination segment separately from docking.** An 8 cm docking criterion hid a 60/60 passage
  result (and a 0/60 vs 19/60 cross-play gap) [0009-dock; 0010 is its duplicate].
- **Scripted strangers can be circular**: stubborn scripted partners that share the classical controller's route
  make yielding look easy; report conflict-only and false-yield rates and include co-yielders and
  out-of-family partners [0007].
- **Report both end assignments** and use scenes as the unit of uncertainty; two identical deterministic actors
  swapped between ends duplicate each scene's outcome [0026]. Actor-index × Bar-end choice can hide role
  conventions [0012].
- **Check denominators from the saved traces**, not from a journal's stated total; aggregate rates in one
  summary may use different trial sets (standard vs local starts) [0031, 0050].
- **Mirror tables must match the observation layout.** The old `roles.mirror_observation` wall/obstacle tables
  are wrong for doorway / Open Floor / One-Post frames; use `doorway.mirror_doorway_observation` and mirror the
  twist as (vx, −vy, −w). Sanity-check any mirror by pairing mirrored × mirrored in every mode [0058].
- **Left/right mirror is not front/back mirror.** `--mirror-aug` maps forward trips to forward trips and cannot fix a
  front/back ("bad travel direction") hole; the physics is exactly front/back symmetric (ledger, takeover notes).
- **Analysis scripts that call `normalize_obs` directly skip input masks** (`--post-range`, `--blank-parked`);
  evaluate through the same wrapper the policy was trained with (ledger/takeover notes).
- **Checkpoint step counts differ by lane count**: 64 lanes save at 4,999,680, not 5,000,000, so a gate waiting for
  exactly 5M never ran. Match "within 1% below" the target step (ledger, Dec 16).
- **Flag names can lie**: `--width` was the doorway width, not the network width; a run "testing" it was void.
  Read the argparse help before launching a variant (ledger `OFw512`).

## RL math, reward and training
- **Potential-based shaping must be exact**: Φ' = 1 + φ, γ-discounted with the trainer's γ, Φ = 0 only at the true
  terminal; otherwise shaping pays for standing still, ending early, or running closed loops [0003, 0027].
- **Bootstrap timeouts.** A finite timeout return omits the critic's continuation value; label probes accordingly
  and bootstrap truncations in training [0003, 0025].
- **PPO with clipped physics actions**: PPO scores the unclipped Gaussian sample while physics clips it, and an
  entropy bonus inflates the std for free. Fix used by every learned robot here: tanh-squashed mean,
  entropy 0, max log-std −0.5, action repeat. γ = 0.99 at 50 Hz is only a ~2 s horizon (we use 0.998) [0004].
- **Per-step penalties must stay below the terminal failure penalty** in total; otherwise a pinned team learns
  deliberate Detach ("suicide") as the cheapest exit [0055].
- **Penalties on sampled actions charge exploration** (an action-rate cost reversed the return ordering of early
  exploratory rollouts); break rewards down on sampled and deterministic rollouts before changing noise [0021].
- **Compare matched trajectory returns before blaming motor skill**: passing then colliding scored worse than
  idling, so the reward taught stalling [0019].
- **Persistent (correlated) exploration noise breaks the grip** even at the same marginal scale; measure
  sustained wrist force and Detach before raising noise persistence [0023].
- **Checkpoints are not resumable** (weights only, no optimizer/RNG/curriculum state). Relaunch from scratch with
  the same seed (deterministic) or warm-start with `--init-from` and call it a new run [0014].
- **Shared random streams couple unrelated draws** (learner end and partner transform from one generator): use
  independent streams when isolating a partner-mix change [0048].

## Physics
- **Force lags intent by ~0.5 s through the Bar's compliance.** After one robot yields, the other's force keeps
  rising for 25+ steps, so it yields too; two force-based yielders both switch. Do not base yielding on raw
  force alone [0006]. Relative velocity (partner minus me) is also a trap: after yielding, the robot's own
  catch-up speed reads as partner opposition and it flips back; gate on the partner's own velocity with an
  agreeing veto [0009-velocity]. Relevant for any scripted "probe" partner or yield metric.
- **A 0.16 s observation window cannot tell a 1 s push from a bump**; reading a persistent push needs memory or
  physical integration through the Bar (findings/intent-model-structure.md).

## Infra (local and remote)
- **Forked Pool deadlock (Dec 17):** building a policy in the parent (orthogonal init -> multithreaded LAPACK/OpenMP) before forking eval workers deadlocks them; set one torch thread before the first load (remote hosts already export OMP_NUM_THREADS=1, so it only showed locally).
- **After the numba physics speedup, physics is ~7% of a training cycle:** further speed must come from the network update (`--torch-threads 4`) or learning-changing settings (epochs, batch, lanes), not the simulator.
- **Launch timing:** never start remote jobs at minutes ending 1/2/6/7 (the admin cap check runs at x2/x7); check load first.
- **Kill only verified PIDs.** `pkill -f` matches its own shell [0001]; `pgrep -f` inside `bash -c` or over ssh
  matches its own command line [0054]; `$!` after `setsid` is the wrapper, not Python [0013]. Check with
  `ps -p <pid> -o args=` before acting.
- **Background runs die with their shell** unless detached (`setsid … </dev/null`, systemd user units) [0008].
- **tmux runs die when the host's last ssh session closes** if lingering is off: run `loginctl enable-linger $USER`
  once per host and check `loginctl show-user $USER | grep Linger` [0059].
- **`uv run` must start in the project directory**; cd'ing to the output dir first leaves the project environment
  [0028].
- **CPU-only hosts: install CPU-only PyTorch wheels.** Default `uv sync` pulled ~7 GB of CUDA wheels and took
  ~65 min [0051].
- **Many short ssh logins get blocked** for minutes: reuse one connection (ControlMaster, short ControlPath),
  poll at ≥ 90 s, and after a hang check remote state before relaunching [0056].
- **A hung remote launch can resume later and relaunch finished runs over their outputs.** Kill the local
  command before relaunching, or make launches idempotent (refuse if the output dir has `cmd.log`) [0057].
- **Lab cap and the whole-account kill** (supersedes 0060) [0061]: the lab caps each person at 3200% CPU / 100 GB
  per ws host and 1600% / 30 GB per meow host; an admin monitor runs every 5 minutes (minutes ending in 2 or 7)
  and kills *every* process of the account on a host in breach (six kills on Dec 16). All agents share one
  account. So: `nice -n 19 taskset -c …` in the launch line itself; budget one core per lane at peak (a 64-lane
  run averages ~13 cores but peaks near 39); count trainings, gates and evals together; read `/proc/loadavg`
  before each launch; one change per host per 5-minute mark; never relaunch on a host right after a kill; pause
  with `systemctl --user freeze <unit>` rather than kill. Never aim kill/taskset/renice at "all processes" or at a
  path built from a possibly empty variable — an empty cgroup path once pinned every process of the account on 3
  hosts to one core. Use `set -u`, check the PID list is non-empty, print it, then act.
