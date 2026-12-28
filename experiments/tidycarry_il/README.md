# TidyCarry 3D Imitation Learning (`TidyCarryACT`) + Unified Probes

Pinned upstream base: `origin/crasni/unified-env @ 767ccda` (2026-12-19, TidyCarry Spec v3).

## What is included

- **Form 2 symmetry metrics (`src/who_leads/metrics/symmetry.py`):** `chosen_side`,
  `time_to_agree`, `side_bias`, `summarize_symmetry` (95% bootstrap CIs).
- **Mid-episode direction-switching probe (`SwitchProbePartner`):** in
  `src/who_leads/probes/partner.py` and `evaluate_switch_probe` in
  `src/who_leads/metrics/authority.py`.
- **Unified evaluator (`scripts/eval_tidycarry_probes.py`):** scores `rigid:heading`,
  `compliant:bar`, `scripted:*`, `act:*.pt`, and `sb3:*.zip` on both `ProbeTidyCarry`
  (Form 1, 1 N planar probe calibrated to `contract_check.py`) and T1 cross-play (Form 2).
- **Imitation learning study (`experiments/tidycarry_il/run_tidycarry_il.py`):** 300 T1
  demos/arm, 3 training seeds (`0..2`), comparing `fixed_side`, `mirror_fixed`, and
  `varied_pool`.

## Key findings (2026-12-21)

- **Form 1 (`ProbeTidyCarry`, 1 N planar probe):** `authority_span` increases monotonically
  from `+0.25` (`fixed_side`) -> `+0.55` (`mirror_fixed`) -> `+0.64` (`varied_pool`), with
  phase-2 switch yield rising from `20.0%` to `28.3%`.
- **Form 2 (T1 cross-play):** `varied_pool` nearly triples success against assertive leaders
  (`firm` / `changer`: `6.9% -> 18.1%`) and drops `side_bias` from `1.00` to `0.16`, but
  deterministic BC (SmoothL1) averages symmetric left/right modes when paired with a passive
  partner (`easy`: `45.8% -> 4.2%`, `self`: `4.2%`), consistent with decentralized mode
  averaging in MIMIC-D (arXiv:2509.14159).

Outputs: `results/tidycarry_il_report.md`, `results/eval_*.json`, `figures/fig_tidycarry_il.png`.

## Option B: Unified Team Evaluation on Ryan's `rolecarry` Checkpoints (2026-12-21)

Pinned Ryan upstream checkpoints: `origin/uuuu9923/zsc-carry @ 731de3d` (14 checkpoints across
5 families: Stage 1 `B640x4`, Stage 2 `S2G`/`S2IB`/`S2GB`, Phase 3 `P3S`), loaded via
`src/who_leads/probes/rolecarry_adapter.py` (`rolecarry:<path.pt>` in `scripts/eval_tidycarry_probes.py`)
and evaluated by `experiments/tidycarry_il/eval_team_probes.py` on the exact same Form 1 (`n=20`),
Form 2 (`n=24`), and zero-shot neural stranger protocols (48-96 eps/group, both seat orders):

- **Form 1 (`ProbeTidyCarry`, 1 N planar probe):** Stage 2/3 varied-authority training raises
  yield rate 7-8x over Stage 1 fixed-passive `B640x4` (`2.5% -> 17.5-20.0%`; `P3S - B640x4`:
  span `+0.08 [+0.02, +0.13]`, `auth_assertive -0.09 [-0.14, -0.04]`, `role_head 0.49 -> 0.56`).
- **Form 2 (T1 cross-play vs Lucas scripted partners + self/mirror):** `B640x4` collapses in
  `self`/`mirror_self` (`0.0%`, 100% detach) and `firm`/`changer` (`8.3%`), whereas `P3S`
  reaches **`79.2%` (`self`, `side_bias = 0.00`), `75.0%` (`mirror_self`), and `60.4%` (`firm`/`changer`)**.
  Diagnostic finding: Stage 2/3 score `0.0%` against Lucas's `Scripted('easy')` because `easy`'s
  active force-amplification (`bar_v + felt / 8.0 * max_speed`) generates `3.4-4.7 N` pushes near
  the goal that trigger false-positive leadership detection (`role_hat = 0.80-0.94`).
- **True Zero-Shot Neural Stranger Matrix (never met any neural partner in training):**
  - Rigid x Rigid (`B640x4 x B640x4`): **`0.0% [0.0, 0.0]`** (48/48 detach).
  - Adaptive x Adaptive (`P3S x P3S`): **`72.9% [60.4, 85.4]`** (`P3S x S2GB`: `70.8%`, `P3S x S2IB`: `67.7%`).
  - Adaptive rescuing Rigid (`P3S x B640x4`): **`69.8% [60.4, 79.2]`** (`S2IB x B640x4`: `68.8%`) —
    replacing one rigid partner with an unseen adaptive policy lifts team success by **+69.8 pp**.
  - Cross-paradigm RL x IL (`P3S x ACT_varied` / `ACT_fixed`): `6.2%` / `10.4%` (mostly post collisions).

Outputs: `results/unified_team_probes_report.md`, `results/unified_team_probes_summary.json`,
`results/ryan_probes/`, `figures/fig_unified_team_probes.png`.

## Cross-Team Zero-Shot Evaluation: Lucas (IPPO) x Ryan (`rolecarry` PPO) (2026-12-21)

Loaded Lucas's 3 shared T1 checkpoints (`LG_W4c_s1`, `LG_G2_s1`, `plain_stackC_24M`) via
`cross_eval.ModelSeat` (`VecNormalize` + `Reader` + `_obs` + `push`, wired into `SB3FocalPolicy`
in `scripts/eval_tidycarry_probes.py`) and Ryan's checkpoints via `RoleCarryFocalPolicy` on
spec-v3 `TidyCarryEnv` (`experiments/tidycarry_il/eval_lucas_ryan.py`, 32 spec T1 scenes x both
seat orders = 128 eps/group; sanity check verified `C+C = 7/8`, `W4c+W4c = 8/8`):

- **Adaptive x Adaptive (never-met, independent RL stacks):**
  - `Lucas W4c x Ryan S2IB`: **`96.1% [92.2, 99.2]`** (`123/128`, `S2IB_s52 x W4c`: `32/32`, `0` launch failures)
  - `Lucas G2 x Ryan P3S`: **`92.2% [87.5, 96.1]`** (`118/128`, `side_bias = 0.03`, `0` launch failures)
  - `Lucas W4c x Ryan P3S` & `Lucas G2 x Ryan S2IB`: **`92.2% [87.5, 96.9]`** (`118/128` each, `0` launch failures)
  - Across all 512 cross-team adaptive episodes: **0 launch failures**.
- **Adaptive rescuing Rigid (`Ryan B640x4`):** `Lucas G2 x Ryan B640x4` reaches **`64.1% [55.5, 72.7]`**
  (`82/128`, `+63.3 pp` over `plain_stackC x B640x4` at `0.8%`), while `Lucas W4c x Ryan B640x4` reaches `25.8%`.
- **Plain baseline controls:** `plain_stackC x Ryan B640x4` **`0.8%`** (`1/128`); `plain_stackC x Ryan P3S`
  **`0.0%`** (`0/128`, `70/128` settle-phase failures due to private settling convention).

Outputs: `results/lucas_ryan_cross_report.md`, `results/lucas_ryan/lucas_ryan_summary.json`.
