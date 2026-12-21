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
