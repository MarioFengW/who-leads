# Form 1: nobody yields (rigid authority)

Hypothesis: training against fixed partners lowers the focal policy's ability to
yield; partners that vary their initiative keep it.

## Handover Authority Span & Dominance Drift (run 2026-12-20, branch `feat/handover-authority-span`)

Evaluates Form 1 directly on the existing 3-seed bimanual handover policies from
`MarioFengW/rpl-bimanual-chunk-commitment` (no retraining, zero GPU use):

- **Pinned upstream commits:**
  - `main @ 1751b60` (2026-12-13): Act 1 matrix (`final-project/runs/matrix/eval/`),
    Act 2 learned-giver cross-play & OOD (`final-project-come-stay/runs/{crossplay,ood}/`)
  - `feat/sensing-ablation @ fcc2a6f` (2026-12-16): CPU-matched sensing ablation and
    blind checkpoints (`final-project-sensing/runs/`)

### Commands

```bash
# Part A: saved 3-seed paired evaluation analysis (who-leads venv, CPU-only)
uv run python experiments/rigidity/analyze_handover_saved.py

# Part B: CPU-only counterfactual mid-episode switch probes & acting order (n=50 seeds/cell)
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=../final-project-sensing/src:src \
  ../final-project/.venv/Scripts/python.exe -u \
  experiments/rigidity/run_switch_probes_cpu.py --n-eval 50 --threads 2

# Figures (matplotlib from final-project venv, CPU-only)
CUDA_VISIBLE_DEVICES=-1 ../final-project/.venv/Scripts/python.exe \
  experiments/rigidity/plot_handover_rigidity.py
```

### Key findings (paired 95% percentile bootstrap CIs)

1. **Dominance drift without demo replay (Act 1, learned givers 3x3, n=900):**
   practicing against an impatient giver without replay (`C3_imp`) drives no-open yanks
   on the nominal giver from `4.8%` (`R0`) to `24.0%` (`+19.2 pp [+16.2, +22.2]`) and
   costs `-9.2 pp` raw success against the late giver (`90.0% -> 80.8%`). Replaying
   demonstrations (`P_imp`) removes the yank drift (`2.9%`, `-1.9 pp [-3.6, -0.3]`).
2. **Partner variety creates adaptive authority span (Act 2 learned cross-play, `stay`
   vs `come`, n=900/probe):** `R0` has near-zero role-adaptation span (`+6.1 pp [+4.2, +8.1]`,
   cross-seed `+5.3 pp`); `two_mode` reaches `+38.4 pp`; budget-matched `varied250` reaches
   **`+68.4 pp [+65.3, +71.4]`** (cross-seed `+67.3 pp`), beating `R0` by
   `+62.3 pp [+58.6, +66.1]` and `two_mode` by `+30.0 pp [+25.5, +34.6]`.
3. **Sensing the partner arm is required for takeover under mid-episode switch
   (`blind` vs `varied250`, CPU-matched, n=300/probe):** blinding the giver arm cuts
   mid-episode switch takeover span from `+57.7 pp` to `+14.0 pp` (`-43.7 pp [-52.0, -35.7]`),
   while yield span (`stay -> come`) drops only `-7.7 pp [-15.7, +0.3]`.
4. **Counterfactual switch latency & overshoot mechanism (Part B, CPU-only, 3 seeds x 50
   paired seeds, `pre_switch_max_diff = 0.00e+00`):**
   - `R0` reacts ~2x slower (`43` vs `24` steps on `come -> stay`; `55` vs `30` steps on
     `stay -> come`) and saturates at `~3–4 cm` (insufficient for the 8 cm switch).
   - `varied250` matches the tracking oracle's latency (`24` vs `20` steps; `30` vs `28`
     steps) and settles cleanly at `~9.5 cm` (`82.0%` success on `come -> stay` vs
     `38.0%` oracle; `89.3%` on `stay -> come`).
   - `blind` detects the switch at the same latency (`24` steps, via `handover_xyz`),
     **but overshoots to ~16 cm on `come -> stay` and collapses (`39.3%` success)**
     because it chases the bar without seeing the giver's hand.

Outputs:
- `experiments/rigidity/results/handover_saved_report.md` and `handover_saved_summary.json`
- `experiments/rigidity/results/switch_probes/switch_probes_report.md` and `switch_probes_summary.json`
- `experiments/rigidity/figures/fig1_dominance_drift.png`
- `experiments/rigidity/figures/fig2_authority_span.png`
- `experiments/rigidity/figures/fig3_switch_yield_latency.png`

---

## OvercookedV2 State-Coverage Controls & Late-Giver Yielding (run 2026-12-21 overnight)

All new arms use the exact matched budget (`250` demos, `120` epochs, `3` training seeds `0..2`,
paired `3000..3099` evaluation seeds, 10,000-resample cell-stratified paired 95% bootstrap CIs):

1. **OvercookedV2 state-coverage controls (`state_cov_yz250` and `state_cov250`):**
   - `state_cov_yz250` (`dy, dz ~ U[-4,+4] cm`, `dx = 0, delay = 0`, no approach excursion) keeps
     nominal learned-giver success at `95.9%` (`R0`: `96.1%`) and solves orthogonal spatial shifts
     (`dy +5 cm`: `76.3%`, `dy -5 cm`: `84.0%`, vs `0.0% / 0.7%` for `R0` and `0.0% / 1.0%` for
     `two_mode`), proving it is not a strawman.
   - Yet without partner-initiative diversity it collapses on `stay` (`24.6%` learned, `29.7%`
     scripted), `come_then_stay` (`20.0%`), and `dx +12 cm` (`0.0%`), with learned
     `role_adaptation_span = +21.3 pp [+18.4, +24.1]` — still `-47.1 pp` below `varied250`
     (`+68.4 pp [+65.3, +71.4]`). Adding receiver approach excursions (`state_cov250`) drops span
     further to `-0.6 pp [-2.6, +1.4]` and confuses the learned giver on `base` (`47.9%`).
2. **Propuesta 3A (`varied250_obs_yield`, zero retrain, 27D observable state only — no privileged
   contacts):** strictly improves over `varied250` and fixes every regression of `varied_hold`:
   - `late_150` strict coop: `+9.3 pp [+6.9, +11.9]` (`32.8% -> 42.1%`, success `78.2% -> 84.1%`);
   - `delay200` strict coop (OOD): `+15.3 pp [+11.0, +19.7]` (`25.0% -> 40.3%`, success `84.7% -> 92.3%`);
   - `come` success: `+1.2 pp [+0.1, +2.3]` (`90.6% -> 91.8%`, vs `-11.9 pp` for `varied_hold`);
   - `stay` (`95.3%`) and `impatient_150` (`56.0%`) unchanged (`+0.0 pp`);
   - `role_adaptation_span`: **`+71.1 pp [+68.2, +74.0]`** (`+2.7 pp [+1.3, +4.1]` above `varied250`).
3. **Propuesta 3B (`varied250_clamp`, release-boundary chunk clamping, zero test-time wrapper,
   exact same 250 demos):** clamping pre-release hold chunks at `release_t - 1` (after *Learning
   to Assist*, arXiv:2606.12475) teaches waiting purely by imitation:
   - `late_150` strict coop: `+11.8 pp [+8.0, +15.6]` (`32.8% -> 44.6%`, success `86.3%`);
   - `delay200` strict coop: `+15.3 pp [+9.0, +22.0]` (`25.0% -> 40.3%`, success `94.7%`);
   - `stay` success unchanged (`95.1%`, strict coop `17.8% -> 28.9%`), `come` `-2.9 pp` (`87.7%`).

Outputs:
- `experiments/rigidity/results/state_cov250/state_cov_report.md`
- `experiments/rigidity/results/overnight/overnight_report.md` and `overnight_summary.json`
- `experiments/rigidity/figures/fig4_state_cov_factorial.png`
- `experiments/rigidity/figures/fig5_late_yielding_p3.png`

---

## Planned 3D Carry Experiment (not run yet)

1. From one shared checkpoint, continue training with matched budgets:
   - fixed partners (as in the original training);
   - varied-initiative partners (sometimes lead, sometimes follow);
   - fixed partners plus random force and state perturbations (state-coverage control,
     after OvercookedV2, Gessler et al., ICLR 2025).
2. At several checkpoints, run paired probe trials (passive and assertive, same seeds).
3. Report heading authority, span and yield rate per checkpoint, with paired bootstrap
   intervals over training seeds.

Prediction: fixed and perturbed arms lose span with training; the varied arm keeps it.
If the perturbed arm keeps it too, the effect is state coverage, not partner variety.

Prior work to position against: Khoshnazar et al. 2026 (arXiv 2611.18491), hidden
start delay for self-play handover.
