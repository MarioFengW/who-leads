# Migration record: zsc-carry → who-leads (Dec 18, 2026)

## Where this branch comes from

- Branch `uuuu9923/zsc-carry`, cut from `origin/crasni/unified-env` at `330f60a` ("spec v3 marked
  implemented").
- **Why not `main`.** `main` (`2d0856e`) has only the team skeleton: the contract, metrics, probes and
  the toy env. The shared 3D env (`src/who_leads/envs/tidycarry`, spec v3) exists only on
  `crasni/unified-env`. Its commits mix the env with Lucas's training scripts, so picking only the env
  would cut it off from its history and make later env fixes conflict.
- **Independence from Lucas's training.** This branch uses only:
  - `src/who_leads/envs/tidycarry/` (the env, unchanged);
  - `tests/test_tidycarry_*`;
  - `docs/unified-env-spec.md`;
  - `docs/unified-env/IMPLEMENTATION.md`.

  These were *not* read and are not used: `scripts/tidycarry/` (his trainer, sweeps, cross-eval, remote
  runners) and `docs/unified-env/` except IMPLEMENTATION.md (batch1, night1, stage0, RUN-PLAN, IDEAS,
  START-HERE, HANDOFF, RESEARCH-HANDOFF, EVIDENCE). They stay in the tree because the branch inherits
  them; nothing here imports them.
- **Suggestion for the team.** Merge the env part of `crasni/unified-env` into `main` on its own. Each
  member's work could then branch from `main`.

## Source

- Private repo `uuuu9923/zsc-carry`, branch `g5b-v5`, commit `13d73b6` (Dec 17).
- On meow2: `/tmp2/b13902044/rpl/zsc-carry`.
- Its documents are in Traditional Chinese; everything moved here is in English.

## What moved, and how

| 2D (zsc-carry) | Here | How |
|---|---|---|
| `demo_carry.py` layout bank, fields v2, decisions | `rolecarry/routes.py`, `rolecarry/bank.py` | rewritten for TidyCarry scenes: metres, trip frame, pair rectangle, obstacle clusters, safe margins (`PORTING.md`) |
| `human_player.py` + `role_player.py` (v7 pool) | `rolecarry/partners.py` (`RolePartner`) | same families, routes, switches, changes of mind, labels; times in seconds; velocity actions through `driver.py`; new: following share c, "passive to the end" option (v7b, off by default) |
| `g5b_role_eval.py` `EvalRolePlayer` (tiers) | `partners.py` `EvalRolePartner` | same scenarios and tiers |
| `demo_carry.observation` + `obs_intent` | `rolecarry/features.py` | the spec's reference observation + own-force history + force traces (own bar frame) |
| `demo_carry` reward | `rolecarry/runner.py` (`RewardConfig`) | same terms re-timed; new failure and strain terms |
| `policies.py` (Actor with role head, Critic, checkpoints) | `rolecarry/policy.py` | same networks (3 actions); checkpoint dict with the feature config; `RoleCarryAgent` is the exchange format |
| `train_g5b.py` (GPU-batched VMAS PPO) | `scripts/rolecarry/train.py` + `rolecarry/vec.py` | same PPO and losses; envs in CPU worker processes; random seat per episode; STOP file, latest.pt, status.json kept |
| `g5b_role_eval.py`, `g5b_adapt_eval.py` (follow) | `scripts/rolecarry/evaluate.py`, `rolecarry/evaluation.py` | E1, E2, paired E3 follow, plus the spec's outcome table, self-play / cross-play and baselines |
| `GeoLeader` / script baselines | `rolecarry/agents.py` | `RouteAgent` (geo), `ComplianceAgent` (script) |
| docs 00–21 (Chinese) | `docs/rolecarry/legacy-2d/HISTORY-2D.md`, `FINDINGS-2D.md` | distilled and translated |
| v7 summary tables, ablation table | `legacy-2d/FINDINGS-2D.md` | translated; raw JSON stays in zsc-carry |
| Dec 16 figures | `legacy-2d/figs/` | copied (v5 / v6 era) |

## What did not move

- **VMAS env code, the GPU batching, mirroring and seat ids.** They are 2D only.
- **2D checkpoints** (`results/g5b/ckpts/`). They do not run in TidyCarry.
- **Raw per-episode JSON** (107 MB). The summaries are enough here; the raw data is pinned at `13d73b6`.
- **The pygame demo** (`demo_app.py`, `demo_core.py`). The 3D demo is to be rebuilt; its design notes are
  in `PORTING.md`.
- **The cron watchdog and the GPU queue.** These are host-specific.
- **Old phases L0–G5** (pillar envs, M0 / M5 leaders, alpha sweeps). They are history only.

## Reproduction

- **The shared env on this branch.** `uv sync --extra rolecarry --extra plot`, then
  `uv run --extra rolecarry pytest`: 113 tests (102 inherited + 11 new), all pass.
- **The 2D results.** No retraining (decision of Dec 18: the agent is retrained in 3D). They reproduce
  from the private repo at `13d73b6`. That repo keeps its own `uv.lock`, the layout cache and the 9 key
  checkpoints, and the 2D evaluation scripts read them directly.
- **Nothing was trained here.** The only PPO run is the 2-iteration smoke test inside pytest (1 worker,
  2 envs, in a temporary folder).

## Changes outside `rolecarry`

- `pyproject.toml`: a new extra `rolecarry = ["torch>=2.4,<2.12", "scipy>=1.11"]`. On Linux torch comes
  from the PyTorch CUDA 12.8 index (`[tool.uv.sources]`), the build tested in zsc-carry (2.11.0+cu128);
  elsewhere it comes from PyPI.
- `uv.lock`: re-locked for the extra.
- `.gitignore`: `cache/` (scene banks).
- `README.md`: one row for `rolecarry` in the map table.
- Nothing in `src/who_leads/envs/`, `scripts/tidycarry/` or the shared docs was changed.
