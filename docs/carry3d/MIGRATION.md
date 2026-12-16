# What was migrated from co-carry-lab, and what was left out

Migrated Dec 17, 2026 from co-carry-lab (main docs branch `dev/doorway-learnability` @ c68431a; also
`dev/onepost` @ 53ba837, `dev/openfloor` @ 0d023c4 incl. tag `locked-test-2-frozen` = 07ff4e6, `dev/of-post`
@ ed6330a, `dev/cross-follow` @ f55c09a). co-carry-lab still holds the code, checkpoints and full history;
everything below is recoverable there with `git show <commit>:<path>`.

## Copied or distilled here
| Here | From |
|---|---|
| `../../AGENTS.md` | `AGENTS.md` (adapted to a team repo, IDs removed) |
| `CURRENT.md` | `HANDOFF.md` top block + ledger through `EVcrossfollow` + the user's Dec 17 decisions |
| `RESULTS.md` | ledger verdicts, `docs/findings/RESULTS.md` (Pillar), LT1/LT2 scores, the Dec 16 report draft |
| `LESSONS.md` | `docs/lessons/0001–0061` (deduplicated) + traps recorded only in the ledger |
| `GLOSSARY.md` | `GLOSSARY.md` + ledger run titles |
| `COMPUTE.md` | `AGENTS.md` machine notes, lesson 0061, takeover notes, `launch_v10.sh` |
| `findings/*.md` (6 notes) | `docs/findings/` copied verbatim with a provenance line; `read-and-insist-brain.md` gets the user's Dec 17 decisions on top |
| `findings/IDEAS.md` | `docs/findings/IDEAS.md` + takeover candidate directions, rewritten as alive/dead |
| `runs/` | ledger, zoo PREREG + ADDENDUM-1, cross-follow PREREG, locked-test-2 RULES + score (archives) |

## Left out (one line each on why)
- **`takeover/` folder and the old handoffs** (several orchestrators, overseer, code monitor, Neon/Codex/agy
  roles): describe agents and live runs that no longer exist.
- **Overnight reports and logs of Dec 15** (`docs/overnight/`, `overnight-log.md`, `results-board.html`,
  `runs-dec15/*`): run-by-run status, superseded by the ledger and `RESULTS.md`.
- **Hidden-Goal Doorway material** (`docs/adr/0001`, `docs/task-spec-original.md`, lessons 0019–0050 except the
  generic traps kept in `LESSONS.md`): task dropped Dec 15; the doorway-specific diagnostics are one-off outcomes.
- **Superseded / duplicate lessons**: 0010 (duplicate of 0009-dock), 0060 (superseded by 0061); doorway
  one-off lessons 0020, 0022, 0024, 0030, 0032–0036, 0038–0047, 0049; Pillar-only 0005, 0011, 0015–0017
  (role-mix trainer resume, HapticRole probe denominators).
- **Pillar playbook docs** (`ROLE-PLAN.md`, `report_role_2400k.md`, `report_v2_2400k.md`, `side-adapter.md`,
  `mirror-flip.md`, `early-evidence.md`, `training-methods-check.md`, `goal-reaching-stability.md`,
  `LITERATURE.md`): their still-cited numbers are in `RESULTS.md` §7; the plans are dead.
- **`docs/reviews/`** (round3/4, direction, rethink, brainstorm, learnability, skeptic reviews): opinions on
  directions since abandoned; conclusions that held are in `RESULTS.md`/`IDEAS.md`.
- **`dev/combined` material** (3d32d7e/eb074ab): never cleared by review; no training or evaluation from it counts.
- **Open-floor run folders on `dev/openfloor`** (`docs/runs-dec16/*` besides locked-test-2: memory-*, fcp,
  symmetric, untold-share, zoo-* raw files, candidate-table, locked-dryrun): their verdicts are in the ledger
  and `RESULTS.md` §1; raw JSON stays in co-carry-lab.
- **`dev/of-post` post-results-1645.md and p1-waypoint**: superseded by later 10M results; the waypoint finding
  is kept in `RESULTS.md` §2.
- **One-Post STATUS.md and tools** (`docs/runs-dec15/one-post-floor/`): live status of runs that ended; tools are
  code and stay with the code.
- **"A+B combined" direction text in HANDOFF (Dec 16)**: replaced by the Read-and-Insist direction on Dec 17.
- **Read-and-Insist proposal parts overruled Dec 17** (firmness as learner input / test dial, left/right/undecided
  guess head): kept in the copied note only under the decisions block that overrides them.
- **`docs/agents/*` and `.scratch/` issue tracker conventions**: co-carry-lab-specific; this repo has its own layout.
- **`checkpoints/` and model files**: binaries stay in co-carry-lab and on the hosts (`COMPUTE.md`).
- **Emails, account IDs, host credentials, message IDs' context**: never copied (ledger keeps opaque `msg_…`
  references only).

## Unsure (kept or flagged for the orchestrator)
- ws3 "leave alone" and ws4 "keep empty" rules vs their later use (`COMPUTE.md`).
- Whether `OPsym75_s2` was ever launched (`CURRENT.md`).
- Whether the Dec 18 poster freeze still binds.
- `prior-art-hidden-goal.md` is about the dropped doorway task but is cited by `intent-model-structure.md`; kept.
