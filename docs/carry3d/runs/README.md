# carry3d run archives (read-only)

Everything in this folder is an **archive** copied from co-carry-lab. Do not edit these files; write new
pre-registrations and run tables next to them in new files. The only change made while copying: account IDs and
host paths were replaced with `$REMOTE_ROOT`, `<account>` or `$WORKBENCH` (see `../COMPUTE.md`).

| File | Source | Notes |
|---|---|---|
| `ledger-co-carry-lab.jsonl` | `docs/runs/ledger.jsonl` @ c68431a (dev/doorway-learnability), 579 lines | One JSON object per line: `kind` = run / verdict / stop / agent; `id`, `host`, `guess`, `bar`, `note`. Identical to the source except one remote path (`CR_warm_s1` args) redacted to `$REMOTE_ROOT`. `Files:` pointers (`~/agent-workbench/...`) refer to the user's private workbench, not this repo. |
| `stranger-zoo/PREREG.md`, `ADDENDUM-1.md` | `docs/runs-dec16/stranger-zoo/` @ c68431a | **Still running in co-carry-lab** (key 20261999). Panel after the addendum and later kills: plain75 (3), big85 (2), sym75 (2, or 3 if OPsym75_s2 exists), stsym (2), pgf (2), pgf75 (2); maug75 description-only (seed 1 has no 10M model). |
| `cross-follow/PREREG.md` | `docs/runs-dec17/cross-follow/PREREG.md` @ c68431a | **Done** Dec 17 00:43: "too few passes" (ledger `EVcrossfollow`; script on co-carry-lab `dev/cross-follow` @ f55c09a). |
| `locked-test-2/RULES.md` | `docs/runs-dec16/locked-test-2/RULES.md` @ tag `locked-test-2-frozen` (07ff4e6, dev/openfloor) | Frozen rules. `args.txt`, `jobs.txt`, `spec.json` stay in co-carry-lab (they are full of host paths). |
| `locked-test-2/score.md` | the official score output (user's workbench `lt2-score/`) | **Q1 LOSS**; Q2 description only. |

Locked test 1 (Open Floor blind practice vs plain) is summarised in `../RESULTS.md` §1; its full rules and score
are on co-carry-lab `dev/openfloor` (`docs/runs-dec16/zoo-rules.md`, `zoo-results.md` @ 0d023c4).

When the zoo finishes, add its score here as a new file (`stranger-zoo/score.md`) and update `../CURRENT.md`
and `../RESULTS.md` §4.

Note: the repo's `.gitignore` ignores every `runs/` folder (meant for training outputs), so files here must be
added with `git add -f docs/carry3d/runs/<file>`.
