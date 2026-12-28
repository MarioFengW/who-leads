"""Unattended resumable overnight queue for Propuesta 2b + Propuesta 3.

Runs sequentially (1 GPU process at a time, zero memory/GPU contention):
  1. ``state_cov_yz250`` (clean OvercookedV2 control: dy/dz only, no receiver excursion)
  2. ``obs_yield`` (Propuesta 3A: zero-retrain observable compliance yield wrappers)
  3. ``clamp`` (Propuesta 3B: release-boundary chunk clamping, Learning to Assist)
  4. ``summary`` (consolidated 3-seed paired 95% bootstrap report)
  5. ``plot_overnight_p3.py`` (updates fig4 + creates fig5)

Logs timestamped progress to ``experiments/rigidity/results/overnight/overnight.log``.
"""

from __future__ import annotations

import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WHO_LEADS = HERE.parents[1]
RPL_ROOT = WHO_LEADS.parent
PYTHON = RPL_ROOT / "final-project" / ".venv" / "Scripts" / "python.exe"
LOG_PATH = HERE / "results" / "overnight" / "overnight.log"


def _log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _run_step(name: str, cmd: list[str], env: dict[str, str]) -> int:
    _log(f"START {name}: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, cwd=str(WHO_LEADS), check=False)
    dt = time.time() - t0
    _log(f"END   {name}: rc={proc.returncode} ({dt / 60.0:.1f} min)")
    return proc.returncode


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{RPL_ROOT / 'final-project-sensing' / 'src'};{WHO_LEADS / 'src'}"
    p3 = str(HERE / "run_late_yielding_p3.py")
    plot = str(HERE / "plot_overnight_p3.py")

    steps = [
        ("1_state_cov_yz250", [str(PYTHON), "-u", p3, "state_cov_yz", "--device", "cuda"]),
        ("2_obs_yield_p3a", [str(PYTHON), "-u", p3, "obs_yield", "--device", "cuda"]),
        ("3_clamp_p3b", [str(PYTHON), "-u", p3, "clamp", "--device", "cuda"]),
        ("4_summary", [str(PYTHON), "-u", p3, "summary"]),
        ("5_plots", [str(PYTHON), "-u", plot]),
    ]

    _log("=== OVERNIGHT QUEUE STARTED ===")
    failed: list[str] = []
    for name, cmd in steps:
        rc = _run_step(name, cmd, env)
        if rc != 0:
            failed.append(f"{name} (rc={rc})")
            # Still attempt summary/plots on whatever completed if an earlier stage failed
            if name in ("4_summary", "5_plots"):
                continue

    if failed:
        _log(f"=== OVERNIGHT QUEUE FINISHED WITH ERRORS: {', '.join(failed)} ===")
        sys.exit(1)
    _log("=== OVERNIGHT QUEUE COMPLETED CLEANLY ===")


if __name__ == "__main__":
    main()
