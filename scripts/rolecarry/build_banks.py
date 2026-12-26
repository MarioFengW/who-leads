"""Build the training scene banks (scenes + route fields, rolecarry/bank.py). CPU only, run once.

    uv run --extra rolecarry python scripts/rolecarry/build_banks.py --tasks T1 T4 T8 --n 512
    --workers 16

Default layout "eval": the spec's evaluation start/goal zones (left to right, trip >= 6 m) but
training seeds (from --seed0, far below the spec's test seeds), like the 2D bank (same layout
family, held-out scenes).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from who_leads.rolecarry.bank import build, describe

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tasks", nargs="+", default=["T1", "T4", "T8"])
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--layout", default="eval", choices=["eval", "train"])
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--root", default=str(REPO / "cache" / "rolecarry" / "banks"))
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    for task in a.tasks:
        t0 = time.time()
        folder = build(task, a.n, a.root, a.seed0, a.layout, a.workers)
        print(task, folder, json.dumps(describe(folder)), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
