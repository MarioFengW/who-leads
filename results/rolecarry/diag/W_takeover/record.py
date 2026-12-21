"""Record one scorecard episode under a switch.py mode: record.py MODE ROW TASK i SEAT CKPT OUTDIR"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "U_wave1"):
    sys.path.insert(0, str(d))
import replay2  # noqa: E402
import switch  # noqa: E402

mode, row, task, i, seat, ck, out = sys.argv[1:]
switch._init()
switch.MODE["m"] = mode
r = replay2._job(dict(row=row, task=task, i=int(i), seat=int(seat), subject=ck, out=out))
print(mode, row, task, i, seat, {k: r[k] for k in ("outcome", "time") if k in r},
      {k: v for k, v in switch.REC.items() if k in ("t_sw", "left", "d_sw")})  # fmt: skip
