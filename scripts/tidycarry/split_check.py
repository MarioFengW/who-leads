"""Same numbers before and after a change to train_ppo.py (work item J3, the split): short seeded
training runs, and a fingerprint of everything they wrote.

    python scripts/tidycarry/split_check.py record OUT [--sources DIR] [--only NAME,...]
    python scripts/tidycarry/split_check.py compare A B

`record` trains every run below into OUT/runs/<name> (a few lanes, 64-decision rollouts, 4 PPO
updates each, at most 2 lane workers and 2 torch threads), then runs cross_eval.py and
analyze_run.py on some of them, and writes OUT/fingerprint.json. `compare` checks two fingerprints
entry by entry and exits 1 on any difference. Run it with SB3 installed, e.g.

    uv run --with stable-baselines3==2.9.2 --with torch==2.14.1+cpu \
        --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        python scripts/tidycarry/split_check.py record OUT

The pool partners and warm starts come from the runs of the same set, or with --sources DIR from
the runs of an earlier set (DIR/runs/<name>): that is how a run folder written by older code is
tested as a warm start, a pool partner and in cross_eval / analyze_run with newer code.

Fingerprint per run: outcomes.jsonl rows without "elapsed_s"; progress.csv rows without the
wall-clock columns (WALL_CLOCK); cmd.txt, lineage.json and eval.json (paths of OUT and --sources
replaced by <ROOT>); every tensor of model.zip and of each checkpoint zip (policy, optimizer,
pytorch variables; bit for bit) and their "data" entry without "start_time" (wall clock) and
with memory addresses in class reprs masked (ADDRESS); every
normalizer pickle byte for byte and its running mean / var / count arrays bit for bit. Also the
output of `train_ppo.py --help`, cross_eval.py's json and every file analyze_run.py writes.
Paths of this checkout are replaced by <REPO>, so two checkouts of the same code match. The
module-level names of train_ppo are recorded too: `compare` fails if B lacks a name of A.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "train_ppo.py"
REPO = HERE.parents[1]
# the module-level names of train_ppo: a later version must keep every one (extra names are fine),
# since scripts outside the repo may use any of them (import train_ppo as tp; tp.OBS_DIM)
NAMES = ("import json, sys; sys.path.insert(0, sys.argv[1]); import train_ppo; "
         "print(json.dumps(sorted(vars(train_ppo))))")

# progress.csv columns that measure time on this machine (time per rollout, rates). Nothing else
# is left out; speed/scenes_not_ready also depends on timing (scenes are built ahead in spare
# moments), see SCENES_NOT_READY.
WALL_CLOCK = ("time/fps", "time/time_elapsed", "speed/collect_s", "speed/update_s",
              "speed/env_wait_s", "speed/worker_step_s", "speed/worker_step_max_s",
              "speed/prefetch_s")
SCENES_NOT_READY = "speed/scenes_not_ready"
# SB3's "data" entry describes the policy and rollout buffer classes with reprs such as
# "<function GuessPolicy.guess at 0x7f66af2c6700>": memory addresses of that process
ADDRESS = re.compile(r" at 0x[0-9a-f]+")
N_STEPS, UPDATES = 64, 4
COMMON = ["--n-steps", str(N_STEPS), "--batch-size", "64", "--epochs", "2", "--net", "32,32",
          "--workers", "2", "--torch-threads", "2", "--collect-threads", "1", "--eval-n", "1",
          "--seed", "3"]
SCRIPTED = "easy:2,firm,wrong,mild,changer"
SHAPING = ["--r-clear", "0.3", "--penalty-ramp", "500", "--noise-ramp", "600", "--ramp-from",
           "empty-short:0.7,T1e:0.3", "--ramp-steps", "500", "--r-strain", "0.5", "--r-idle",
           "0.003", "--r-spin", "0.05", "--contact-ends", "--timeout-terminal"]


def runs(src: Path) -> list[tuple[str, int, list[str]]]:
    """(name, PPO transitions per vec step, arguments) in launch order; src: where the pool
    partners and warm starts come from (a folder of earlier runs, or this set's own)."""
    r = src / "runs"
    return [
        ("plain", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2"]),
        ("pipe", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--vec-env", "pipe"]),
        ("mirror_reader5", 4, ["--scenes", "T1:0.5,T1e:0.5", "--lanes", "2", "--self-mirror",
                               "0.5", "--reader", "5"]),
        ("reader_long", 4, ["--scenes", "empty-short:0.5,T4:0.5", "--lanes", "2", "--reader", "2",
                            "--reader-long", "3"]),
        ("guess", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--reader", "1",
                      "--guess-coef", "0.5", "--guess-clone", "1.0", "--guess-ahead", "5"]),
        ("scripted", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "3", "--scripted",
                         SCRIPTED, "--scripted-lanes", "2", *SHAPING]),
        ("pool", 3, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--pool",
                     f"a={r}/plain/model.zip,b={r}/guess/checkpoints/model_512_steps.zip,"
                     f"c={r}/reader_long/model.zip", "--pool-lanes", "1", "--pool-mirror", "0.5",
                     "--reader", "1"]),
        ("warm", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--init-from",
                     f"{r}/guess/model.zip", "--reader", "2", "--fresh-reset"]),
        ("warm_ckpt", 4, ["--scenes", "empty-short:0.5,T4:0.5", "--lanes", "2", "--init-from",
                          f"{r}/reader_long/checkpoints/model_512_steps.zip", "--reader", "2",
                          "--reader-long", "3", "--guess-coef", "0.5", "--warm-norm-count",
                          "1000"]),
        # exploration noise (--std-set, --std-max): fresh, on a warm start, with plain PPO and
        # with the guess head (set above the cap, so the clamp at start is exercised)
        ("std_set", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--std-set",
                        "0.5,1.5,0.8"]),
        ("std_set_warm", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--init-from",
                             f"{r}/plain/model.zip", "--std-set", "0.6,0.6,0.6"]),
        ("std_max", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--std-max",
                        "0.7"]),
        ("std_max_guess", 4, ["--scenes", "T1:0.5,empty-short:0.5", "--lanes", "2", "--reader",
                              "1", "--guess-coef", "0.5", "--guess-ahead", "5", "--std-set",
                              "2.0,1.5,0.5", "--std-max", "1.2"]),
        # what a real adaptive arm passes at once: a warm start (Reader widened, guess head
        # added), pool partners with the mirror, weighted scripted partners, mirrored self-play
        ("arm", 4, ["--scenes", "T1:0.4,T1e:0.4,empty-short:0.2", "--lanes", "3", "--init-from",
                    f"{r}/plain/model.zip", "--pool",
                    f"a={r}/plain/model.zip,b={r}/guess/checkpoints/model_512_steps.zip",
                    "--pool-lanes", "1", "--pool-mirror", "0.5", "--scripted",
                    "easy:2,firm:1,mild:1,changer:1,wrong:0.5", "--scripted-lanes", "1",
                    "--self-mirror", "0.5", "--reader", "5", "--guess-coef", "0.5",
                    "--guess-clone", "1.0", "--guess-ahead", "5"]),
    ]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canon(obj) -> str:
    return sha(json.dumps(obj, sort_keys=True).encode())


def norm_text(text: str, roots: list[Path]) -> str:
    """OUT and --sources -> <ROOT>, then this checkout -> <REPO> (cmd.txt holds the path of the
    train_ppo.py that ran, so two checkouts of the same code would differ only there)."""
    for root in roots:
        text = text.replace(str(root), "<ROOT>")
    return text.replace(str(REPO), "<REPO>")


def tensors(obj, prefix: str = "") -> dict[str, str]:
    """Every tensor or array in a (nested) state dict: name -> hash of dtype, shape and bytes."""
    import numpy as np
    import torch

    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(tensors(v, f"{prefix}{k}."))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(tensors(v, f"{prefix}{i}."))
    elif isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        out[prefix[:-1]] = sha(f"{t.dtype}{tuple(t.shape)}".encode() + t.view(-1).view(
            torch.uint8).numpy().tobytes() if t.numel() else b"")
    elif isinstance(obj, np.ndarray):
        out[prefix[:-1]] = sha(f"{obj.dtype}{obj.shape}".encode() + obj.tobytes())
    else:
        out[prefix[:-1]] = sha(repr(obj).encode())
    return out


def model_zip(path: Path, roots: list[Path]) -> dict:
    import torch

    out = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            raw = z.read(name)
            if name.endswith(".pth"):
                out[name] = tensors(torch.load(io.BytesIO(raw), map_location="cpu",
                                               weights_only=False))
            elif name == "data":
                data = json.loads(raw)
                data.pop("start_time", None)  # wall clock (time.time_ns() at learn())
                out[name] = {k: canon(ADDRESS.sub(" at 0x?", norm_text(json.dumps(
                    v, sort_keys=True), roots))) for k, v in data.items()}
            else:
                out[name] = sha(raw)
    return out


def normalizer(path: Path) -> dict:
    raw = path.read_bytes()
    vn = pickle.loads(raw)
    out = {"bytes": sha(raw)}
    for which in ("obs_rms", "ret_rms"):
        rms = getattr(vn, which)
        out[which] = tensors({"mean": rms.mean, "var": rms.var, "count": rms.count})
    return out


def progress(path: Path) -> tuple[list[dict], list[int]]:
    rows, not_ready = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            not_ready.append(row.pop(SCENES_NOT_READY, None))
            rows.append({k: v for k, v in row.items() if k not in WALL_CLOCK})
    return rows, not_ready


def fingerprint_run(d: Path, roots: list[Path]) -> dict:
    out = {}
    lines = (d / "outcomes.jsonl").read_text().splitlines()
    rows = [json.loads(x) for x in lines]
    for row in rows:
        row.pop("elapsed_s")  # wall clock
    out["outcomes.jsonl"] = canon(rows)
    out["outcomes.rows"] = len(rows)
    out["episodes"] = sum(r["episodes"] for r in rows)
    prog, not_ready = progress(d / "progress.csv")
    out["progress.csv"] = canon(prog)
    out["progress.rows"] = len(prog)
    out["progress.columns"] = sorted(prog[0])
    out["scenes_not_ready(timing)"] = not_ready
    for name in ("cmd.txt", "lineage.json", "eval.json"):
        out[name] = sha(norm_text((d / name).read_text(), roots).encode())
    out["model.zip"] = model_zip(d / "model.zip", roots)
    out["vecnormalize.pkl"] = normalizer(d / "vecnormalize.pkl")
    for p in sorted((d / "checkpoints").iterdir()):
        out[f"checkpoints/{p.name}"] = (model_zip(p, roots) if p.suffix == ".zip"
                                        else normalizer(p))
    return out


def tree(d: Path) -> dict:
    return {str(p.relative_to(d)): sha(p.read_bytes()) for p in sorted(d.rglob("*")) if p.is_file()}


def run(cmd: list[str], log: Path) -> float:
    t = time.time()
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}\nlog: {log}")
    return time.time() - t


def record(out: Path, src: Path | None, only: set[str] | None) -> None:
    out = out.resolve()
    src = (src or out).resolve()
    roots = sorted({out, src}, key=lambda p: -len(str(p)))
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    py = sys.executable
    fp = {"help": sha(subprocess.run([py, str(TRAIN), "--help"], capture_output=True,
                                     check=True).stdout), "runs": {}, "seconds": {}}
    fp["train_ppo names"] = json.loads(subprocess.run([py, "-c", NAMES, str(HERE)],
                                                      capture_output=True, check=True).stdout)
    for name, seats, argv in runs(src):
        if only and name not in only:
            continue
        d = out / "runs" / name
        if d.exists():
            sys.exit(f"{d} exists; record into a new folder")
        per_update = N_STEPS * seats
        cmd = [py, str(TRAIN), "--output-dir", str(d), *COMMON, *argv,
               "--robot-steps", str(UPDATES * per_update),
               "--log-every", str(per_update // 2), "--checkpoint-every", str(2 * per_update)]
        fp["seconds"][name] = round(run(cmd, out / "logs" / f"{name}.log"), 1)
        fp["runs"][name] = fingerprint_run(d, roots)
        print(f"{name}: {fp['seconds'][name]} s, {fp['runs'][name]['episodes']} trips")
    if not only:
        tag = out.name
        ce = out / "cross_eval.json"
        r = src / "runs"
        fp["seconds"]["cross_eval"] = round(run(
            [py, str(HERE / "cross_eval.py"), str(ce), "--kind", "empty-short", "--n", "2",
             f"plain={r}/plain/model.zip", f"guess=mirror:{r}/guess/model.zip",
             f"long={r}/reader_long/checkpoints/model_512_steps.zip", "firm=script:firm"],
            out / "logs" / "cross_eval.log"), 1)
        fp["cross_eval.json"] = sha(norm_text(ce.read_text(), roots).encode())
        for name, extra in (("plain", []), ("guess", ["--model", f"{r}/guess/checkpoints/"
                                                                "model_512_steps.zip"])):
            sub = f"check-{tag}"
            fp["seconds"][f"analyze_{name}"] = round(run(
                [py, str(HERE / "analyze_run.py"), str(r / name), "--n", "2", "--kind",
                 "empty-short", "--out", sub, *extra], out / "logs" / f"analyze_{name}.log"), 1)
            fp[f"analyze_run/{name}"] = tree(r / name / sub)
    (out / "fingerprint.json").write_text(json.dumps(fp, indent=1, sort_keys=True))
    print(f"wrote {out / 'fingerprint.json'}; {sum(fp['seconds'].values()):.0f} s in all")


def diff(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}{k}: only in {'B' if k not in a else 'A'}")
            else:
                out += diff(a[k], b[k], f"{path}{k} / ")
        return out
    return [] if a == b else [f"{path[:-3]}: {str(a)[:60]} != {str(b)[:60]}"]


def compare(a: Path, b: Path) -> int:
    fa, fb = (json.loads((p / "fingerprint.json").read_text()) for p in (a, b))
    for f in (fa, fb):
        f.pop("seconds", None)
        for r in f["runs"].values():
            r.pop("scenes_not_ready(timing)", None)
    bad = 0
    names_a, names_b = (set(f.pop("train_ppo names", [])) for f in (fa, fb))
    lost = sorted(names_a - names_b)
    print(f"train_ppo names  {'same' if not lost else 'MISSING in B: ' + ', '.join(lost)} "
          f"({len(names_a)} in A, {len(names_b)} in B; extra in B: {sorted(names_b - names_a)})")
    bad += bool(lost)
    for name in sorted(set(fa["runs"]) | set(fb["runs"])):
        d = diff(fa["runs"].get(name), fb["runs"].get(name))
        n = sum(len(v) if isinstance(v, dict) else 1 for v in fa["runs"].get(name, {}).values())
        print(f"{name:16s} {'same' if not d else 'DIFFERENT'} ({n} entries)")
        for line in d[:20]:
            print("   ", line)
        bad += bool(d)
    for key in sorted(set(fa) | set(fb) - {"runs"}):
        if key == "runs":
            continue
        d = diff(fa.get(key), fb.get(key))
        print(f"{key:16s} {'same' if not d else 'DIFFERENT'}")
        for line in d[:20]:
            print("   ", line)
        bad += bool(d)
    print("ALL SAME" if not bad else f"{bad} DIFFERENT")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("out", type=Path)
    r.add_argument("--sources", type=Path, help="take pool partners and warm starts from here")
    r.add_argument("--only", help="NAME,... (no cross_eval / analyze_run)")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    a = ap.parse_args()
    if a.cmd == "record":
        record(a.out, a.sources, set(a.only.split(",")) if a.only else None)
    else:
        sys.exit(compare(a.a, a.b))


if __name__ == "__main__":
    main()
