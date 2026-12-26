"""Checks of the arena runner; each prints PASS or FAIL. Plays keys 11 and 12 only.

    python experiments/arena/check.py --out SCRATCH_DIR [--q4 q4.json] [--only a b c d e f]

What each check proves is in README.md. Lucas's models are the stand-ins of config_test.toml.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan  # noqa: E402
import run  # noqa: E402
from agents import cross_eval  # noqa: E402

RYAN = plan.REPO / "docs/poster_context/rolecarry"
sys.path.insert(0, str(RYAN))
import smoke_test  # noqa: E402

MODELS_ROOT = plan.tomllib.loads((HERE / "config_test.toml").read_text())["models_root"]
P5H = 'kind = "ryan_model", path = "docs/poster_context/rolecarry/models/P5H_s79.pt"'
LGM = 'kind = "lucas_model", path = "V3_MA_LGM_B_s1/model.zip"'
PLB = 'kind = "lucas_model", path = "V3_MA_PL_B_s1/model.zip"'


def config(file: Path, agents: dict[str, str], key=11, tasks=("T1",), n=8, root=None) -> Path:
    """A small config: the first agent against all of them."""
    lines = [f'{{ id = "{i}", group = "{i}", run = "{i}", {a} }},' for i, a in agents.items()]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        f"key = {key}\ntasks = {json.dumps(tasks)}\nscenes_per_task = {n}\n"
        f"models_root = {json.dumps(str(root or MODELS_ROOT))}\n"
        f"rows = {json.dumps(list(agents)[:1])}\ncolumns = {json.dumps(list(agents))}\n"
        "entries = [\n" + "\n".join(lines) + "\n]\n[met_in_training]\n"
    )
    return file


def play(out: Path, agents: dict[str, str], **kw) -> dict:
    """Play it with the runner's own functions: {(task, end 0, end 1, scene): trip}."""
    cfg = plan.load_config(config(out / "config.toml", agents, **kw))
    trips = {}
    for cell in plan.cells(cfg):
        run.play_cell(cfg, cell, out, run.header_of(cfg))
        for t in plan.read_cell(cfg, cell, out)[1]:
            trips[(t["task"], *t["ends"], t["i"])] = t
    return trips


def compare(what: str, mine: dict, theirs: dict) -> bool:
    """Both: {trip: (outcome, time)}. Every one of their trips must be equal in mine."""
    differ = {k: (mine.get(k), v) for k, v in theirs.items() if mine.get(k) != v}
    print(f"  {what}: {len(theirs) - len(differ)} of {len(theirs)} trips equal")
    for k, (m, t) in differ.items():
        print(f"    {k}: arena {m}, reference {t}")
    return bool(theirs) and not differ


# --------------------------------------------------------------------------------------- checks
def a_lucas(out: Path, _) -> bool:
    """Against cross_eval.play: two models, and a model with a script (random personality)."""
    root = Path(MODELS_ROOT).expanduser()
    specs = {"LGM": str(root / "V3_MA_LGM_B_s1/model.zip"), "firm": "script:firm"}
    specs |= {"PLB": str(root / "V3_MA_PL_B_s1/model.zip")}
    specs |= {"mirrored": "mirror:" + specs["PLB"]}
    agents = {"LGM": LGM, "PLB": PLB, "firm": 'kind = "lucas_script", style = "firm"'}
    agents |= {"mirrored": PLB.replace('"V3', '"mirror:V3')}
    trips = {k: (t["outcome"], t["time"]) for k, t in play(out, agents).items()}
    good = True
    for x, y in (("LGM", "PLB"), ("PLB", "LGM"), ("LGM", "firm"), ("firm", "LGM")) + (
        ("LGM", "mirrored"),
        ("mirrored", "LGM"),
    ):
        rows = cross_eval.play(((x, specs[x]), (y, specs[y]), "T1", 8, "spec", "spec", 11))
        ref = {("T1", x, y, r["i"]): (r["outcome"], round(r["end_s"], 3)) for r in rows}
        good &= compare(f"{x} + {y}", trips, ref)
    return good


def b_ryan(out: Path, _) -> bool:
    """Against smoke_test.play (simple scripts) and exam.py (partners with a role)."""
    simple = {"leads": 'kind = "ryan_script", script = "route"'}
    simple |= {"follows": 'kind = "ryan_script", script = "comply"'}
    trips = play(out / "simple", {"P5H": P5H, **simple})
    mine = {k: (t["outcome"], round(t["time"], 1)) for k, t in trips.items()}
    make = {"P5H": lambda: smoke_test.load("P5H_s79"), "leads": smoke_test.RouteAgent}
    make |= {"follows": smoke_test.ComplianceAgent}
    good = True
    for x, y in (("P5H", "leads"), ("leads", "P5H"), ("P5H", "follows"), ("follows", "P5H")):
        ref = {
            ("T1", x, y, i): smoke_test.play(make[x](), make[y](), scene)
            for i, scene in enumerate(run.scenes_of("T1", 8, 11))
        }
        good &= compare(f"smoke_test {x} + {y}", mine, ref)

    exam = out / "exam"
    shutil.rmtree(exam, ignore_errors=True)
    rows = ["follower", "detour_strong", "leader>follower", "follower>leader", "F>L>F", "L>F>L"]
    command = [sys.executable, RYAN / "exam.py", "--agent", f"P5H={RYAN / 'models/P5H_s79.pt'}"]
    command += ["--key", "11", "--n", "3", "--workers", "1", "--out", exam, "--rows", *rows]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    ref = {row: {} for row in rows}
    for e in map(json.loads, (exam / "episodes.jsonl").read_text().splitlines()):
        name = f"row{rows.index(e['row'])}"
        ends = ("P5H", name) if e["seat"] == 0 else (name, "P5H")
        ref[e["row"]][(e["task"], *ends, e["i"])] = (e["outcome"], round(e["time"], 3))
    n = 1 + max(k[3] for trips in ref.values() for k in trips)
    partners = {f"row{i}": f'kind = "ryan_role_script", row = "{r}"' for i, r in enumerate(rows)}
    trips = play(out / "roles", {"P5H": P5H, **partners}, tasks=plan.TASKS, n=n)
    mine = {k: (t["outcome"], t["time"]) for k, t in trips.items()}
    return all([compare(f"exam {r}", mine, ref[r]) for r in rows]) and good


def c_mixed(out: Path, q4: str | None) -> bool:
    """Against the comparison script's record (same MuJoCo version)."""
    if not q4:
        print("  needs --q4 PATH/q4.json")
        return False
    fields = ("outcome", "time", "decisions", "touch_count")
    trips = play(out, {"P5H_s79": P5H, "V3_MA_LGM_B_s1": LGM})
    mine = {k: tuple(t[f] for f in fields) for k, t in trips.items()}
    ref = {}
    for r in json.loads(Path(q4).read_text()):
        ends = r["pair"].split(" + ")
        if set(ends) == {"P5H_s79", "V3_MA_LGM_B_s1"}:
            ref[("T1", *ends, r["i"])] = (r["outcome"], r["time"], r["decisions"], r["touches"])
    return compare("P5H_s79 with V3_MA_LGM_B_s1, both orders", mine, ref) and len(ref) == 16


def arena(cfg: Path, out: Path, *more: str) -> list[str]:
    return [sys.executable, str(HERE / "run.py"), str(cfg), "--out", str(out), *more]


def d_resume(out: Path, _) -> bool:
    """Kill the runner (one pool worker) in its second cell, check that the worker stops too, run it
    again, compare with an uninterrupted run without a pool."""
    shutil.rmtree(out, ignore_errors=True)
    script = 'kind = "ryan_role_script", row = "F>L>F"'
    firm = 'kind = "lucas_script", style = "firm"'
    cfg = config(out / "c.toml", {"P5H": P5H, "role": script, "firm": firm}, key=12, n=3)
    killed, whole = out / "killed", out / "whole"
    job = subprocess.Popen(
        arena(cfg, killed, "--workers", "1"), stdout=subprocess.DEVNULL, start_new_session=True
    )
    part = killed / "T1__P5H__role.part"
    while job.poll() is None and not (part.exists() and part.read_text().count("\n") >= 3):
        time.sleep(0.01)
    job.send_signal(signal.SIGKILL)
    job.wait()
    deadline, orphan = time.time() + 30, True
    while orphan and time.time() < deadline:  # is any process of the killed runner left?
        time.sleep(0.2)
        try:
            os.killpg(job.pid, 0)
        except ProcessLookupError:
            orphan = False
    print(f"  the killed runner's worker stopped by itself: {not orphan}")
    left = sorted(p.name for p in killed.iterdir())
    print(f"  after the kill: {left}, {part.read_text().count(chr(10)) - 1} trips in the .part")
    first = killed / "T1__P5H__P5H.jsonl"
    before = first.stat().st_mtime_ns
    aggregate = [sys.executable, HERE / "aggregate.py", cfg, "--out"]
    stop = subprocess.run([*aggregate, killed], capture_output=True, text=True)
    loud = stop.returncode != 0 and "P5H__role: partial" in stop.stderr
    loud &= "P5H__firm: missing" in stop.stderr and not (killed / "arena.csv").exists()
    print(f"  aggregate.py refuses the unfinished arena and names the cells: {loud}")
    for folder, workers in ((killed, "1"), (whole, "0")):
        subprocess.run(
            arena(cfg, folder, "--workers", workers), check=True, stdout=subprocess.DEVNULL
        )
        subprocess.run([*aggregate, folder], check=True, stdout=subprocess.DEVNULL)

    def content(folder: Path) -> dict:
        files = {}
        for p in folder.glob("*.jsonl"):
            header, trips = p.read_text().split("\n", 1)
            files[p.name] = ({**json.loads(header), "date": None}, trips)
        return files | {"csv": (folder / "arena.csv").read_text()}

    kept = first.stat().st_mtime_ns == before
    same = content(killed) == content(whole)
    clean = not list(killed.glob("*.part"))
    print(f"  finished cell not replayed: {kept}; files equal except the date: {same}")
    stopped = left == [first.name, part.name] and not orphan
    return stopped and loud and kept and same and clean


def e_refusals(out: Path, _) -> bool:
    """Each command must stop with the expected reason and write no result."""
    shutil.rmtree(out, ignore_errors=True)
    root, good = out / "models", True

    def fake(name: str, lineage_root: str, files=plan.LUCAS_FILES) -> str:
        """A run folder without any real model in it: refused before a load would fail."""
        (root / name).mkdir(parents=True)
        for f in ("model.zip", *files):
            (root / name / f).write_text("x")
        if "lineage.json" in files:
            (root / name / "lineage.json").write_text(json.dumps({"root": lineage_root}))
        (root / name / "cmd.txt").write_text("x\n{}") if "cmd.txt" in files else None
        return f'kind = "lucas_model", path = "{name}/model.zip"'

    def refused(what: str, reason: str, agent: str = P5H, key=11, more=()) -> None:
        nonlocal good
        cfg = config(out / "c.toml", {"x": agent}, key=key, n=1, root=root)
        r = subprocess.run(arena(cfg, out / "result", *more), capture_output=True, text=True)
        ok = r.returncode != 0 and "REFUSED: " in r.stderr and reason in r.stderr
        ok &= not list((out / "result").glob("*"))
        good &= ok
        print(f"  {what}: {'refused' if ok else 'NOT REFUSED AS EXPECTED ' + r.stderr[-300:]}")

    for key in plan.FORBIDDEN_KEYS:
        refused(f"config with key {key}", f"scene key {key} is forbidden", key=key)
    refused("--key 12, config 11", "scene key 12 is not the config's key", more=("--key", "12"))
    sealed = plan.lineage.registry()["test_roots"]
    for s in sealed:
        refused(f"V3_GB_{s}", "names the sealed test root", fake(f"V3_GB_{s}", s))
    refused(
        "sealed root under a harmless name",
        "descends from the sealed test root",
        fake("harmless", "s52/512,512"),
    )
    refused("s52 declared as s30", "x: the config says", fake("V3_X_s52", "s53") + ', root = "s30"')
    refused("no record of the root", "does not say its root", fake("unknown", "unknown:x"))
    (root / "link").symlink_to(root / "V3_GB_s52")
    link = 'kind = "lucas_model", path = "link/model.zip"'
    refused("link to a sealed root", "names the sealed test root", link)
    for f in plan.LUCAS_FILES:
        rest = [g for g in plan.LUCAS_FILES if g != f]
        refused(f"no {f}", "x: missing", fake(f"without_{f}", "s30", rest))
    changed = fake("changed", "s30") + ', sha256 = ["000", "000"]'
    refused("another file than expected", "x: another file", changed)
    refused("path outside models_root", "x: outside", LGM.replace('"V3', '"../../elsewhere/V3'))
    return good and len(sealed) == 12


def f_key_always_passed(out: Path, _) -> bool:
    """Take the default key away from every scene-set function, then play one scene with each kind
    of agent: a call without a key would raise. Every scene played must belong to key 11."""
    import train_ppo

    import who_leads.envs.tidycarry.scene as scene

    for f in (train_ppo.eval_scenes, scene.test_scenes):
        f.__defaults__ = None
        try:
            f("T1", 1)
            return False
        except TypeError:
            pass
    seeds, reset = set(), run.TidyCarryEnv.reset

    def spy(env, *a, **kw):
        seeds.add(kw["scene"].seed)
        return reset(env, *a, **kw)

    run.TidyCarryEnv.reset = spy
    run.scenes_of.cache_clear()
    agents = {"ryan": P5H, "lucas": LGM, "s1": 'kind = "ryan_script", script = "route"'}
    agents |= {"s2": 'kind = "ryan_role_script", row = "F>L>F"'}
    agents |= {"s3": 'kind = "lucas_script", style = "easy"'}
    trips = play(out, agents, tasks=("T4",), n=1)
    run.TidyCarryEnv.reset = reset
    print(f"  {len(trips)} trips with all five kinds, scene seeds {seeds}")
    return len(trips) == 9 and seeds == {1_001_100_000}


CHECKS = {
    "a": ("Lucas + Lucas = cross_eval.play", a_lucas),
    "b": ("Ryan + his scripts = smoke_test.py and exam.py", b_ryan),
    "c": ("Ryan + Lucas = sim-compare q4.json", c_mixed),
    "d": ("resume after a kill; aggregate needs every cell", d_resume),
    "e": ("refusals", e_refusals),
    "f": ("the scene key is always passed", f_key_always_passed),  # last: it removes defaults
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--q4", help="out/q4.json of the simulator comparison, for check c")
    ap.add_argument("--only", nargs="+", default=list(CHECKS), choices=list(CHECKS))
    a = ap.parse_args()
    print("versions:", run.header_of({"key": 11, "scenes_per_task": 0, "sha256": ""})["versions"])
    results = []
    for name in sorted(a.only):
        title, check = CHECKS[name]
        print(f"{name}. {title}", flush=True)
        results.append(check(Path(a.out).resolve() / name, a.q4))
        print(f"{'PASS' if results[-1] else 'FAIL'} {name}", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
