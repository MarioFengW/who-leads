"""Checks of the arena runner; each prints PASS or FAIL. Plays keys 11 and 12 only.

    python experiments/arena/check.py --out SCRATCH_DIR [--q4 q4.json] [--only a b ... i]

What each check proves is in README.md. Lucas's models are the stand-ins of config_test.toml.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
import agents  # noqa: E402
import plan  # noqa: E402
import run  # noqa: E402
import sides  # noqa: E402
from agents import cross_eval  # noqa: E402

SMOKE = plan.RYAN_MODELS
RYAN = plan.REPO / "docs/poster_context/rolecarry"
sys.path[:0] = [str(RYAN), str(plan.REPO / "results/rolecarry/diag/V4_eval")]
import smoke_test  # noqa: E402

MODELS_ROOT = plan.tomllib.loads((HERE / "config_test.toml").read_text())["models_root"]
P5H = 'kind = "ryan_model", path = "docs/poster_context/rolecarry/models/P5H_s79.pt"'
LGM = 'kind = "lucas_model", path = "V3_MA_LGM_B_s1/model.zip"'
PLB = 'kind = "lucas_model", path = "V3_MA_PL_B_s1/model.zip"'
FIELDS_OF_SIDES = ("n_all", "success_all", "n_choice", "success_choice")
FIELDS_OF_SIDES += ("followed_choice", "followed_success_choice")


def config(
    file: Path, agents: dict[str, str], key=11, tasks=("T1",), n=8, root=None, pinned=False, sha=()
) -> Path:
    """A small config: the first agent against all of them."""
    lines = [f'{{ id = "{i}", group = "{i}", run = "{i}", {a} }},' for i, a in agents.items()]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        f"key = {key}\ntasks = {json.dumps(tasks)}\nscenes_per_task = {n}\n"
        f"pinned = {json.dumps(pinned)}\nmodels_root = {json.dumps(str(root or MODELS_ROOT))}\n"
        f"rows = {json.dumps(list(agents)[:1])}\ncolumns = {json.dumps(list(agents))}\n"
        "entries = [\n"
        + "\n".join(lines)
        + "\n]\n[met_in_training]\n[sha256]\n"
        + "".join(f'"{name}" = "{h}"\n' for name, h in dict(sha).items())
    )
    return file


def play(out: Path, agents: dict[str, str], **kw) -> dict:
    """Play it with the runner's own functions: {(task, end 0, end 1, scene): trip}."""
    cfg = plan.load_config(config(out / "config.toml", agents, **kw))
    trips = {}
    manifest = run.manifest_of(cfg)
    run.play_and_log(cfg, plan.cells(cfg), out, manifest, workers=0)
    for cell in plan.cells(cfg):
        for t in plan.read_cell(cfg, cell, out, manifest):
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
    stopped = left == [first.name, part.name, "manifest.json"] and not orphan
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

    def refused(what: str, reason: str, agent: str = P5H, more=(), **kw) -> None:
        nonlocal good
        cfg = config(out / "c.toml", {"x": agent}, **{"n": 1, "root": root, **kw})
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
    declared = fake("V3_X_s52", "s53") + ', root = "s30"'
    files = [f"V3_X_s52/{f}" for f in ("model.zip", *plan.LUCAS_FILES)]
    sha = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files}
    refused("s52 declared as s30", "x: the config says", declared, sha=sha)
    refused("no record of the root", "does not say its root", fake("unknown", "unknown:x"))
    (root / "link").symlink_to(root / "V3_GB_s52")
    link = 'kind = "lucas_model", path = "link/model.zip"'
    refused("link to a sealed root", "names the sealed test root", link)
    for f in plan.LUCAS_FILES:
        rest = [g for g in plan.LUCAS_FILES if g != f]
        refused(f"no {f}", "x: missing", fake(f"without_{f}", "s30", rest))

    n_text = "scenes_per_task must be a whole number"
    for n in (0, -1, 100_001, 1.5, "true", '"8"'):  # key 6 with 100,001 scenes reaches key 7
        refused(f"key 6 with {n} scenes", n_text, key=6, n=n)
    plan.load_config(config(out / "c.toml", {"x": P5H}, key=6, n=100_000))  # read, not played
    last, sealed_first = plan.TEST_SEED_BASE + 699_999, plan.TEST_SEED_BASE + 700_000
    print(f"  key 6 with 100000 scenes is accepted; its last seed {last} < key 7's {sealed_first}")

    agent = fake("pinned", "s30")
    names = [f"pinned/{f}" for f in ("model.zip", *plan.LUCAS_FILES)]
    sha = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
    full = "needs the full sha256 of each"
    for pinned in (True, False):
        for name in names:
            rest = {k: v for k, v in sha.items() if k != name}
            what, kw = f"pinned = {pinned}, {name}", {"pinned": pinned, "agent": agent}
            refused(f"{what}: hash missing", full, sha=rest, **kw)
            refused(f"{what}: hash short", full, sha={**sha, name: sha[name][:12]}, **kw)
            refused(f"{what}: hash wrong", "not the file", sha={**sha, name: "0" * 64}, **kw)
    refused("pinned, no hashes", full, agent, pinned=True)
    refused("pinned, Ryan's model without a hash", full, pinned=True)
    ryan = "docs/poster_context/rolecarry/models/P5H_s79.pt"
    refused("pinned, Ryan's model changed", "not the file", pinned=True, sha={ryan: "0" * 64})
    elsewhere = "results/rolecarry/checkpoints/P5H_s79/final.pt"
    h = hashlib.sha256((plan.REPO / elsewhere).read_bytes()).hexdigest()
    other = P5H.replace(ryan, elsewhere)
    refused("pinned, Ryan's model elsewhere", "must be in", other, pinned=True, sha={elsewhere: h})
    refused(
        "sealed name with a root but no hashes", full, fake("V3_Y_s2", "s30") + ', root = "s30"'
    )
    refused("hash of an unknown file", "files of no entry", sha={"typo/model.zip": "0" * 64})
    for name in ("config.toml", "config_smoke.toml"):
        cfg = plan.load_config(HERE / name)
        print(f"  {name}: pinned {cfg['pinned']}, {len(cfg['sha256'])} full hashes")
        good &= cfg["pinned"]
    refused("path outside models_root", "x: outside", LGM.replace('"V3', '"../../elsewhere/V3'))
    return good and len(sealed) == 12


def f_key_always_passed(out: Path, _) -> bool:
    """Take the default key away from every scene-set function, then play one scene with each kind
    of agent: a call without a key would raise. Every scene played must belong to key 11."""
    import train_ppo

    import who_leads.envs.tidycarry.scene as scene

    functions = (train_ppo.eval_scenes, scene.test_scenes)
    defaults = [f.__defaults__ for f in functions]
    for f in functions:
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
    for f, d in zip(functions, defaults, strict=True):
        f.__defaults__ = d
    print(f"  {len(trips)} trips with all five kinds, scene seeds {seeds}")
    return len(trips) == 9 and seeds == {1_001_100_000}


def g_roles(out: Path, _) -> bool:
    """All six partner rows on the scenes Ryan's exam picks from key 12 (the switching rows: only
    scenes with a decision). His v3._job, from his own job list, against the arena's seat: the same
    set-up of the partner (role, route, switch points, forced sides) and the same trip."""
    import exam
    import v4

    import who_leads.envs.tidycarry.scene as scene

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    agents._patch_switches()
    original, setup, seen = scene.test_scenes, agents.evaluation.EvalRolePartner.setup, []
    scene.test_scenes = exam.Scenes  # and the names below: as exam.main does
    v4.HERE, v4.is_ref, v4.ckpt = out, lambda name: False, lambda name: str(SMOKE / f"{name}.pt")
    without_sides = False

    def spy(partner, *a, **kw):
        setup(partner, *a, **kw)
        what = ("fam_a", "route_a", "style_a", "fam_b", "style_b", "t_switch", "t_back")
        what += ("forced_sides", "v3_cfg", "tier", "leader_ctl", "seat", "gain_override")
        seen.append({k: getattr(partner, k) for k in what})
        if without_sides:
            partner.forced_sides = {}

    agents.evaluation.EvalRolePartner.setup = spy

    def arena_trip(j: dict) -> tuple:
        row = f'kind = "ryan_role_script", row = "{j["row"]}"'
        cfg = plan.load_config(config(out / "c.toml", {"P5H_s79": P5H, "row": row}, key=12))
        seats = [agents.make_seat(cfg, cfg["entries"][e]) for e in ("P5H_s79", "row")]
        scenes = run.scenes_of(j["task"], 64, 12)
        env = run.TidyCarryEnv(j["task"], run.PARAMS)
        trip = run.Trip(12, scenes, j["i"], None)
        t = run.play_trip(env, seats if j["seat"] == 0 else seats[::-1], trip)
        return t["outcome"], t["time"]

    good, jobs = True, v4.v3_jobs(list(exam.ROWS), ["P5H_s79"], 12, n=3)
    for row in exam.ROWS:
        same_setup = same_trip = forced = switched = back = changed = 0
        mine = [j for j in jobs if j["row"] == row]
        for j in mine:
            seen.clear()
            e = agents.v3._job(dict(j["v3"], spec=j["spec"]))
            ref = (e["outcome"], round(e["time"], 3))
            result = arena_trip(j)
            same_setup += seen[0] == seen[1]
            same_trip += result == ref
            forced += bool(seen[0]["forced_sides"])
            switched, back = switched + ("t_sw1" in e), back + ("t_sw2" in e)
            if seen[0]["forced_sides"]:
                without_sides = True
                changed += arena_trip(j) != ref
                without_sides = False
        print(
            f"  {row}: set-up equal {same_setup}, trip equal {same_trip} of {len(mine)}; sides "
            f"forced in {forced}; role changed in {switched}, changed back in {back}; "
            f"{changed} trips differ if the sides are left out"
        )
        good &= len(mine) == 18 == same_setup == same_trip
        if row in ("F>L>F", "L>F>L"):
            good &= forced == 18 and switched > 0 and back > 0 and changed > 0
    agents.evaluation.EvalRolePartner.setup, scene.test_scenes = setup, original
    return good


def h_manifest(out: Path, _) -> bool:
    """A finished small arena; then every kind of mismatch must stop both run.py and aggregate.py
    before they write anything. --only never writes arena.csv."""
    shutil.rmtree(out, ignore_errors=True)
    root, good = out / "models", True
    source = Path(MODELS_ROOT).expanduser() / "V3_MA_PL_B_s1"
    shutil.copytree(source, root / "V3_MA_PL_B_s1")
    cfg = config(out / "c.toml", {"P5H": P5H, "PLB": PLB}, key=12, n=1, root=root)
    done = out / "done"
    subprocess.run(arena(cfg, done), check=True, stdout=subprocess.DEVNULL)
    cell = "T1__P5H__PLB.jsonl"

    def content(folder: Path) -> dict:
        return {p.name: p.read_text() for p in folder.iterdir()}

    def count(config_file: Path, folder: Path, *more: str) -> list:
        return [sys.executable, HERE / "aggregate.py", config_file, "--out", folder, *more]

    def refused(what: str, reason: str, change, config_file=cfg, counts=True) -> None:
        nonlocal good
        folder = out / "changed"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(done, folder)
        change(folder)
        before = content(folder)
        for command in [arena(config_file, folder)] + [count(config_file, folder)] * counts:
            r = subprocess.run(command, capture_output=True, text=True)
            ok = r.returncode != 0 and "REFUSED: " in r.stderr and reason in r.stderr
            ok &= content(folder) == before
            good &= ok
            name = Path(command[1]).name
            print(f"  {what}, {name}: {'refused' if ok else 'NOT AS EXPECTED ' + r.stderr[-300:]}")

    def edit(name: str, **fields):
        def change(folder: Path) -> None:
            first, *rest = (folder / name).read_text().split("\n", 1)
            whole = name == "manifest.json"
            data = json.loads((folder / name).read_text() if whole else first)
            data |= fields
            text = json.dumps(data)
            (folder / name).write_text(text if whole else "\n".join([text, *rest]))

        return change

    refused("other commit", "different ['commit']", edit("manifest.json", commit="0" * 40))
    other = out / "other.toml"
    other.write_text(cfg.read_text() + "# a comment\n")
    refused("other config", "different ['config_sha256']", lambda f: None, other)
    refused("other cell list", "different ['cells']", edit("manifest.json", cells=[]))
    versions = json.loads((done / "manifest.json").read_text())["versions"] | {"scipy": "0"}
    # aggregate.py sees this one through the cell files, which name another manifest
    refused("other package", "different ['versions", edit("manifest.json", versions=versions))
    refused("cell of another commit", cell, edit(cell, commit="0" * 40))
    refused("cell of other models", cell, edit(cell, manifest_sha256="0" * 64))
    refused("cell without a header", cell, lambda f: (f / cell).write_text("x\n"))
    refused("no manifest", "no manifest.json", lambda f: (f / "manifest.json").unlink())
    side = root / "V3_MA_PL_B_s1/cmd.txt"
    text = side.read_text()
    side.write_text(text + " ")
    refused("changed cmd.txt", "different ['files']", lambda f: None, counts=False)
    side.write_text(text)

    subprocess.run(count(cfg, done, "--only", "PLB"), check=True, stdout=subprocess.DEVNULL)
    meta = json.loads((done / "arena_partial_meta.json").read_text())["coverage"]
    partial = (done / "arena_partial.csv").exists() and not (done / "arena.csv").exists()
    print(f"  --only: arena_partial.csv and no arena.csv: {partial}, coverage {meta}")
    subprocess.run(count(cfg, done), check=True, stdout=subprocess.DEVNULL)
    whole = json.loads((done / "arena_meta.json").read_text())["coverage"]
    print(f"  complete: arena.csv {(done / 'arena.csv').exists()}, coverage {whole}")
    good &= partial and meta == {"cells": 1, "cells_of_full_config": 2}
    return good and (done / "arena.csv").exists() and set(whole.values()) == {2}


def i_sides(out: Path, _) -> bool:
    """P5H_s79 with the three insisting columns on key 12. (1) On every trip of a scene with a
    choice, the sides replayed from the recorded points (5 Hz) against the partner's own tracker
    (25 Hz), as the partner last held it and after the last step, which only the exam's loop still
    feeds in. (2) sides.py's numbers against a count from the same files that shares no code with
    it."""
    shutil.rmtree(out, ignore_errors=True)
    rows = {"R_insists": "detour_strong", "R_switch_A": "F>L>F", "R_switch_B": "L>F>L"}
    partners = {c: f'kind = "ryan_role_script", row = "{r}"' for c, r in rows.items()}
    live, play_trip = [], run.play_trip

    def spy(env, seats, trip) -> dict:
        t = play_trip(env, seats, trip)
        for seat in seats:
            if isinstance(seat, agents.RyanRoleSeat):
                held = seat.tracker.sides.tolist()
                seat.tracker.update(env.raw_state()["bar_pos"])
                live.append((seat.row, env.scene.task, seat.end, trip.i, held, seat.tracker))
        return t

    run.play_trip = spy
    trips = play(out, {"P5H_s79": P5H, **partners}, key=12, tasks=plan.TASKS, n=16)
    run.play_trip = play_trip
    cfg = plan.load_config(out / "config.toml")
    (out / "manifest.json").write_text(json.dumps(run.manifest_of(cfg)))

    good, column = True, {r: c for c, r in rows.items()}
    for row in rows.values():
        n = same_sides = same_verdict = late = exam_sides = exam_verdict = 0
        for _, task, end, i, held, tracker in (x for x in live if x[0] == row):
            if not held:  # no choice in this scene
                continue
            ends = ("P5H_s79", column[row]) if end == 1 else (column[row], "P5H_s79")
            t, after = trips[(task, *ends, i)], tracker.sides.tolist()
            wanted = agents.forced_sides(row, tracker.routes)
            replay = sides.replayed_sides(tracker.routes, t["bar_xy"]).tolist()
            way = [sides.went_partners_way(s, wanted) for s in (replay, held, after)]
            n, late = n + 1, late + (held != after)
            same_sides, exam_sides = same_sides + (replay == held), exam_sides + (replay == after)
            same_verdict += way[0] == way[1]
            exam_verdict += way[0] == way[2]
            if not replay == held == after:
                print(f"    {task} {ends} scene {i}, {t['outcome']}: replayed {replay},")
                print(f"      held {held}, after the last step {after},")
                print(f"      wanted {list(wanted.values())}")
        print(
            f"  {column[row]}: {n} trips on scenes with a choice. Replay = the tracker as held: "
            f"sides {same_sides}, verdict {same_verdict}; = after the last step: "
            f"sides {exam_sides}, verdict {exam_verdict} "
            f"(the last step changed the sides in {late})"
        )
        good &= n > 0 and same_verdict == exam_verdict == n

    def recount(task: str, col: str, end: int) -> dict[str, str]:
        """From the file's lines and the route map: no tracker, no forced_sides, no sides.py."""
        file = out / f"{task}__P5H_s79__{col}.jsonl"
        lines = [json.loads(x) for x in file.read_text().splitlines()[1:]]
        lines = [t for t in lines if t["ends"][end] == "P5H_s79"]
        won = {t["i"] for t in lines if t["outcome"] == "success"}
        choice, followed = set(), set()
        for t in lines:
            m = agents.ROUTES.get(cross_eval.eval_scenes(task, 16, run.PARAMS, 12, "spec")[t["i"]])
            (ux, uy), right_way = m.u, []
            for j in range(len(m.decisions)):
                (cx, cy), (left, right) = m.center(j), m.dec_cost[j]
                rel = [(x - cx, y - cy) for x, y in t["bar_xy"]]
                past = [(x, y) for x, y in rel if x * ux + y * uy >= 0]
                on_right = bool(past) and past[0][0] * uy - past[0][1] * ux >= 0
                right_way.append(bool(past) and on_right == (left <= right))
            if right_way:
                choice.add(t["i"])
                followed |= {t["i"]} if all(right_way) else set()
        sets = (range(len(lines)), won, choice, choice & won, followed, followed & won)
        return dict(zip(FIELDS_OF_SIDES, (str(len(x)) for x in sets), strict=True))

    command = [sys.executable, HERE / "sides.py", out / "config.toml", "--out", out]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    with open(out / "arena_sides.csv") as f:
        table = list(csv.DictReader(f))
    lines = [(t, c, e) for t in plan.TASKS for c in rows for e in (0, 1)]
    differ = [t["task"] for t in table] != [x[0] for x in lines]
    for line, (task, col, end) in zip(table, lines, strict=True):
        who = {"task": task, "row_id": "P5H_s79", "col_id": col, "row_seat": str(end)}
        mine = who | recount(task, col, end)
        print(f"  {task} {col} row at end {end}: {[int(line[k]) for k in FIELDS_OF_SIDES]}", end="")
        print(" = recount" if line == mine else f" BUT RECOUNT {mine}")
        differ |= line != mine
    good &= not differ

    (out / "arena_sides.csv").unlink()
    (out / "T8__P5H_s79__R_insists.jsonl").rename(out / "T8__P5H_s79__R_insists.part")
    stop = subprocess.run(command, capture_output=True, text=True)
    loud = stop.returncode != 0 and "R_insists: partial" in stop.stderr
    loud &= not (out / "arena_sides.csv").exists()
    subprocess.run([*command, "--only", "R_switch_A"], check=True, stdout=subprocess.DEVNULL)
    partial = (out / "arena_sides_partial.csv").exists() and not (out / "arena_sides.csv").exists()
    print(f"  sides.py refuses an unfinished arena: {loud}; --only writes the partial: {partial}")
    return good and loud and partial


CHECKS = {
    "a": ("Lucas + Lucas = cross_eval.play", a_lucas),
    "b": ("Ryan + his scripts = smoke_test.py and exam.py", b_ryan),
    "c": ("Ryan + Lucas = sim-compare q4.json", c_mixed),
    "d": ("resume after a kill; aggregate needs every cell", d_resume),
    "e": ("refusals", e_refusals),
    "f": ("the scene key is always passed", f_key_always_passed),
    "g": ("Ryan's partner rows on decision scenes = v3._job", g_roles),
    "h": ("manifest, mixed results, partial counts", h_manifest),
    "i": ("sides from the recorded bar = the partner's live tracker; sides.py recounted", i_sides),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--q4", help="out/q4.json of the simulator comparison, for check c")
    ap.add_argument("--only", nargs="+", default=list(CHECKS), choices=list(CHECKS))
    a = ap.parse_args()
    versions = run.manifest_of(plan.load_config(HERE / "config_test.toml"))["versions"]
    print(f"code {plan.commit()}\nversions {versions}")
    results = []
    for name in sorted(a.only):
        title, check = CHECKS[name]
        print(f"{name}. {title}", flush=True)
        results.append(check(Path(a.out).resolve() / name, a.q4))
        print(f"{'PASS' if results[-1] else 'FAIL'} {name}", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
