"""val_eval.py and val_eval.sh: the pinned validation set, the ceilings, RUN/val_<hash>.json and
the wrapper over a run's checkpoints (AUDIT-SPEC E2b)."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tidycarry"))
import lineage as lin  # noqa: E402
import val_eval as ve  # noqa: E402
import val_suite as vs  # noqa: E402

SCRIPT = ROOT / "scripts" / "tidycarry" / "val_eval.sh"
PH = ("launch", "pass", "settle")

# --- the validation set -----------------------------------------------------------------------

SET = {"pool": {"pa": "_pool/pa/checkpoints/model_10_steps.zip", "pb": "PB/model.zip"},
       "stranger": {"sx": "SX/checkpoints/model_6_steps.zip"}, "n": 2, "kind": "T1"}


def test_hash_changes_with_every_field_but_not_with_about():
    h = ve.set_hash(SET)
    assert len(h) == 12
    changed = [{**SET, "pool": {**SET["pool"], "pa": "_pool/pa/checkpoints/model_11_steps.zip"}},
               {**SET, "pool": {"pa2": SET["pool"]["pa"], "pb": SET["pool"]["pb"]}},
               {**SET, "pool": {"pa": SET["pool"]["pa"]}},
               {**SET, "stranger": {"sy": "SX/checkpoints/model_6_steps.zip"}},
               {**SET, "n": 3}, {**SET, "kind": "T4"}]
    hashes = {ve.set_hash(c) for c in changed} | {ve.set_hash(SET, key=7)}
    assert h not in hashes and len(hashes) == len(changed) + 1
    assert ve.set_hash({**SET, "about": ["anything"]}) == h
    # the order of the keys in the file does not matter
    assert ve.set_hash({"kind": "T1", "n": 2, "stranger": SET["stranger"],
                        "pool": dict(reversed(list(SET["pool"].items())))}) == h


def test_repo_val_set_parses_and_is_pinned_as_specified():
    d = ve.load_set(ve.DEFAULT_SET)
    assert (d["n"], d["kind"]) == (32, "T1")
    assert d["pool"] == {"stack2": "_pool_v3a/stack2/checkpoints/model_31000000_steps.zip",
                         "s11": "_pool_v3a/s11/checkpoints/model_79000000_steps.zip",
                         "s12": "_pool_v3a/s12/checkpoints/model_112000000_steps.zip",
                         "s13": "_pool_v3a/s13/checkpoints/model_67000000_steps.zip"}
    assert d["stranger"] == {"line5r2": "V3_A_line5_s1_r2/checkpoints/model_6000000_steps.zip"}
    assert d["about"] and any("not comparable" in line for line in d["about"])
    for name, rel in {**d["pool"], **d["stranger"]}.items():
        assert vs.NAME.fullmatch(name)
        p = Path(rel)
        assert not p.is_absolute() and ".." not in p.parts and vs.model_run(p) is not None


def test_repo_val_set_has_no_test_root_where_the_index_can_tell():
    d = ve.load_set(ve.DEFAULT_SET)
    reg = lin.registry()
    index = json.loads(lin.INDEX.read_text())
    known = 0
    for rel in [*d["pool"].values(), *d["stranger"].values()]:
        run = str(vs.model_run(Path(rel)))
        root = reg.get("aliases", {}).get(run) or (index.get(run) or {}).get("root")
        if root is None:
            continue  # not in the index: val_suite checks it on the host
        known += 1
        assert root not in reg["test_roots"]
        assert root in reg["train_roots"]
    assert known >= 1  # at least the stranger (s5) is in the index
    s = str(vs.model_run(Path(d["stranger"]["line5r2"])))
    assert index[s]["root"] == "s5"


@pytest.mark.parametrize("change, msg", [
    ({"pool": {"pa": "/abs/RUN/model.zip"}}, "relative path"),
    ({"pool": {"pa": "A/../B/model.zip"}}, "relative path"),
    ({"pool": {"pa": "A/sub/snapshot.zip"}}, "relative path"),
    ({"pool": {"pa": "A,B/model.zip"}}, "relative path"),
    ({"pool": {"x": "A/model.zip"}}, "name 'x'"),
    ({"pool": {"x-mirror": "A/model.zip"}}, "name 'x-mirror'"),
    ({"pool": {"firm": "A/model.zip"}}, "name 'firm'"),
    ({"pool": {"--key": "A/model.zip"}}, "name '--key'"),
    ({"pool": {"sx": "A/model.zip"}}, "name 'sx'"),
    ({"pool": {}}, "at least one robot"),
    ({"n": 0}, "n must be"),
])
def test_bad_val_sets_are_refused(tmp_path, change, msg):
    f = tmp_path / "set.json"
    f.write_text(json.dumps({**SET, **change}))
    with pytest.raises(SystemExit, match=msg):
        ve.load_set(f)


def test_suite_args_for_val_suite(tmp_path):
    args = ve.suite_args(SET, tmp_path)
    assert args == [f"--pool=pa={tmp_path}/_pool/pa/checkpoints/model_10_steps.zip,"
                    f"pb={tmp_path}/PB/model.zip",
                    f"--stranger=sx={tmp_path}/SX/checkpoints/model_6_steps.zip",
                    "--n=2", "--kind=T1"]
    assert ve.ceilings_path(SET, tmp_path) == \
        tmp_path / "_val" / f"ceilings_{ve.set_hash(SET)}.json"


# --- ceilings ---------------------------------------------------------------------------------


def result(pairs, n=4, key=vs.SELECT_KEY, scene_set="picking"):
    return {"meta": {"n": n}, "key": key, "scene_set": scene_set, "trips": [],
            "pairs": [{"a": a, "b": b, "n": n, "success": k} for a, b, k in pairs]}


def test_ceilings_from_hand_made_results():
    c = ve.ceilings({"pa": result([("pa", "pa", 3)]), "sx": result([("sx", "sx", 0)])},
                    result([("firm", "easy", 3), ("easy", "firm", 2)]), 4)
    assert c["robots"] == {"pa": {"success": 3, "trips": 4, "rate": 0.75},
                           "sx": {"success": 0, "trips": 4, "rate": 0.0}}
    assert c["scripted"] == {"pair": ["firm", "easy"], "success": 5, "trips": 8, "rate": 0.625}


@pytest.mark.parametrize("bad, msg", [
    ({"self": result([("pa", "pb", 3)])}, "pa \\+ pa missing"),
    ({"script": result([("firm", "easy", 3)])}, "easy \\+ firm missing"),
    ({"self": result([("pa", "pa", 3)], n=3)}, "n 3"),
    ({"self": result([("pa", "pa", 3)], key=7, scene_set="test")}, "not on the validation"),
])
def test_ceilings_refuse_incomplete_results(bad, msg):
    selfs = {"pa": bad.get("self", result([("pa", "pa", 3)]))}
    script = bad.get("script", result([("firm", "easy", 3), ("easy", "firm", 2)]))
    with pytest.raises(ValueError, match=msg):
        ve.ceilings(selfs, script, 4)


# --- RUN/val_<hash>.json --------------------------------------------------------------------------


def suite_doc(succ: dict, n=4, model="M", runs=Path("/R"), d=SET):
    """A val_suite result for x with partners {name: (X first, X second)} successes, through
    val_suite.summarize, so the rows are what val_suite writes."""
    groups = {"x": "self", "x-mirror": "mirror", "easy": "scripted", "firm": "scripted",
              "mild": "scripted", "changer": "scripted", "wrong": "wrong",
              **{p: "pool" for p in d["pool"]}, **{s: "stranger" for s in d["stranger"]}}
    pairs = []
    for name, ok in succ.items():
        orders = [("x", "x")] if name == "x" else [("x", name), (name, "x")]
        for (a, b), k in zip(orders, ok, strict=True):
            pairs.append({"a": a, "b": b, "n": n, "success": k, "relation": "strangers",
                          "phases": {"launch": n - k, "pass": 0, "settle": 0}})
    r = {"meta": {"n": n}, "pairs": pairs, "key": vs.SELECT_KEY, "scene_set": "picking"}
    pool, stranger = ve.absolute(d, runs)
    return {"robot": "x", "key": vs.SELECT_KEY, "scene_set": "picking", "n": n, "kind": d["kind"],
            "models": {"robot": model, "pool": pool, "stranger": stranger},
            **vs.summarize(r, "x", groups), "lineage": {"allowed_unresolved": False}}


BASE = {"x": (3,), "x-mirror": (2, 1), "easy": (4, 4), "firm": (2, 2), "mild": (0, 2),
        "changer": (1, 1), "wrong": (0, 0), "pa": (4, 2), "pb": (0, 0), "sx": (1, 0)}
CEIL = {"hash": ve.set_hash(SET),
        "robots": {"pa": {"success": 3, "trips": 4, "rate": 0.75},
                   "pb": {"success": 0, "trips": 4, "rate": 0.0},
                   "sx": {"success": 1, "trips": 4, "rate": 0.25}},
        "scripted": {"pair": ["firm", "easy"], "success": 5, "trips": 8, "rate": 0.625}}


def test_tag_rows_shares_and_ceilings():
    row = ve.tag_row("model_5000000_steps", suite_doc(BASE), CEIL)
    assert (row["steps"], row["final"]) == (5_000_000, False)
    p = {q["name"]: q for q in row["partners"]}
    # pool pa: 6/8 against a ceiling of 3/4
    assert (p["pa"]["rate"], p["pa"]["ceiling"], p["pa"]["share"]) == (0.75, 0.75, 1.0)
    assert (p["pa"]["success"], p["pa"]["trips"]) == (6, 8)
    assert p["pa"]["phases"] == {"launch": 2, "pass": 0, "settle": 0}
    # a zero ceiling: no share, flagged weak, still in the group rate
    assert (p["pb"]["ceiling"], p["pb"]["share"], p["pb"]["weak_ceiling"]) == (0.0, None, True)
    assert row["groups"]["pool"] == (0.75 + 0.0) / 2
    # the stranger's ceiling is below 0.5: flagged, still counted
    assert (p["sx"]["share"], p["sx"]["weak_ceiling"]) == (0.125 / 0.25, True)
    assert row["groups"]["stranger"] == 0.125
    # the scripted ceiling for easy, firm, mild and changer; none for wrong and self
    for s in ("easy", "firm", "mild", "changer"):
        assert p[s]["ceiling"] == 0.625 and p[s]["weak_ceiling"] is False
    assert p["easy"]["share"] == 1.0 / 0.625
    for s in ("wrong", "x"):
        assert (p[s]["ceiling"], p[s]["share"], p[s]["weak_ceiling"]) == (None, None, False)
    # the mirror's ceiling is X's own self rate in the same file (3/4)
    assert (p["x-mirror"]["rate"], p["x-mirror"]["ceiling"]) == (3 / 8, 0.75)
    assert p["x-mirror"]["share"] == 0.5
    # the summary is val_suite's raw summary, shares are not folded in
    assert row["summary"] == suite_doc(BASE)["summary"]


def test_mirror_with_a_zero_self_rate_has_no_share():
    row = ve.tag_row("model", suite_doc({**BASE, "x": (0,)}), CEIL)
    m = next(q for q in row["partners"] if q["name"] == "x-mirror")
    assert (m["ceiling"], m["share"], m["weak_ceiling"]) == (0.0, None, True)
    assert (row["steps"], row["final"]) == (None, True)


def test_val_record_orders_tags_and_picks_the_best_with_ties_to_the_later():
    low = suite_doc({**BASE, "pa": (0, 0)})
    high = suite_doc(BASE)
    docs = {"model": high, "model_10000000_steps": high, "model_5000000_steps": high,
            "model_15000000_steps": low}
    rec = ve.val_record("RUN_A", SET, CEIL, docs)
    assert [t["tag"] for t in rec["tags"]] == ["model_5000000_steps", "model_10000000_steps",
                                               "model_15000000_steps", "model"]
    assert rec["best"] == "model"  # three tie; the final model counts as the latest
    del docs["model"]
    rec = ve.val_record("RUN_A", SET, CEIL, docs)
    assert rec["best"] == "model_10000000_steps"  # tie with 5M: the later step
    assert rec["hash"] == ve.set_hash(SET) and rec["key"] == vs.SELECT_KEY
    assert rec["scene_set"] == "picking" and rec["run"] == "RUN_A"
    assert rec["ceilings"]["scripted"]["rate"] == 0.625
    assert any("biased upward" in line for line in rec["about"])
    assert ve.val_record("RUN_A", SET, CEIL, {})["best"] is None


def test_val_record_refuses_ceilings_of_another_val_set():
    with pytest.raises(ValueError, match="ceilings are for validation set"):
        ve.val_record("R", {**SET, "n": 3}, CEIL, {})


def test_matches_needs_the_same_model_set_n_kind_and_key(tmp_path):
    doc = suite_doc(BASE, n=2, model="/R/A/model.zip", runs=tmp_path)
    assert ve.matches(doc, SET, tmp_path, "/R/A/model.zip")
    assert not ve.matches(doc, SET, tmp_path, "/R/B/model.zip")
    assert not ve.matches(doc, {**SET, "n": 3}, tmp_path, "/R/A/model.zip")
    assert not ve.matches(doc, {**SET, "kind": "T4"}, tmp_path, "/R/A/model.zip")
    assert not ve.matches(doc, SET, tmp_path / "other", "/R/A/model.zip")
    assert not ve.matches({**doc, "key": 7}, SET, tmp_path, "/R/A/model.zip")
    other = {**SET, "stranger": {"sx": "SY/model.zip"}}
    assert not ve.matches(doc, other, tmp_path, "/R/A/model.zip")


# --- val_eval.sh with a stub interpreter ------------------------------------------------------

STUB = """#!{python}
# Stands in for the lab's Python: records every call; plays val_suite.py with a fixed result
# (successes from the checkpoint's steps) after val_suite's own lineage check (refusing as it does),
# refuses runs named in STUB_REFUSE, fails build with STUB_FAIL_BUILD, measures the ceilings
# (ceilings --force) with a fixed record, and hands every other call (val_eval.py) to the real
# interpreter. With STUB_EDIT_SET (the content of another validation set), just before build it
# writes that content over the VAL_SET file the wrapper was given, or with STUB_EDIT_SNAPSHOT=1
# over the file build is given (the wrapper's snapshot).
import json, os, sys
from pathlib import Path
argv = sys.argv[1:]
with open(os.environ["STUB_LOG"], "a") as f:
    f.write(json.dumps(argv) + "\\n")
sys.path.insert(0, os.environ["STUB_TESTS"])
evaluator = argv[0].endswith("val_eval.py")
# val_eval.py reads the set file it is given; val_suite.py plays the set of the test's VAL_SET
d = json.loads(Path(argv[2] if evaluator else os.environ["VAL_SET"]).read_text())
runs = Path(os.environ["STUB_RUNS"])
if evaluator and argv[1] == "build" and os.environ.get("STUB_EDIT_SET"):
    edited = argv[2] if os.environ.get("STUB_EDIT_SNAPSHOT") else os.environ["VAL_SET"]
    Path(edited).write_text(os.environ["STUB_EDIT_SET"])
if argv[0].endswith("val_eval.py") and argv[1] == "ceilings" and "--force" in argv:
    import test_tidycarry_val_eval as t
    t.write_ceilings(d, runs)
    print("ceilings: measured (stub)")
    sys.exit(0)
if argv[0].endswith("val_eval.py") and argv[1] == "build" and os.environ.get("STUB_FAIL_BUILD"):
    sys.exit("build failed (stub)")
if argv[0].endswith("val_eval.py") and argv[1] == "build" and os.environ.get("STUB_TOUCH"):
    with open(os.environ["STUB_TOUCH"], "ab") as f:  # rewritten after it was verified
        f.write(b" rewritten")
if not argv[0].endswith("val_suite.py"):
    os.execv(sys.executable, [sys.executable, *argv])
import test_tidycarry_val_eval as t
out, x = argv[1], argv[2].split("=", 1)[1]
if any(f"/{{r}}/" in x for r in os.environ.get("STUB_REFUSE", "").split(",") if r):
    sys.exit("stranger sx is not a stranger to x: met")
allow = "--allow-unresolved" in argv
trace = t.suite_lineage(d, runs, x, allow)  # val_suite's check: SystemExit refuses the run
tag = Path(x).stem
k = (int(tag.split("_")[1]) // 2_500_000) % 3 if tag != "model" else 1
doc = t.suite_doc({{**t.BASE, "pa": (k, k)}}, n=d["n"], model=x, runs=runs, d=d)
doc["lineage"] = trace
Path(out).write_text(json.dumps(doc))
"""


def suite_lineage(d, runs, model, allow=False):
    """The lineage record val_suite writes for X=model with the validation set d (its check, run
    as its main runs it); raises SystemExit where val_suite refuses."""
    pool, stranger = ve.absolute(d, runs)
    _, _, spec, real = vs.split_robot(f"x={model}", "robot under test")
    reals = {"x": real, **{n: vs.split_robot(f"{n}={p}", n)[3]
                           for n, p in {**pool, **stranger}.items()}}
    return vs.check_lineage("x", spec, pool, stranger, lin.registry(), allow, reals)


def write_ceilings(d, runs, allowed_unresolved=False):
    """A ceilings file that is fresh for d on runs (its identity computed now)."""
    _, trace = ve.ceiling_lineage(d, runs, True)
    rec = {**CEIL, "hash": ve.set_hash(d), "identity": ve.identity(d, runs),
           "allowed_unresolved": allowed_unresolved,
           "lineage": ve.ceiling_lineage_record(trace)}
    ve.ceilings_path(d, runs).parent.mkdir(parents=True, exist_ok=True)
    ve.ceilings_path(d, runs).write_text(json.dumps(rec))


LAB_SET = {**SET, "n": 4}  # the stub plays 4 trips per ordered pair


@pytest.fixture
def lab(tmp_path):
    """A host layout: REMOTE_ROOT/runs/who-leads with runs RUN_A (checkpoints at 2.5M, 5M, 7.5M,
    10M and model.zip, root s101), RUN_B and RUN_C (5M and model.zip, s102 and s103), the
    validation set's models (pa s11, pb s12, sx s5), the validation set file, fresh ceilings and a
    stub interpreter."""
    root = tmp_path / "root"
    runs = root / "runs" / "who-leads"
    for (run, steps), seed in zip((("RUN_A", (2_500_000, 5_000_000, 7_500_000, 10_000_000)),
                                   ("RUN_B", (5_000_000,)), ("RUN_C", (5_000_000,))),
                                  (101, 102, 103), strict=True):
        _run(runs, f"{run}/model.zip", seed)
        (runs / run / "checkpoints").mkdir(parents=True)
        (runs / run / "model.zip").write_bytes(b"final " + run.encode())
        for s in steps:
            (runs / run / "checkpoints" / f"model_{s}_steps.zip").write_bytes(f"{run} {s}".encode())
    for (name, rel), seed in zip({**LAB_SET["pool"], **LAB_SET["stranger"]}.items(), (11, 12, 5),
                                 strict=True):
        _run(runs, rel, seed)
        (runs / rel).write_bytes(name.encode())
    lin.lineage.cache_clear()
    val_set = tmp_path / "set.json"
    val_set.write_text(json.dumps(LAB_SET))
    write_ceilings(LAB_SET, runs)
    tmpdir = tmp_path / "tmpdir"  # where the wrapper puts its snapshot of the set
    tmpdir.mkdir()
    stub = tmp_path / "python"
    stub.write_text(STUB.format(python=sys.executable))
    stub.chmod(0o755)
    log = tmp_path / "log.jsonl"
    env = {**os.environ, "REMOTE_ROOT": str(root), "CODE": str(ROOT), "VENV_PY": str(stub),
           "VAL_SET": str(val_set), "STUB_LOG": str(log), "STUB_TESTS": str(ROOT / "tests"),
           "STUB_RUNS": str(runs), "TMPDIR": str(tmpdir)}
    for k in ("STEP", "FORCE", "ALLOW_UNRESOLVED", "STUB_REFUSE"):
        env.pop(k, None)
    return {"runs": runs, "env": env, "log": log, "tmp": tmp_path, "root": root, "tmpdir": tmpdir}


def run_script(lab, *ids, cores="0-1", **env):
    lab["log"].write_text("")
    p = subprocess.run(["bash", str(SCRIPT), cores, *ids], env={**lab["env"], **env},
                       capture_output=True, text=True, timeout=120)
    calls = [json.loads(line) for line in lab["log"].read_text().splitlines()]
    return p, calls


def suite_calls(calls):
    return [c for c in calls if c[0].endswith("val_suite.py")]


def played(calls):
    return [Path(c[2].split("=", 1)[1]).name for c in suite_calls(calls)]


def val_path(lab, run, d=LAB_SET):
    return lab["runs"] / run / f"val_{ve.set_hash(d)}.json"


def tag_path(lab, run, tag, d=LAB_SET):
    return lab["runs"] / run / "val" / ve.set_hash(d) / f"{tag}.json"


def val_json(lab, run, d=LAB_SET):
    return json.loads(val_path(lab, run, d).read_text())


def test_checkpoints_by_step_and_the_val_suite_argv(lab):
    p, calls = run_script(lab, "RUN_A")
    assert p.returncode == 0, p.stderr
    runs = lab["runs"]
    assert played(calls) == ["model_5000000_steps.zip", "model_10000000_steps.zip", "model.zip"]
    jobs = subprocess.run(["taskset", "-c", "0-1", "nproc"], capture_output=True, text=True,
                          env={**os.environ, "OMP_NUM_THREADS": ""}).stdout.strip()
    m = runs / "RUN_A" / "checkpoints" / "model_5000000_steps.zip"
    assert [str(ROOT / "scripts/tidycarry/val_suite.py"),
            str(tag_path(lab, "RUN_A", "model_5000000_steps")), f"x={m}",
            *ve.suite_args(LAB_SET, runs), f"--jobs={jobs}"] in calls
    # the ceilings are read, not measured, and val_<hash>.json is written from the selected tags
    assert any(c[1] == "ceilings" and "--force" not in c for c in calls)
    # every val_eval.py call reads one private copy of the set, taken at the start and removed at
    # the end, and every call that writes names the hash the wrapper computed from it
    helper = [c for c in calls if c[0].endswith("val_eval.py")]
    snap = {c[2] for c in helper}
    assert len(snap) == 1 and snap != {lab["env"]["VAL_SET"]}
    assert Path(*snap).parent == lab["tmpdir"] and list(lab["tmpdir"].iterdir()) == []
    h = ve.set_hash(LAB_SET)
    for c in helper:
        if c[1] in ("ceilings", "stamp", "build", "skipped"):
            assert c[c.index("--expect-hash") + 1] == h
    rec = val_json(lab, "RUN_A")
    assert [t["tag"] for t in rec["tags"]] == ["model_5000000_steps", "model_10000000_steps",
                                               "model"]
    # pa successes: 5M -> 2, 10M -> 1, final -> 1 per seat order; best is 5M
    assert rec["best"] == "model_5000000_steps" and rec["best_missing"] is None
    assert "RUN_A: 3 tags, best model_5000000_steps" in p.stdout
    assert p.stdout.rstrip().endswith(str(val_path(lab, "RUN_A")))  # the result file is named
    assert not (runs / "RUN_A" / "val.json").exists()
    # every tag file carries its identity: set, evaluator, and each model with its normalizer
    doc = json.loads(tag_path(lab, "RUN_A", "model_5000000_steps").read_text())
    ident = doc["identity"]
    assert ident == ve.identity(LAB_SET, runs, str(m))
    assert set(ident) == {"set", "evaluator", "models"}
    assert set(ident["models"]) == {"x", "pa", "pb", "sx"}
    assert ident["models"]["x"]["model"] == hashlib.sha256(m.read_bytes()).hexdigest()
    assert ident["models"]["x"]["normalizer"] is None  # no vecnormalize file in this layout
    cmd = runs / "RUN_A" / "cmd.txt"  # the runtime configuration cross_eval builds the seat from
    assert ident["models"]["x"]["config"] == hashlib.sha256(cmd.read_bytes()).hexdigest()
    assert all(v["config"] for v in ident["models"].values())


def test_step_env_chooses_other_checkpoints(lab):
    _, calls = run_script(lab, "RUN_A", STEP="2500000")
    assert sorted(played(calls)) == sorted([
        "model_2500000_steps.zip", "model_5000000_steps.zip", "model_7500000_steps.zip",
        "model_10000000_steps.zip", "model.zip"])
    for bad in ("0", "05000000", "5e6", "-5"):
        p, calls = run_script(lab, "RUN_A", STEP=bad)
        assert p.returncode == 2 and "STEP must be" in p.stderr and calls == []


def test_a_mark_takes_the_first_checkpoint_past_it(lab):
    """train_ppo saves on the first rollout past a mark: a 22-lane run writes model_5000006_steps,
    model_6000012_steps, ... and no exact multiple of 5M."""
    ck = lab["runs"] / "RUN_B" / "checkpoints"
    (ck / "model_5000000_steps.zip").unlink()
    for s in (1_000_002, 4_999_990, 5_000_006, 5_000_028, 6_000_012, 10_000_012, 10_600_000):
        (ck / f"model_{s}_steps.zip").write_bytes(f"RUN_B {s}".encode())
    p, calls = run_script(lab, "RUN_B")
    assert p.returncode == 0, p.stderr
    assert played(calls) == ["model_5000006_steps.zip", "model_10000012_steps.zip", "model.zip"]
    rec = val_json(lab, "RUN_B")
    assert [t["tag"] for t in rec["tags"]] == ["model_5000006_steps", "model_10000012_steps",
                                               "model"]


def test_padded_checkpoint_numbers_are_read_as_decimal(lab):
    ck = lab["runs"] / "RUN_C" / "checkpoints"
    (ck / "model_0008_steps.zip").write_bytes(b"padded")  # octal would refuse "08"
    p, calls = run_script(lab, "RUN_C", STEP="4")
    assert p.returncode == 0, p.stderr
    assert "model_0008_steps.zip" in played(calls)


def test_existing_tags_are_not_played_again_unless_forced(lab):
    run_script(lab, "RUN_A")
    p, calls = run_script(lab, "RUN_A")
    assert p.returncode == 0 and suite_calls(calls) == []
    assert p.stdout.count("already scored") == 3
    # a tag file made with another n is played again, the others are kept
    f = tag_path(lab, "RUN_A", "model_5000000_steps")
    doc = json.loads(f.read_text())
    f.write_text(json.dumps({**doc, "n": 99}))
    _, calls = run_script(lab, "RUN_A")
    assert played(calls) == ["model_5000000_steps.zip"]
    # FORCE replays every tag and measures the ceilings again
    _, calls = run_script(lab, "RUN_A", FORCE="1")
    assert len(suite_calls(calls)) == 3
    assert any(c[1] == "ceilings" and "--force" in c for c in calls)


def test_a_changed_checkpoint_is_played_again(lab):
    run_script(lab, "RUN_A")
    m = lab["runs"] / "RUN_A" / "checkpoints" / "model_10000000_steps.zip"
    m.write_bytes(b"retrained")
    _, calls = run_script(lab, "RUN_A")
    assert played(calls) == ["model_10000000_steps.zip"]
    # a changed normalizer counts too
    (m.parent / "vecnormalize_5000000_steps.pkl").write_bytes(b"norm")
    _, calls = run_script(lab, "RUN_A")
    assert played(calls) == ["model_5000000_steps.zip"]


def test_a_changed_pool_model_makes_every_tag_and_the_ceilings_stale(lab):
    run_script(lab, "RUN_A")
    (lab["runs"] / LAB_SET["pool"]["pa"]).write_bytes(b"another pa")
    p, calls = run_script(lab, "RUN_A")
    # the ceilings are stale: measured again (here by the real command, which cannot play the
    # stub models), so no run is played and RUN_A's result is replaced by a skip record
    assert p.returncode == 2 and "ceilings failed" in p.stderr and suite_calls(calls) == []
    assert val_json(lab, "RUN_A")["skipped"] == "ceilings failed"
    write_ceilings(LAB_SET, lab["runs"])
    _, calls = run_script(lab, "RUN_A")
    assert len(suite_calls(calls)) == 3


def _set_cfg(cmd, **change):
    cfg = json.loads(cmd.read_text().split("\n", 1)[1])
    cmd.write_text("train_ppo ...\n" + json.dumps({**cfg, **change}))


def test_a_changed_run_config_with_the_same_lineage_is_played_again(lab):
    """The monitor's probe: X warm-starts from RUN_B, so its Reader settings are not in its root;
    only X's cmd.txt changes (reader 5 / long 0 -> 0 / 5, the same input width). Every tag is
    stale, though the models, the normalizers and the lineage are unchanged."""
    runs = lab["runs"]
    cmd = runs / "RUN_A" / "cmd.txt"
    _set_cfg(cmd, init_from=str(runs / "RUN_B" / "model.zip"), reader=5, reader_long=0)
    lin.lineage.cache_clear()
    p, calls = run_script(lab, "RUN_A")
    assert p.returncode == 0 and len(suite_calls(calls)) == 3
    lineage = json.loads(tag_path(lab, "RUN_A", "model").read_text())["lineage"]
    p, calls = run_script(lab, "RUN_A")
    assert p.stdout.count("already scored") == 3 and suite_calls(calls) == []
    _set_cfg(cmd, reader=0, reader_long=5)
    lin.lineage.cache_clear()
    p, calls = run_script(lab, "RUN_A")
    assert p.returncode == 0 and "already scored" not in p.stdout
    assert len(suite_calls(calls)) == 3
    assert json.loads(tag_path(lab, "RUN_A", "model").read_text())["lineage"] == lineage


def test_a_changed_run_config_of_a_pool_robot_makes_the_ceilings_stale(lab):
    run_script(lab, "RUN_A")
    _set_cfg(lab["runs"] / "pa" / "cmd.txt" if (lab["runs"] / "pa" / "cmd.txt").exists()
             else ve.run_config(lab["runs"] / LAB_SET["pool"]["pa"]), guess_ahead=50)
    lin.lineage.cache_clear()
    p, calls = run_script(lab, "RUN_A")
    assert p.returncode == 2 and "ceilings failed" in p.stderr and suite_calls(calls) == []


def test_a_checkpoint_rewritten_before_build_fails_closed(lab):
    """The race: the wrapper verified (here: played) every selected tag, then a checkpoint is
    rewritten just before build. No best over the rest is written; the skip names the tag."""
    run_script(lab, "RUN_A")
    assert val_json(lab, "RUN_A")["best"] == "model_5000000_steps"
    m = lab["runs"] / "RUN_A" / "checkpoints" / "model_5000000_steps.zip"
    p, calls = run_script(lab, "RUN_A", STUB_TOUCH=str(m))
    assert p.returncode == 1 and p.stdout.count("already scored") == 3
    rec = val_json(lab, "RUN_A")
    assert rec["best"] is None and rec["tags"] == []
    assert "could not be built" in rec["skipped"] and "model_5000000_steps" in rec["skipped"]
    # the next call plays the rewritten checkpoint again and builds
    p, calls = run_script(lab, "RUN_A")
    assert p.returncode == 0 and played(calls) == ["model_5000000_steps.zip"]
    assert val_json(lab, "RUN_A")["best"]


def test_a_deleted_checkpoint_leaves_the_result_and_cannot_be_best(lab):
    run_script(lab, "RUN_A")
    assert val_json(lab, "RUN_A")["best"] == "model_5000000_steps"
    (lab["runs"] / "RUN_A" / "checkpoints" / "model_5000000_steps.zip").unlink()
    p, _ = run_script(lab, "RUN_A")
    assert p.returncode == 0
    rec = val_json(lab, "RUN_A")
    assert [t["tag"] for t in rec["tags"]] == ["model_10000000_steps", "model"]
    assert rec["best"] == "model"  # tie at 1 with 10M: the final model counts as the latest
    assert tag_path(lab, "RUN_A", "model_5000000_steps").exists()  # kept, unused
    # build itself refuses a selection with a tag whose model is gone, naming it
    with pytest.raises(SystemExit, match="missing or stale.*model_5000000_steps"):
        ve.build(LAB_SET, lab["runs"], "RUN_A", ["model_5000000_steps", "model"], False)


def test_old_tags_outside_the_selection_are_not_in_the_result(lab):
    run_script(lab, "RUN_A", STEP="2500000")
    assert len(val_json(lab, "RUN_A")["tags"]) == 5
    _, calls = run_script(lab, "RUN_A")
    assert suite_calls(calls) == []
    assert [t["tag"] for t in val_json(lab, "RUN_A")["tags"]] == [
        "model_5000000_steps", "model_10000000_steps", "model"]


def test_a_refused_run_is_skipped_and_the_others_go_on(lab):
    p, calls = run_script(lab, "RUN_A", "RUN_B", "RUN_C", "RUN_NONE", STUB_REFUSE="RUN_B")
    assert p.returncode == 1
    assert "RUN_B model_5000000_steps: val_suite refused" in p.stderr
    assert "RUN_NONE: no run folder" in p.stderr
    assert "skipped: RUN_B RUN_NONE" in p.stderr
    assert val_json(lab, "RUN_A")["best"] and val_json(lab, "RUN_C")["best"]
    rec = val_json(lab, "RUN_B")
    assert rec["best"] is None and rec["tags"] == [] and "val_suite refused" in rec["skipped"]
    assert not (lab["runs"] / "RUN_NONE").exists()
    # RUN_B stops at its first refusal: its final model is not tried
    assert len([c for c in suite_calls(calls) if "/RUN_B/" in c[2]]) == 1


@pytest.mark.parametrize("bad", ["../outside", "a/b", "..", ".hidden", "-x", "RUN_A/.."])
def test_a_run_id_that_is_not_a_folder_name_is_refused_before_any_write(lab, bad):
    (lab["root"] / "runs" / "outside").mkdir()
    (lab["root"] / "runs" / "outside" / "cmd.txt").write_text("x\n{}")
    (lab["root"] / "runs" / "outside" / "model.zip").write_bytes(b"m")
    p, calls = run_script(lab, bad, "RUN_C")
    assert p.returncode == 1 and f"{bad}: not a run folder name; skipped" in p.stderr
    assert sorted(p.name for p in (lab["root"] / "runs" / "outside").iterdir()) == [
        "cmd.txt", "model.zip"]
    assert [c[2] for c in suite_calls(calls) if "outside" in c[2]] == []
    assert val_path(lab, "RUN_C").exists()


def test_a_run_with_no_selected_model_is_skipped(lab):
    run = lab["runs"] / "RUN_E"
    (run / "checkpoints").mkdir(parents=True)
    (run / "cmd.txt").write_text("x\n{}")
    (run / "checkpoints" / "model_7500000_steps.zip").write_bytes(b"m")
    p, calls = run_script(lab, "RUN_E", "RUN_C")
    assert p.returncode == 1 and "RUN_E: no checkpoint at a mark of 5000000" in p.stderr
    rec = val_json(lab, "RUN_E")
    assert rec["best"] is None and "no checkpoint" in rec["skipped"] and rec["tags"] == []
    assert val_path(lab, "RUN_C").exists()


def test_a_run_held_by_another_call_is_skipped(lab):
    lock = lab["runs"] / "RUN_A" / "val" / ve.set_hash(LAB_SET) / ".lock"
    lock.parent.mkdir(parents=True)
    with open(lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p, calls = run_script(lab, "RUN_A", "RUN_C")
    assert p.returncode == 1 and "RUN_A: locked by another val_eval call" in p.stderr
    assert [c for c in suite_calls(calls) if "/RUN_A/" in c[2]] == []
    assert not val_path(lab, "RUN_A").exists()  # not this call's: left as it is
    assert val_path(lab, "RUN_C").exists()


def test_allow_unresolved_is_passed_on_and_not_reused_without_it(lab):
    cmd = lab["runs"] / "RUN_C" / "cmd.txt"
    traced = cmd.read_text()
    cfg = json.loads(traced.split("\n", 1)[1])
    cfg["init_from"] = "/host-b/x/runs/who-leads/GONE/model.zip"  # RUN_C cannot be traced
    cmd.write_text("train_ppo ...\n" + json.dumps(cfg))
    write_ceilings(LAB_SET, lab["runs"], allowed_unresolved=True)
    p, calls = run_script(lab, "RUN_C", ALLOW_UNRESOLVED="1")
    assert p.returncode == 0, p.stderr
    assert all(c[-1] == "--allow-unresolved" for c in suite_calls(calls))
    assert any(c[1] == "ceilings" and c[-1] == "--allow-unresolved" for c in calls)
    rec = val_json(lab, "RUN_C")
    assert len(rec["tags"]) == 2 and all(t["allowed_unresolved"] for t in rec["tags"])
    assert rec["best"] is None and "no verified tag" in rec["best_missing"]
    # a call without the override neither reuses those ceilings nor those tags
    p, calls = run_script(lab, "RUN_C")
    assert p.returncode == 2 and "ceilings failed" in p.stderr
    assert val_json(lab, "RUN_C")["skipped"] == "ceilings failed"
    write_ceilings(LAB_SET, lab["runs"])
    p, calls = run_script(lab, "RUN_C")  # played again, and refused: it cannot be traced
    assert p.returncode == 1 and "cannot be traced" in p.stderr and len(suite_calls(calls)) == 1
    assert val_json(lab, "RUN_C")["best"] is None
    cmd.write_text(traced)  # traced again: played without the override
    p, calls = run_script(lab, "RUN_C")
    assert p.returncode == 0 and len(suite_calls(calls)) == 2
    assert all("--allow-unresolved" not in c for c in suite_calls(calls))
    assert val_json(lab, "RUN_C")["best"] == "model_5000000_steps"


def test_bad_val_set_stops_before_any_run(lab):
    bad = lab["tmp"] / "bad.json"
    bad.write_text(json.dumps({**LAB_SET, "n": 0}))
    p, calls = run_script(lab, "RUN_A", VAL_SET=str(bad))
    assert p.returncode == 2 and suite_calls(calls) == []


def _no_model(lab):
    run = lab["runs"] / "RUN_C"
    (run / "model.zip").unlink()
    (run / "checkpoints" / "model_5000000_steps.zip").unlink()
    return {}


def _ceilings_stale(lab):
    (lab["runs"] / LAB_SET["pool"]["pa"]).write_bytes(b"another pa")
    return {}


@pytest.mark.parametrize("make, env, code, reason", [
    (_no_model, {}, 1, "no checkpoint at a mark of 5000000 and no model.zip"),
    (lambda lab: {"STUB_REFUSE": "RUN_C"}, {"FORCE": "1"}, 1,
     "not scored: val_suite refused or failed"),
    (lambda lab: {"STUB_FAIL_BUILD": "1"}, {}, 1, "could not be built"),
    (_ceilings_stale, {}, 2, "ceilings failed"),
])
def test_every_skip_replaces_an_earlier_result_of_the_run(lab, make, env, code, reason):
    p, _ = run_script(lab, "RUN_C")
    assert p.returncode == 0 and val_json(lab, "RUN_C")["best"] == "model_5000000_steps"
    p, _ = run_script(lab, "RUN_C", **make(lab), **env)
    assert p.returncode == code and "RUN_C: " in p.stderr and "skipped" in p.stderr
    rec = val_json(lab, "RUN_C")
    assert rec["best"] is None and rec["tags"] == [] and reason in rec["skipped"]
    assert rec["best_missing"] == f"skipped: {rec['skipped']}"
    assert rec["hash"] == ve.set_hash(LAB_SET) and rec["run"] == "RUN_C"
    assert str(val_path(lab, "RUN_C")) in p.stdout  # the record's path is printed


def test_a_lineage_changed_since_scoring_is_not_already_scored(lab):
    """The monitor's probe: X's cmd.txt is edited so that X practised with the stranger's run.
    Nothing hashed changed, but the tags are stale; val_suite then refuses the run."""
    p, _ = run_script(lab, "RUN_C")
    assert p.returncode == 0 and val_json(lab, "RUN_C")["best"]
    cmd = lab["runs"] / "RUN_C" / "cmd.txt"
    cfg = json.loads(cmd.read_text().split("\n", 1)[1])
    cfg["pool"] = f"sx={lab['runs'] / LAB_SET['stranger']['sx']}"
    cmd.write_text("train_ppo ...\n" + json.dumps(cfg))
    p, calls = run_script(lab, "RUN_C")
    assert "already scored" not in p.stdout
    assert p.returncode == 1 and "not a stranger to x" in p.stderr
    assert len(suite_calls(calls)) == 1  # played (and refused) instead of reused
    rec = val_json(lab, "RUN_C")
    assert rec["best"] is None and "val_suite refused" in rec["skipped"]
    # build itself refuses the stale tags too, whatever the shell does
    lin.lineage.cache_clear()
    with pytest.raises(SystemExit, match="model_5000000_steps, model$"):
        ve.build(LAB_SET, lab["runs"], "RUN_C", ["model_5000000_steps", "model"], False)


def test_a_changed_lineage_of_a_pool_robot_makes_the_ceilings_stale(lab):
    assert ve.ceilings_fresh(json.loads(ve.ceilings_path(LAB_SET, lab["runs"]).read_text()),
                             LAB_SET, lab["runs"], False)
    run = lab["runs"] / "PB"
    cfg = json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])
    cmd = run / "cmd.txt"
    cmd.write_text("train_ppo ...\n" + json.dumps({**cfg, "seed": 13}))  # another root
    lin.lineage.cache_clear()
    assert not ve.ceilings_fresh(json.loads(ve.ceilings_path(LAB_SET, lab["runs"]).read_text()),
                                 LAB_SET, lab["runs"], False)
    p, calls = run_script(lab, "RUN_C")
    assert p.returncode == 2 and "ceilings failed" in p.stderr and suite_calls(calls) == []


@pytest.mark.parametrize("where", ["run", "val", "set", "lock", "result"])
def test_a_symlink_in_the_run_is_skipped_before_any_write(lab, where):
    runs, h = lab["runs"], ve.set_hash(LAB_SET)
    target = lab["tmp"] / "elsewhere"
    target.mkdir()
    run_id = "RUN_C"
    if where == "run":
        run_id = "RUN_L"
        (runs / run_id).symlink_to(runs / "RUN_C")
        target = runs / "RUN_C"
    elif where == "val":
        (runs / "RUN_C" / "val").symlink_to(target)
    elif where == "set":
        (runs / "RUN_C" / "val").mkdir()
        (runs / "RUN_C" / "val" / h).symlink_to(target)
    elif where == "lock":
        (runs / "RUN_C" / "val" / h).mkdir(parents=True)
        (runs / "RUN_C" / "val" / h / ".lock").symlink_to(target / "lock")
    else:
        (runs / "RUN_C" / f"val_{h}.json").symlink_to(target / "result.json")
    before = sorted(str(q.relative_to(target)) for q in target.rglob("*"))
    p, calls = run_script(lab, run_id, "RUN_B")
    assert p.returncode == 1 and f"{run_id}: the run folder or one of its validation paths is a " \
        "symlink; skipped" in p.stderr
    assert sorted(str(q.relative_to(target)) for q in target.rglob("*")) == before
    assert [c for c in suite_calls(calls) if "/RUN_C/" in c[2] or "/RUN_L/" in c[2]] == []
    assert val_json(lab, "RUN_B")["best"]
    # build and skipped refuse it too
    with pytest.raises(SystemExit, match="symlink"):
        ve.main(["skipped", lab["env"]["VAL_SET"], str(runs), "--expect-hash",
                 ve.set_hash(LAB_SET), run_id, "why"])


def test_two_validation_sets_on_one_run_keep_their_own_results(lab):
    other = {**LAB_SET, "kind": "T4"}
    f2 = lab["tmp"] / "set2.json"
    f2.write_text(json.dumps(other))
    write_ceilings(other, lab["runs"])
    p, calls = run_script(lab, "RUN_C")
    assert p.returncode == 0 and len(suite_calls(calls)) == 2
    first = val_path(lab, "RUN_C").read_text()
    p, calls = run_script(lab, "RUN_C", VAL_SET=str(f2))
    assert p.returncode == 0, p.stderr
    assert len(suite_calls(calls)) == 2 and "already scored" not in p.stdout  # nothing replayed
    assert all(c[1].startswith(str(lab["runs"] / "RUN_C" / "val" / ve.set_hash(other)))
               for c in suite_calls(calls))
    assert str(val_path(lab, "RUN_C", other)) in p.stdout
    assert val_path(lab, "RUN_C").read_text() == first  # the first set's result is untouched
    assert val_json(lab, "RUN_C", other)["hash"] == ve.set_hash(other)
    # each set reuses its own tags only
    for f, d in ((lab["env"]["VAL_SET"], LAB_SET), (str(f2), other)):
        p, calls = run_script(lab, "RUN_C", VAL_SET=f)
        assert p.returncode == 0 and suite_calls(calls) == []
        assert p.stdout.count("already scored") == 2
        assert val_json(lab, "RUN_C", d)["best"] == "model_5000000_steps"
    # a skip under one set leaves the other set's result alone
    run_script(lab, "RUN_C", VAL_SET=str(f2), STUB_REFUSE="RUN_C", FORCE="1")
    assert val_json(lab, "RUN_C", other)["best"] is None
    assert val_path(lab, "RUN_C").read_text() == first


@pytest.mark.parametrize("edit", ["given", "snapshot"])
def test_a_val_set_edited_during_a_call_writes_no_other_sets_result(lab, edit):
    """The reviewer's race: set B (n 5) has a result for RUN_C and another call holds its lock;
    a call under set A (n 4) gets a set file edited into set B just before build. Edited is the
    file the wrapper was given: the call keeps to its snapshot of A and writes A's result. Edited
    is the snapshot itself: build and the skip record refuse a set whose hash is not the one the
    wrapper computed, and the call reports it. Either way set B's result stays byte for byte."""
    runs = lab["runs"]
    b = {**LAB_SET, "n": 5}
    fb = lab["tmp"] / "set_b.json"
    fb.write_text(json.dumps(b))
    write_ceilings(b, runs)
    p, _ = run_script(lab, "RUN_C", VAL_SET=str(fb))
    assert p.returncode == 0 and val_json(lab, "RUN_C", b)["best"] == "model_5000000_steps"
    folder_b = tag_path(lab, "RUN_C", "model", b).parent
    for f in folder_b.glob("*.json"):
        f.unlink()  # a build under B would now fail, and its skip record replace B's result
    prior = val_path(lab, "RUN_C", b).read_bytes()
    env = {"STUB_EDIT_SET": json.dumps(b), **({"STUB_EDIT_SNAPSHOT": "1"}
                                              if edit == "snapshot" else {})}
    with open(folder_b / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # B is another call's
        p, calls = run_script(lab, "RUN_C", **env)
    assert val_path(lab, "RUN_C", b).read_bytes() == prior
    assert list(folder_b.iterdir()) == [folder_b / ".lock"]
    assert list(lab["tmpdir"].iterdir()) == []  # the snapshot is removed
    if edit == "given":
        assert json.loads(Path(lab["env"]["VAL_SET"]).read_text())["n"] == 5  # it was edited
        assert p.returncode == 0, p.stderr
        rec = val_json(lab, "RUN_C")
        assert rec["hash"] == ve.set_hash(LAB_SET) and rec["val_set"]["n"] == 4
        assert rec["best"] == "model_5000000_steps"
    else:
        assert p.returncode == 1 and "skipped: RUN_C" in p.stderr
        assert f"not the expected {ve.set_hash(LAB_SET)}" in p.stderr
        assert "the skip record could not be written" in p.stderr
        assert not val_path(lab, "RUN_C").exists()


def _tree(root: Path) -> dict:
    return {str(q.relative_to(root)): q.read_bytes() for q in root.rglob("*") if q.is_file()}


def test_every_writer_refuses_a_set_whose_hash_is_not_the_expected_one(lab):
    runs, f = lab["runs"], lab["env"]["VAL_SET"]
    p, _ = run_script(lab, "RUN_C")
    assert p.returncode == 0
    m = runs / "RUN_C" / "model.zip"
    out = tag_path(lab, "RUN_C", "model")
    ident = json.dumps(ve.identity(LAB_SET, runs, str(m)))
    writers = {"ceilings": ["--force"], "stamp": [str(m), str(out), ident],
               "build": ["RUN_C", "model_5000000_steps", "model"], "skipped": ["RUN_C", "why"]}
    before = _tree(runs)
    wrong = ve.set_hash({**LAB_SET, "n": 5})
    for cmd, rest in writers.items():
        with pytest.raises(SystemExit, match=f"has hash {ve.set_hash(LAB_SET)}, not the "
                                             f"expected {wrong}"):
            ve.main([cmd, f, str(runs), "--expect-hash", wrong, *rest])
        assert _tree(runs) == before, cmd
        with pytest.raises(SystemExit) as e:  # the hash is required
            ve.main([cmd, f, str(runs), *rest])
        assert e.value.code == 2 and _tree(runs) == before, cmd
    # with the right hash they write as before
    ve.main(["skipped", f, str(runs), "--expect-hash", ve.set_hash(LAB_SET), "RUN_C", "why"])
    assert val_json(lab, "RUN_C")["skipped"] == "why"


def test_stamp_drops_a_result_whose_model_changed_while_it_was_played(lab):
    runs = lab["runs"]
    m = runs / "RUN_C" / "model.zip"
    before = ve.identity(LAB_SET, runs, str(m))
    out = lab["tmp"] / "tag.json"
    out.write_text(json.dumps({"partners": []}))
    with open(m, "ab") as f:
        f.write(b"\0")
    p = subprocess.run([sys.executable, str(ROOT / "scripts/tidycarry/val_eval.py"), "stamp",
                        lab["env"]["VAL_SET"], str(runs), "--expect-hash", ve.set_hash(LAB_SET),
                        str(m), str(out), json.dumps(before)],
                       capture_output=True, text=True)
    assert p.returncode == 1 and "changed while it was played" in p.stderr
    assert not out.exists()
    # unchanged: the identity is written in
    out.write_text(json.dumps({"partners": []}))
    before = ve.identity(LAB_SET, runs, str(m))
    ve.stamp(LAB_SET, runs, out, str(m), before)
    assert json.loads(out.read_text())["identity"] == before


def test_script_syntax_and_shellcheck():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    sc = shutil.which("shellcheck")
    if sc is None:
        pytest.skip("shellcheck is not installed")
    p = subprocess.run([sc, str(SCRIPT)], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout


# --- measuring the ceilings, with cross_eval stubbed --------------------------------------------


def _run(runs: Path, rel: str, seed: int) -> None:
    m = runs / rel
    run = vs.model_run(Path(rel))
    (runs / run).mkdir(parents=True, exist_ok=True)
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_bytes(b"")
    cfg = {"output_dir": str(runs / run), "seed": seed, "net": "256,256", "reader": 0,
           "init_from": "", "pool": ""}
    (runs / run / "cmd.txt").write_text("train_ppo ...\n" + json.dumps(cfg))


@pytest.fixture
def host(tmp_path, monkeypatch):
    """runs/who-leads with the validation set's models (pa s11, pb s12, sx s5) and cross_eval
    replaced by a recorder that writes hand-made results."""
    runs = tmp_path / "runs" / "who-leads"
    for rel, seed in zip([*SET["pool"].values(), *SET["stranger"].values()], (11, 12, 5),
                         strict=True):
        _run(runs, rel, seed)
    (runs / "_val").mkdir()
    calls = []

    def fake(cmd, check):
        calls.append(cmd)
        rest = cmd[cmd.index("--") + 1:]
        names = [x.split("=", 1)[0] for x in rest[1:]]
        pairs = [(a, b, 1) for a in names for b in names]
        Path(rest[0]).write_text(json.dumps(result(pairs, n=SET["n"])))

    monkeypatch.setattr(ve.subprocess, "run", fake)
    lin.lineage.cache_clear()
    yield {"runs": runs, "calls": calls}
    lin.lineage.cache_clear()


def test_ceilings_are_measured_through_the_guarded_path(host):
    rec = ve.measure_ceilings(SET, host["runs"], 3, False)
    focus = [next(x for x in c if x.startswith("--focus=")) for c in host["calls"]]
    assert focus == ["--focus=pa", "--focus=pb", "--focus=sx", "--focus=firm"]
    for c in host["calls"]:
        assert f"--key={vs.SELECT_KEY}" in c and "--n=2" in c and "--jobs=3" in c
        assert c[c.index("--") + 1].endswith(".json")
    assert host["calls"][-1][-2:] == ["firm=script:firm", "easy=script:easy"]
    last = host["calls"][-1]
    assert "--scripted-pairs" in last and last.index("--scripted-pairs") < last.index("--")
    assert all("--scripted-pairs" not in c for c in host["calls"][:-1])
    assert rec["identity"] == ve.identity(SET, host["runs"])
    assert "independent" in rec["scripted_personalities"]
    assert host["calls"][0][-1] == f"pa={host['runs'] / SET['pool']['pa']}"
    assert rec["robots"]["pa"] == {"success": 1, "trips": 2, "rate": 0.5}
    assert rec["scripted"] == {"pair": ["firm", "easy"], "success": 2, "trips": 4, "rate": 0.5}
    assert rec["hash"] == ve.set_hash(SET) and rec["lineage"]["sx"]["root"] == "s5"
    assert rec["allowed_unresolved"] is False and set(rec["cross_eval"]) == {"pa", "pb", "sx",
                                                                              "scripted"}


def test_ceilings_refuse_a_test_root_before_any_trip(host):
    _run(host["runs"], "T6/model.zip", 6)
    bad = {**SET, "pool": {**SET["pool"], "pt": "T6/model.zip"}}
    with pytest.raises(SystemExit, match="pool robot pt: root s6 is a TEST root"):
        ve.measure_ceilings(bad, host["runs"], 1, True)
    bad = {**SET, "stranger": {"st": "T6/model.zip"}}
    with pytest.raises(SystemExit, match="^stranger st: root s6 is a TEST root"):
        ve.measure_ceilings(bad, host["runs"], 1, True)
    assert host["calls"] == []


EXPECT = ["--expect-hash", ve.set_hash(SET)]  # what the wrapper passes to every writer


def test_ceilings_command_reuses_the_file(host, tmp_path, capsys):
    f = tmp_path / "set.json"
    f.write_text(json.dumps(SET))
    assert ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT]) == 0
    assert "measured" in capsys.readouterr().out and len(host["calls"]) == 4
    assert ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT]) == 0
    assert "reused" in capsys.readouterr().out and len(host["calls"]) == 4
    assert json.loads(ve.ceilings_path(SET, host["runs"]).read_text())["hash"] == ve.set_hash(SET)


def test_ceilings_force_measures_again(host, tmp_path, capsys):
    f = tmp_path / "set.json"
    f.write_text(json.dumps(SET))
    ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT])
    ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT, "--force"])
    assert "measured" in capsys.readouterr().out.splitlines()[-1] and len(host["calls"]) == 8


def test_ceilings_are_measured_again_when_a_model_changes(host, tmp_path, capsys):
    f = tmp_path / "set.json"
    f.write_text(json.dumps(SET))
    ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT])
    (host["runs"] / SET["stranger"]["sx"]).write_bytes(b"retrained")
    ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT])
    assert "measured" in capsys.readouterr().out.splitlines()[-1] and len(host["calls"]) == 8


def test_unresolved_ceilings_are_not_reused_by_a_strict_call(host, tmp_path, capsys):
    f = tmp_path / "set.json"
    f.write_text(json.dumps(SET))
    ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT, "--allow-unresolved"])
    c = ve.ceilings_path(SET, host["runs"])
    c.write_text(json.dumps({**json.loads(c.read_text()), "allowed_unresolved": True}))
    ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT, "--allow-unresolved"])
    assert "reused" in capsys.readouterr().out.splitlines()[-1] and len(host["calls"]) == 4
    ve.main(["ceilings", str(f), str(host["runs"]), *EXPECT])  # strict: measured again
    assert "measured" in capsys.readouterr().out.splitlines()[-1] and len(host["calls"]) == 8
    assert json.loads(c.read_text())["allowed_unresolved"] is False


def test_strict_ceilings_refuse_an_unresolved_model(host, tmp_path):
    run = host["runs"] / "PB"
    cfg = json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])
    cfg["init_from"] = "/host-b/x/runs/who-leads/GONE/model.zip"
    (run / "cmd.txt").write_text("train_ppo ...\n" + json.dumps(cfg))
    lin.lineage.cache_clear()
    with pytest.raises(SystemExit, match="cannot be traced"):
        ve.measure_ceilings(SET, host["runs"], 1, False)
    assert host["calls"] == []
    rec = ve.measure_ceilings(SET, host["runs"], 1, True)
    assert rec["allowed_unresolved"] is True


# --- identity and the unresolved rule, pure -----------------------------------------------------


def test_evaluator_hash_follows_code_strangers_json_and_the_lineage_index(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    a = repo / "scripts" / "tidycarry"
    b = repo / "src" / "who_leads" / "envs" / "tidycarry"
    reg = repo / "docs" / "unified-env" / "strangers.json"
    for d in (a, b, reg.parent):
        d.mkdir(parents=True)
    (a / "x.py").write_text("x = 1\n")
    (b / "y.py").write_text("y = 1\n")
    (a / "notes.txt").write_text("not code")
    reg.write_text("{}")
    index = reg.with_name("lineage_index.json")
    index.write_text("{}")
    monkeypatch.setattr(ve, "REPO", repo)
    monkeypatch.setattr(ve, "EVALUATOR", (a, b))
    monkeypatch.setattr(ve.lin, "REGISTRY", reg)
    monkeypatch.setattr(ve.lin, "INDEX", index)
    h = ve.evaluator_hash()
    (a / "notes.txt").write_text("changed, not code")
    assert ve.evaluator_hash() == h
    for f, text in ((a / "x.py", "x = 2\n"), (b / "y.py", "y = 2\n"), (reg, '{"a": 1}'),
                    (index, '{"R": {"root": "s1", "met": ["s1"]}}'), (b / "sub" / "z.py", "")):
        f.parent.mkdir(exist_ok=True)
        old = f.read_text() if f.exists() else None
        f.write_text(text)
        assert ve.evaluator_hash() != h
        f.write_text(old) if old is not None else f.unlink()
        assert ve.evaluator_hash() == h


def test_run_config_is_the_cmd_txt_cross_eval_loads(tmp_path):
    assert ve.run_config(tmp_path / "R" / "model.zip") == tmp_path / "R" / "cmd.txt"
    ck = tmp_path / "R" / "checkpoints" / "model_5_steps.zip"
    assert ve.run_config(ck) == tmp_path / "R" / "cmd.txt"


def test_normalizer_is_the_one_cross_eval_loads(tmp_path):
    assert ve.normalizer(tmp_path / "R" / "model.zip") == tmp_path / "R" / "vecnormalize.pkl"
    ck = tmp_path / "R" / "checkpoints" / "model_5_steps.zip"
    assert ve.normalizer(ck) == ck.parent / "vecnormalize_5_steps.pkl"


def test_tag_fresh_needs_the_same_identity_and_respects_the_override(host):
    runs = host["runs"]
    _run(runs, "R/model.zip", 7)
    m = runs / "R" / "model.zip"
    m.write_bytes(b"m")
    ident = ve.identity(SET, runs, str(m))
    trace = suite_lineage(SET, runs, str(m))
    doc = {**suite_doc(BASE, n=2, model=str(m), runs=runs), "identity": ident, "lineage": trace}
    assert ve.tag_fresh(doc, SET, runs, str(m), False)
    assert not ve.tag_fresh(doc, SET, runs, str(m), False, {**ident, "evaluator": "other"})
    assert not ve.tag_fresh({**doc, "identity": None}, SET, runs, str(m), False)
    unresolved = {**doc, "lineage": {**trace, "allowed_unresolved": True}}
    assert not ve.tag_fresh(unresolved, SET, runs, str(m), False)
    assert ve.tag_fresh(unresolved, SET, runs, str(m), True)
    # a lineage record other than the one the check finds now is stale, field by field
    for k, v in (("roots", {**trace["roots"], "x": "s8"}), ("relations", {"sx": "met"}),
                 ("unresolved", ["pb"]), ("test_roots_met", ["s6"])):
        assert not ve.tag_fresh({**doc, "lineage": {**trace, k: v}}, SET, runs, str(m), True)
    m.write_bytes(b"changed")
    assert not ve.tag_fresh(doc, SET, runs, str(m), False)
    m.unlink()
    assert not ve.tag_fresh(doc, SET, runs, str(m), True)


def test_an_unresolved_tag_is_listed_but_never_best():
    high = suite_doc(BASE)
    low = suite_doc({**BASE, "pa": (0, 0)})
    unresolved = {**high, "lineage": {"allowed_unresolved": True}}
    # the unresolved tag has the highest summary and ties the final model: still not best
    docs = {"model_5000000_steps": low, "model_10000000_steps": unresolved, "model": high}
    rec = ve.val_record("R", SET, CEIL, docs)
    assert rec["best"] == "model" and rec["best_missing"] is None
    docs = {"model_5000000_steps": low, "model_10000000_steps": unresolved}
    rec = ve.val_record("R", SET, CEIL, docs)
    assert rec["best"] == "model_5000000_steps"
    tags = {t["tag"]: t for t in rec["tags"]}
    assert tags["model_10000000_steps"]["allowed_unresolved"] is True
    rec = ve.val_record("R", SET, CEIL, {"model": unresolved})
    assert rec["best"] is None and "no verified tag" in rec["best_missing"]
    assert ve.val_record("R", SET, CEIL, {})["best_missing"] == "no tags"
