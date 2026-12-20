"""val_suite.py: the validation-suite summary number, its refusals, and one tiny run against
cross_eval (AUDIT-SPEC E2)."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import cross_eval as ce  # noqa: E402
import lineage as lin  # noqa: E402
import train_ppo as tp  # noqa: E402
import val_suite as vs  # noqa: E402

PH = ("launch", "pass", "settle")

# --- the summary, on hand-made cross_eval results --------------------------------------------


def pair(a, b, success, n=4, relation="strangers", phases=None):
    phases = phases or {"launch": n - success, "pass": 0, "settle": 0}
    return {"a": a, "b": b, "n": n, "success": success, "relation": relation, "phases": phases}


def result(pairs, n=4, key=tp.SELECT_KEY, scene_set="picking"):
    return {"meta": {"n": n}, "pairs": pairs, "key": key, "scene_set": scene_set, "trips": []}


def suite(succ: dict, n=4, skip=()):
    """A result for robot X with every partner; succ[name] = (X first, X second) successes."""
    groups = {"X": "self", "X-mirror": "mirror", "easy": "scripted", "firm": "scripted",
              "mild": "scripted", "changer": "scripted", "wrong": "wrong",
              "p1": "pool", "p2": "pool", "p3": "pool", "s1": "stranger"}
    pairs = [pair("X", "X", succ["X"][0], n, "same root")]
    for name in groups:
        if name != "X":
            pairs += [pair("X", name, succ[name][0], n), pair(name, "X", succ[name][1], n)]
    pairs = [p for p in pairs if (p["a"], p["b"]) not in skip]
    return result(pairs, n), groups


def run_summary(succ):
    r, g = suite(succ)
    return vs.summarize(r, "X", g)


BASE = {"X": (4, 4), "X-mirror": (2, 2), "easy": (4, 4), "firm": (2, 2), "mild": (0, 0),
        "changer": (2, 2), "wrong": (0, 0), "p1": (4, 4), "p2": (0, 0), "p3": (1, 1),
        "s1": (3, 1)}


def test_summary_is_the_mean_of_four_group_means():
    r, g = suite(BASE)
    s = vs.summarize(r, "X", g)
    # mirror 4/8; scripted mean(8/8, 4/8, 0/8, 4/8) = 0.5; pool mean(8/8, 0/8, 2/8); stranger 4/8
    assert s["groups"]["mirror"]["rate"] == 0.5
    assert s["groups"]["scripted"]["rate"] == 0.5
    assert s["groups"]["pool"]["rate"] == pytest.approx((1 + 0 + 0.25) / 3)
    assert s["groups"]["stranger"]["rate"] == 0.5
    assert s["summary"] == pytest.approx((0.5 + 0.5 + 1.25 / 3 + 0.5) / 4)


def test_unequal_partner_counts_weigh_each_group_the_same():
    # pool has 3 partners, stranger 2: each group is one quarter of the summary all the same
    r, g = suite(BASE)
    r["pairs"] += [pair("X", "s2", 0, 4), pair("s2", "X", 0, 4)]
    s = vs.summarize(r, "X", {**g, "s2": "stranger"})
    assert s["groups"]["stranger"] == {"rate": (0.5 + 0.0) / 2, "partners": 2}
    assert s["groups"]["pool"]["partners"] == 3
    assert s["groups"]["scripted"]["partners"] == 4
    assert s["summary"] == pytest.approx((0.5 + 0.5 + 1.25 / 3 + 0.25) / 4)


def test_group_with_zero_successes():
    r, g = suite({**BASE, "p1": (0, 0), "p3": (0, 0)})
    s = vs.summarize(r, "X", g)
    assert s["groups"]["pool"]["rate"] == 0.0
    assert s["summary"] == pytest.approx((0.5 + 0.5 + 0.0 + 0.5) / 4)


def test_wrong_and_self_do_not_move_the_summary():
    low = run_summary({**BASE, "X": (0, 0), "wrong": (0, 0)})
    high = run_summary({**BASE, "X": (4, 4), "wrong": (4, 4)})
    assert low["summary"] == high["summary"]
    assert (low["groups"]["self"]["rate"], high["groups"]["self"]["rate"]) == (0.0, 1.0)
    assert (low["groups"]["wrong"]["rate"], high["groups"]["wrong"]["rate"]) == (0.0, 1.0)


def test_both_seat_orders_are_counted():
    s = run_summary(BASE)
    s1 = next(p for p in s["partners"] if p["name"] == "s1")
    assert (s1["trips"], s1["success"], s1["rate"]) == (8, 4, 0.5)
    assert [(o["a"], o["b"], o["success"], o["trips"]) for o in s1["orders"]] == \
        [("X", "s1", 3, 4), ("s1", "X", 1, 4)]
    assert s1["phases"] == {"launch": 4, "pass": 0, "settle": 0}
    me = next(p for p in s["partners"] if p["name"] == "X")
    assert me["trips"] == 4 and len(me["orders"]) == 1  # self: the one pair X + X
    assert me["relation"] == "same root"
    # moving successes from one seat order to the other leaves the partner's rate alone
    s_swapped = run_summary({**BASE, "s1": (1, 3)})
    assert s_swapped["summary"] == s["summary"]


@pytest.mark.parametrize("gone", [("X", "s1"), ("s1", "X"), ("X", "X"), ("wrong", "X")])
def test_missing_pair_is_refused(gone):
    r, g = suite(BASE, skip={gone})
    with pytest.raises(ValueError, match="missing"):
        vs.summarize(r, "X", g)


def test_short_pair_empty_group_and_wrong_scenes_are_refused():
    r, g = suite(BASE)
    r["pairs"][3]["n"] = 3
    with pytest.raises(ValueError, match="other than n=4"):
        vs.summarize(r, "X", g)
    r, g = suite(BASE)
    with pytest.raises(ValueError, match=r"without partners: \['stranger'\]"):
        vs.summarize(r, "X", {k: v for k, v in g.items() if v != "stranger"})
    r, g = suite(BASE)
    r.update(key=tp.EVAL_KEY, scene_set="test")
    with pytest.raises(ValueError, match="validation scenes"):
        vs.summarize(r, "X", g)


def test_partner_groups_of_the_command():
    specs, groups = vs.partner_specs("X", "x.zip", {"p": "p.zip"}, {"s": "s.zip"})
    assert specs == {"X": "x.zip", "X-mirror": "mirror:x.zip", "easy": "script:easy",
                     "firm": "script:firm", "mild": "script:mild", "changer": "script:changer",
                     "wrong": "script:wrong", "p": "p.zip", "s": "s.zip"}
    assert groups == {"X": "self", "X-mirror": "mirror", "easy": "scripted", "firm": "scripted",
                      "mild": "scripted", "changer": "scripted", "wrong": "wrong", "p": "pool",
                      "s": "stranger"}
    assert vs.SUMMARY_GROUPS == ("mirror", "scripted", "pool", "stranger")


@pytest.mark.parametrize("robot, pool, strangers, clash", [
    ("firm", {}, {"s": "s.zip"}, ["firm"]),
    ("X", {"X-mirror": "p.zip"}, {"s": "s.zip"}, ["X-mirror"]),
    ("X", {"p": "p.zip"}, {"p": "s.zip"}, ["p"]),
    ("X", {"wrong": "p.zip"}, {"X": "s.zip"}, ["X", "wrong"]),
    ("easy-mirror", {}, {"easy": "s.zip"}, ["easy"]),
])
def test_partner_specs_refuses_any_shared_name(robot, pool, strangers, clash):
    with pytest.raises(ValueError, match=re.escape(f"more than one partner: {clash}")):
        vs.partner_specs(robot, "x.zip", pool, strangers)


# --- refusals at start: lineage --------------------------------------------------------------


def _run(root: Path, name: str, **cfg) -> str:
    d = root / "runs" / "who-leads" / name
    d.mkdir(parents=True)
    cfg = {"output_dir": f"/somewhere/else/runs/who-leads/{name}", "seed": 1, "net": "256,256",
           "reader": 0, "init_from": "", "pool": "", **cfg}
    (d / "cmd.txt").write_text("train_ppo ...\n" + json.dumps(cfg))
    (d / "model.zip").write_bytes(b"")  # only its existence is checked before launch
    return str(d / "model.zip")


@pytest.fixture
def tree(tmp_path):
    """X (root s1) practised with P (s11); P2 (s12) and S (s5) never met; T has a test root (s6);
    R shares X's root; Q is warm-started from P; G's warm start is not on this host (unresolved);
    XT (s3) practised with T, so it met the test root s6."""
    lin.lineage.cache_clear()
    other = "/host-b/x/runs/who-leads"
    p = _run(tmp_path, "P", seed=11)
    t = _run(tmp_path, "T", seed=6)
    out = {"X": _run(tmp_path, "X", seed=1, pool=f"p={other}/P/model.zip"), "P": p, "T": t,
           "P2": _run(tmp_path, "P2", seed=12), "S": _run(tmp_path, "S", seed=5),
           "R": _run(tmp_path, "R", seed=1),
           "Q": _run(tmp_path, "Q", seed=12, init_from=f"{other}/P/model.zip"),
           "G": _run(tmp_path, "G", seed=13, init_from=f"{other}/gone/model.zip"),
           "XT": _run(tmp_path, "XT", seed=3, pool=f"t={other}/T/model.zip")}
    yield out
    lin.lineage.cache_clear()


REG = {"test_roots": ["s2", "s6", "s14", "s15", "s21", "s22"],
       "train_roots": ["s1", "s5", "s11", "s12", "s13"]}


def check(tree, x="X", pool=("P",), strangers=("S",), allow=False):
    return vs.check_lineage(x.lower(), tree[x], {k.lower(): tree[k] for k in pool},
                            {k.lower(): tree[k] for k in strangers}, REG, allow)


def test_a_true_validation_stranger_passes(tree):
    rec = check(tree)
    assert rec["roots"] == {"x": "s1", "p": "s11", "s": "s5"}
    assert rec["relations"] == {"s": "strangers"}
    assert rec["unresolved"] == [] and rec["allowed_unresolved"] is False
    assert rec["test_roots_met"] == []


@pytest.mark.parametrize("who, why", [("R", "same root"), ("P", "met"), ("Q", "met")])
def test_relatives_are_not_strangers(tree, who, why):
    with pytest.raises(SystemExit, match=f"stranger {who.lower()} is not a stranger to x: {why}"):
        check(tree, strangers=("S", who), allow=True)


def test_pool_robots_may_be_relatives(tree):
    rec = check(tree, pool=("P", "R", "Q"))
    assert rec["roots"]["r"] == "s1" and rec["relations"] == {"s": "strangers"}


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("where, what", [("x", "the robot under test t"), ("pool", "pool robot t"),
                                         ("stranger", "stranger t")])
def test_a_test_root_is_refused_for_every_model(tree, where, what, allow):
    kw = {"x": {"x": "T"}, "pool": {"pool": ("P", "T")},
          "stranger": {"strangers": ("S", "T")}}[where]
    with pytest.raises(SystemExit, match=f"{what}: root s6 is a TEST root"):
        check(tree, allow=allow, **kw)


def test_a_test_root_is_refused_even_next_to_an_unresolved_model(tree):
    with pytest.raises(SystemExit, match="pool robot t: root s6 is a TEST root"):
        check(tree, pool=("G", "T"), allow=True)


@pytest.mark.parametrize("where", ["x", "pool", "stranger"])
def test_unresolved_is_refused_unless_allowed_and_then_recorded(tree, where):
    kw = {"x": {"x": "G"}, "pool": {"pool": ("P", "G")}, "stranger": {"strangers": ("S", "G")}}
    with pytest.raises(SystemExit, match=r"cannot be traced for \['g'\]"):
        check(tree, **kw[where])
    rec = check(tree, allow=True, **kw[where])
    assert rec["unresolved"] == ["g"] and rec["allowed_unresolved"] is True
    assert rec["roots"]["g"].startswith(lin.UNKNOWN)
    if where == "stranger":
        assert rec["relations"]["g"] == "unresolved"


def test_robot_that_met_a_test_root_is_recorded_not_refused(tree):
    rec = check(tree, x="XT")
    assert rec["roots"]["xt"] == "s3" and rec["test_roots_met"] == ["s6"]


# --- refusals at start: names and models -----------------------------------------------------


@pytest.fixture
def zips(tmp_path, monkeypatch):
    """Run folders x, p, q, s, t (model.zip and cmd.txt) in the working directory, a folder named
    run.zip and a stray norm.pkl. The name and model checks come before the lineage check, so
    empty files are enough."""
    for i, k in enumerate("xpqst"):
        _run(tmp_path, k, seed=40 + i)
    runs = tmp_path / "runs" / "who-leads"
    (runs / "run.zip").mkdir()
    (runs / "norm.pkl").write_bytes(b"")
    monkeypatch.chdir(runs)
    return tmp_path


@pytest.mark.parametrize("argv, msg", [
    (["--pool", "X=p/model.zip", "--stranger", "s=s/model.zip"], "already the robot under test"),
    (["--pool", "p=p/model.zip", "--stranger", "X=s/model.zip"], "already the robot under test"),
    (["--pool", "p=p/model.zip,p=q/model.zip", "--stranger", "s=s/model.zip"], "given twice"),
    (["--pool", "p=p/model.zip", "--stranger", "s=s/model.zip,s=t/model.zip"], "given twice"),
    (["--pool", "p=p/model.zip", "--stranger", "p=s/model.zip"], "both as pool and as stranger"),
    (["--pool", "firm=p/model.zip", "--stranger", "s=s/model.zip"], "already a scripted partner"),
    (["--pool", "X-mirror=p/model.zip", "--stranger", "s=s/model.zip"],
     "already the mirror partner"),
    (["--pool", "", "--stranger", "s=s/model.zip"], "--pool: at least one"),
    (["--pool", "p=p/model.zip", "--stranger", ","], "--stranger: at least one"),
    (["--pool", "p=script:firm", "--stranger", "s=s/model.zip"], "script: is not allowed"),
    (["--pool", "p=mirror:p.zip", "--stranger", "s=s/model.zip"], "mirror: is not allowed"),
    (["--pool", "p=p/model.zip", "--stranger", "s=mirror:s.zip"], "--stranger s: mirror: is not"),
    (["--pool", "p=missing.zip", "--stranger", "s=s/model.zip"],
     "--pool p: 'missing.zip' does not"),
    (["--pool", "p=p/model.zip", "--stranger", "s=run.zip"], "--stranger s: 'run.zip' is not a"),
    (["--pool", "p=norm.pkl", "--stranger", "s=s/model.zip"],
     "--pool p: 'norm.pkl' is not RUN/model.zip"),
    (["--pool", "p=q=p/model.zip", "--stranger", "s=s/model.zip"],
     "--pool p: 'q=p/model.zip' does not exist"),
    (["--pool=--key=7=p/model.zip", "--stranger", "s=s/model.zip"],
     "--pool '--key=7=p/model.zip': expected"),
    (["--pool", "p=p/model.zip", "--stranger=-n=s/model.zip"],
     "--stranger '-n=s/model.zip': expected"),
    (["--pool", "_p=p/model.zip", "--stranger", "s=s/model.zip"],
     "--pool '_p=p/model.zip': expected"),
    (["--pool", "p q=p/model.zip", "--stranger", "s=s/model.zip"],
     "--pool 'p q=p/model.zip': expected"),
    (["--pool", "p=p/model.zip", "--stranger", "=s/model.zip"],
     "--stranger '=s/model.zip': expected"),
])
def test_bad_partner_lists_are_refused(zips, argv, msg):
    with pytest.raises(SystemExit, match=re.escape(msg)):
        vs.main([str(zips / "o.json"), "X=x/model.zip", *argv])
    assert not (zips / "o.json").exists()


@pytest.mark.parametrize("robot, msg", [
    ("x,y=x/model.zip", "robot under test 'x,y=x/model.zip': expected"),
    ("--key=x/model.zip", "robot under test '--key=x/model.zip': expected"),
    (".x=x/model.zip", "robot under test '.x=x/model.zip': expected"),
    ("x.zip", "robot under test 'x.zip': expected"),
    ("x=mirror:x.zip", "robot under test x: mirror: is not allowed"),
    ("x=script:firm", "robot under test x: script: is not allowed"),
    ("x=run.zip", "robot under test x: 'run.zip' is not a .zip model"),
    ("x=nothing.zip", "robot under test x: 'nothing.zip' does not exist"),
    ("firm=x/model.zip", "robot under test 'firm' is named like a scripted partner"),
    ("wrong=x/model.zip", "robot under test 'wrong' is named like a scripted partner"),
])
def test_bad_robot_under_test_is_refused(zips, robot, msg):
    with pytest.raises(SystemExit, match=re.escape(msg)):
        # after "--" so that val_suite's own parser hands it over (it refuses "--key=..." itself)
        vs.main([str(zips / "o.json"), "--pool", "p=p/model.zip", "--stranger",
                 "s=s/model.zip", "--", robot])


def test_names_allowed():
    for name in ("x", "X1", "stack2", "line5r", "V3_A.s1-r", "7"):
        assert vs.NAME.fullmatch(name)


@pytest.mark.parametrize("missing", ["--pool", "--stranger"])
def test_no_pool_or_no_stranger_is_refused(zips, missing):
    argv = {"--pool": "p=p/model.zip", "--stranger": "s=s/model.zip"}
    del argv[missing]
    with pytest.raises(SystemExit):
        vs.main([str(zips / "o.json"), "X=x/model.zip", *[x for kv in argv.items() for x in kv]])


def test_no_option_reaches_the_test_scenes(zips):
    with pytest.raises(SystemExit):
        vs.main([str(zips / "o.json"), "X=x/model.zip", "--pool", "p=p/model.zip", "--stranger",
                 "s=s/model.zip", "--key", str(tp.EVAL_KEY)])


class Parsed(Exception):
    pass


def child_args(monkeypatch, cmd: list[str]) -> argparse.Namespace:
    """Run cross_eval's real argument parser on the child argv; stop right after it."""
    def stop(a):
        raise Parsed(a)

    monkeypatch.setattr(sys, "argv", cmd[1:])
    monkeypatch.setattr(ce, "check_key", stop)  # main() calls it first, right after parse_args
    with pytest.raises(Parsed) as e:
        ce.main()
    return e.value.args[0]


@pytest.mark.parametrize("kind", ["T1", "-n", "--key=7"])
def test_child_argv_means_what_the_suite_meant(monkeypatch, kind):
    hostile = {"x": "--key=7.zip", "x-mirror": "mirror:--key=7.zip", "easy": "script:easy",
               "p": "-n.zip", "s": "--focus=p.zip", "q": "--=x.zip", "r": "- .zip"}
    for out in ("o.json", "-o.json", "--key=7", "--"):
        cmd = vs.cross_eval_cmd(out, hostile, "x", 3, kind, 2)
        assert cmd[:2] == [sys.executable, str(vs.CROSS_EVAL)]
        a = child_args(monkeypatch, cmd)
        assert (a.key, a.focus, a.n, a.kind, a.jobs) == (tp.SELECT_KEY, "x", 3, kind, 2)
        assert (a.rules, a.scenes) == ("spec", "spec")
        assert a.out == out
        assert a.models == [f"{k}={v}" for k, v in hostile.items()]
    # even names that val_suite refuses could not have moved an option past the "--"
    cmd = vs.cross_eval_cmd("o.json", {"x": "x.zip", "--key": "7", "-n": "1.zip"}, "x", 3, "T1", 1)
    a = child_args(monkeypatch, cmd)
    assert (a.key, a.n, a.models) == (tp.SELECT_KEY, 3, ["x=x.zip", "--key=7", "-n=1.zip"])


# --- writing OUT.json ------------------------------------------------------------------------


@pytest.mark.parametrize("fail", ["fsync", "replace"])
def test_an_interrupted_write_leaves_the_old_file(tmp_path, monkeypatch, fail):
    out = tmp_path / "val.json"
    old = b'{"summary": 0.5, "older": "result"}\n'
    out.write_bytes(old)

    def boom(*a, **k):
        raise OSError("interrupted")

    monkeypatch.setattr(vs.os, fail, boom)
    with pytest.raises(OSError, match="interrupted"):
        vs.write_atomic(out, json.dumps({"summary": 0.25, "big": "x" * 100_000}))
    assert out.read_bytes() == old
    assert sorted(p.name for p in tmp_path.iterdir()) == ["val.json"]


def test_write_replaces_the_old_file(tmp_path):
    out = tmp_path / "val.json"
    out.write_text("old")
    vs.write_atomic(out, '{"summary": 0.25}')
    assert json.loads(out.read_text()) == {"summary": 0.25}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["val.json"]


# --- through the subprocess boundary, with a stub child --------------------------------------

STUB = """import json, os, sys
argv = sys.argv[1:]
open(os.environ["VAL_STUB_ARGV"], "w").write(json.dumps(argv))
out = argv[argv.index("--") + 1]
open(out, "w").write(open(os.environ["VAL_STUB_RESULT"]).read())
"""


def stub_result(robot, succ, relation, n=4):
    """A cross_eval result for robot and partners {name: (X first, X second)} successes; failures
    with X in seat 0 are launch, with X in seat 1 pass."""
    pairs = []
    for name, ok in succ.items():
        orders = [(robot, robot)] if name == robot else [(robot, name), (name, robot)]
        for (a, b), k in zip(orders, ok, strict=True):
            ph = "launch" if a == robot else "pass"
            pairs.append({"a": a, "b": b, "kind": "T1", "n": n, "success": k,
                          "relation": relation[name],
                          "phases": {**{p: 0 for p in PH}, ph: n - k}})
    return {"meta": {"n": n}, "pairs": pairs, "trips": [], "key": tp.SELECT_KEY,
            "scene_set": "picking"}


def run_stubbed(tmp_path, monkeypatch, argv, result):
    stub = tmp_path / "stub_cross_eval.py"
    stub.write_text(STUB)
    (tmp_path / "result.json").write_text(json.dumps(result))
    monkeypatch.setattr(vs, "CROSS_EVAL", stub)
    monkeypatch.setenv("VAL_STUB_RESULT", str(tmp_path / "result.json"))
    monkeypatch.setenv("VAL_STUB_ARGV", str(tmp_path / "argv.json"))
    out = tmp_path / "val.json"
    vs.main([str(out), *argv])
    return json.loads(out.read_text()), json.loads((tmp_path / "argv.json").read_text())


SCRIPTED_REL = {k: "scripted" for k in ("easy", "firm", "mild", "changer", "wrong")}


def test_nonzero_unequal_result_through_the_child(tree, tmp_path, monkeypatch, capsys):
    succ = {"x": (3,), "x-mirror": (4, 1), "easy": (4, 3), "firm": (2, 0), "mild": (1, 1),
            "changer": (0, 3), "wrong": (0, 0), "p": (4, 2), "p2": (1, 0), "s": (2, 1)}
    rel = {"x": "same root", "x-mirror": "same root", **SCRIPTED_REL, "p": "met",
           "p2": "strangers", "s": "strangers"}
    j, argv = run_stubbed(tmp_path, monkeypatch,
                          [f"x={tree['X']}", "--pool", f"p={tree['P']},p2={tree['P2']}",
                           "--stranger", f"s={tree['S']}", "--n", "4"],
                          stub_result("x", succ, rel))
    assert argv[:5] == ["--kind=T1", "--n=4", "--jobs=1", f"--key={tp.SELECT_KEY}", "--focus=x"]
    real = {k: str(Path(tree[k]).resolve()) for k in ("X", "P", "P2", "S")}
    assert argv[5] == "--" and argv[7:] == [
        f"x={real['X']}", f"x-mirror=mirror:{real['X']}", "easy=script:easy", "firm=script:firm",
        "mild=script:mild", "changer=script:changer", "wrong=script:wrong", f"p={real['P']}",
        f"p2={real['P2']}", f"s={real['S']}"]

    rows = {p["name"]: p for p in j["partners"]}
    # by hand, n = 4 per ordered pair
    assert {k: (r["success"], r["trips"]) for k, r in rows.items()} == {
        "x": (3, 4), "x-mirror": (5, 8), "easy": (7, 8), "firm": (2, 8), "mild": (2, 8),
        "changer": (3, 8), "wrong": (0, 8), "p": (6, 8), "p2": (1, 8), "s": (3, 8)}
    assert rows["s"]["phases"] == {"launch": 2, "pass": 3, "settle": 0}
    assert [(o["a"], o["b"], o["success"]) for o in rows["changer"]["orders"]] == \
        [("x", "changer", 0), ("changer", "x", 3)]
    assert rows["p"]["relation"] == "met" and rows["s"]["relation"] == "strangers"
    g = {k: v["rate"] for k, v in j["groups"].items()}
    assert g == {"self": 0.75, "mirror": 0.625, "scripted": (7 + 2 + 2 + 3) / 32,
                 "wrong": 0.0, "pool": (6 / 8 + 1 / 8) / 2, "stranger": 0.375}
    assert j["summary"] == (0.625 + 0.4375 + 0.4375 + 0.375) / 4 == 0.46875
    assert j["lineage"]["roots"] == {"x": "s1", "p": "s11", "p2": "s12", "s": "s5"}
    assert j["lineage"]["test_roots_met"] == [] and j["cross_eval"]["pairs"]
    assert "validation summary of x: 46.9%" in capsys.readouterr().out
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_met_test_root_is_printed_and_recorded(tree, tmp_path, monkeypatch, capsys):
    succ = {"xt": (1,), "xt-mirror": (1, 1), **{k: (1, 1) for k in SCRIPTED_REL},
            "p": (1, 1), "s": (1, 1)}
    rel = {"xt": "same root", "xt-mirror": "same root", **SCRIPTED_REL, "p": "strangers",
           "s": "strangers"}
    j, _ = run_stubbed(tmp_path, monkeypatch,
                       [f"xt={tree['XT']}", "--pool", f"p={tree['P']}", "--stranger",
                        f"s={tree['S']}", "--n", "4"], stub_result("xt", succ, rel))
    assert j["lineage"]["test_roots_met"] == ["s6"]
    out = capsys.readouterr().out
    assert sum("met TEST root(s) ['s6']" in line for line in out.splitlines()) == 1


def test_unresolved_pool_is_recorded_when_allowed(tree, tmp_path, monkeypatch):
    succ = {"x": (1,), "x-mirror": (1, 1), **{k: (1, 1) for k in SCRIPTED_REL},
            "g": (1, 1), "s": (1, 1)}
    rel = {"x": "same root", "x-mirror": "same root", **SCRIPTED_REL, "g": "unresolved",
           "s": "strangers"}
    argv = [f"x={tree['X']}", "--pool", f"g={tree['G']}", "--stranger", f"s={tree['S']}",
            "--n", "4"]
    with pytest.raises(SystemExit, match="cannot be traced"):
        vs.main([str(tmp_path / "refused.json"), *argv])
    assert not (tmp_path / "refused.json").exists()
    j, _ = run_stubbed(tmp_path, monkeypatch, [*argv, "--allow-unresolved"],
                       stub_result("x", succ, rel))
    assert j["lineage"]["unresolved"] == ["g"] and j["lineage"]["allowed_unresolved"] is True


# --- the model that is checked is the model that is loaded -----------------------------------


def loader_run(p: Path) -> Path:
    """The folder cross_eval.load reads cmd.txt from: the same expression as in load(). It must be
    kept the same as load(); the test below fails if the two layouts stop agreeing."""
    return p.parent if p.name == "model.zip" else p.parent.parent


def test_loader_and_lineage_read_the_same_run_in_both_accepted_layouts(tmp_path):
    for p in (tmp_path / "RUN" / "model.zip",
              tmp_path / "RUN" / "checkpoints" / "model_5000000_steps.zip"):
        assert loader_run(p) == lin.run_dir(p) == vs.model_run(p) == tmp_path / "RUN"
    # the layouts that are refused are exactly ones where the two disagree
    for p in (tmp_path / "RUN" / "sub" / "snapshot.zip",
              tmp_path / "RUN" / "sub" / "model_5_steps.zip",
              tmp_path / "RUN" / "checkpoints" / "model.zip"):
        assert loader_run(p) != lin.run_dir(p) and vs.model_run(p) is None
    # a checkpoint name that is not model_<N>_steps.zip is refused too (no matching normalizer)
    for name in ("model_final.zip", "model_5_steps.zip.zip", "x_5_steps.zip"):
        assert vs.model_run(tmp_path / "RUN" / "checkpoints" / name) is None


def _write_cmd(d: Path, **cfg) -> None:
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"output_dir": str(d), "seed": 1, "net": "256,256", "reader": 0, "init_from": "",
           "pool": "", **cfg}
    (d / "cmd.txt").write_text("train_ppo ...\n" + json.dumps(cfg))


def ok_argv(tree, **over):
    base = {"x": f"x={tree['X']}", "pool": f"p={tree['P']}", "stranger": f"s={tree['S']}"}
    base.update(over)
    return [base["x"], "--pool", base["pool"], "--stranger", base["stranger"], "--n", "4"]


@pytest.mark.parametrize("name", ["snapshot.zip", "model_5_steps.zip"])
def test_stray_zip_between_two_configs_is_refused(tree, tmp_path, name):
    # Codex's probe: the grandparent is a TEST-root run (s6), the parent a train-root one (s31);
    # lineage would trace the parent while cross_eval loads the grandparent's config
    outer = tmp_path / "runs" / "who-leads" / "OUTER"
    _write_cmd(outer, seed=6)
    _write_cmd(outer / "sub", seed=31)
    (outer / "sub" / name).write_bytes(b"")
    stray = str(outer / "sub" / name)
    for role in ("x", "pool", "stranger"):
        value = {"x": f"x={stray}", "pool": f"p={stray}", "stranger": f"s={stray}"}[role]
        with pytest.raises(SystemExit, match=re.escape(
                "is not RUN/model.zip or RUN/checkpoints/model_<N>_steps.zip")):
            vs.main([str(tmp_path / "o.json"), *ok_argv(tree, **{role: value})])
    assert not (tmp_path / "o.json").exists()


def test_model_zip_in_a_folder_named_checkpoints_is_refused(tree, tmp_path):
    d = tmp_path / "runs" / "who-leads" / "C" / "checkpoints"
    _write_cmd(d, seed=31)
    (d / "model.zip").write_bytes(b"")
    with pytest.raises(SystemExit, match="is not RUN/model.zip"):
        vs.main([str(tmp_path / "o.json"), *ok_argv(tree, pool=f"p={d / 'model.zip'}")])


def test_checkpoint_layout_is_accepted(tree, tmp_path):
    ck = Path(tree["S"]).parent / "checkpoints" / "model_5000000_steps.zip"
    ck.parent.mkdir()
    ck.write_bytes(b"")
    assert vs.split_robot(f"s={ck}", "--stranger") == ("s", str(ck), str(ck), str(ck.resolve()))


ROLES = {"x": "the robot under test x", "pool": "pool robot p", "stranger": "stranger s"}
ARGS = {"x": "robot under test x", "pool": "--pool p", "stranger": "--stranger s"}  # path checks


def role_argv(tree, role, model):
    return ok_argv(tree, **{role: f"{role[0]}={model}"})


@pytest.mark.parametrize("role", list(ROLES))
@pytest.mark.parametrize("target", ["T", "P2"])  # a TEST-root run, and an ordinary train run
@pytest.mark.parametrize("what", ["model file", "checkpoints folder", "run folder"])
def test_symlink_at_or_below_run_is_refused(tree, tmp_path, role, target, what):
    src = Path(tree[target])
    runs = tmp_path / "runs" / "who-leads"
    if what == "model file":  # LINK is a run of its own (s31) whose model.zip is the target's
        _write_cmd(runs / "LINK", seed=31)
        model = runs / "LINK" / "model.zip"
        model.symlink_to(src)
    elif what == "checkpoints folder":
        (src.parent / "checkpoints").mkdir()
        (src.parent / "checkpoints" / "model_5_steps.zip").write_bytes(b"")
        _write_cmd(runs / "LINK", seed=31)
        (runs / "LINK" / "checkpoints").symlink_to(src.parent / "checkpoints")
        model = runs / "LINK" / "checkpoints" / "model_5_steps.zip"
    else:
        (runs / "LINK").symlink_to(src.parent, target_is_directory=True)
        model = runs / "LINK" / "model.zip"
    with pytest.raises(SystemExit, match=f"{ARGS[role]}: the {what} .* is a symlink"):
        vs.main([str(tmp_path / "o.json"), *role_argv(tree, role, model)])


def test_symlinked_cmd_txt_is_refused(tree, tmp_path):
    run = tmp_path / "runs" / "who-leads" / "LINKCMD"
    run.mkdir()
    (run / "model.zip").write_bytes(b"")
    (run / "cmd.txt").symlink_to(Path(tree["P2"]).parent / "cmd.txt")
    with pytest.raises(SystemExit, match="--pool p: cmd.txt .* is a symlink"):
        vs.main([str(tmp_path / "o.json"), *role_argv(tree, "pool", run / "model.zip")])


@pytest.mark.parametrize("role", list(ROLES))
def test_hard_linked_model_is_refused(tree, tmp_path, role):
    # one file behind an s32 run's model.zip and T's (s6): each path looks like its own run's
    run = tmp_path / "runs" / "who-leads" / "HARD"
    _write_cmd(run, seed=32)
    os.link(tree["T"], run / "model.zip")
    for model in (run / "model.zip", tree["T"]):
        with pytest.raises(SystemExit, match=f"{ARGS[role]}: .* has 2 hard links.*real copy"):
            vs.main([str(tmp_path / "o.json"), *role_argv(tree, role, model)])


def test_dot_dot_is_refused(tree, tmp_path):
    model = Path(tree["P2"]).parent / ".." / "P2" / "model.zip"
    with pytest.raises(SystemExit, match=re.escape("contains '..'")):
        vs.main([str(tmp_path / "o.json"), *role_argv(tree, "pool", model)])


def _lab(tmp_path, decoy_seed=None):
    """A runs tree whose runs/who-leads is a symlink into a store whose physical path lacks the
    marker, as on a lab host. ANC (s31) and ANC6 (s6) are ancestors; X warm-starts from ANC and
    X6 from ANC6, each named by another host's path; P (s11) and S (s5) are partners."""
    store = tmp_path / "store" / "disk1"
    other = "/host-b/x/runs/who-leads"
    _write_cmd(store / "ANC", seed=31)
    _write_cmd(store / "ANC6", seed=6)
    for name, cfg in {"X": {"seed": 1, "init_from": f"{other}/ANC/model.zip"},
                      "X6": {"seed": 1, "init_from": f"{other}/ANC6/model.zip"},
                      "P": {"seed": 11}, "S": {"seed": 5}}.items():
        _write_cmd(store / name, **cfg)
        (store / name / "model.zip").write_bytes(b"")
    lab = tmp_path / "lab" / "runs"
    lab.mkdir(parents=True)
    (lab / "who-leads").symlink_to(store, target_is_directory=True)
    lin.lineage.cache_clear()
    return {k: str(lab / "who-leads" / k / "model.zip") for k in ("X", "X6", "P", "S")}


def test_runs_folder_behind_a_symlink_is_traced_on_the_given_path(tmp_path, monkeypatch):
    m = _lab(tmp_path)
    assert lin.lineage(str(Path(m["X"]).resolve()))["root"].startswith(lin.UNKNOWN)  # physical
    succ = {"x": (1,), "x-mirror": (1, 1), **{k: (1, 1) for k in SCRIPTED_REL},
            "p": (1, 1), "s": (1, 1)}
    rel = {"x": "same root", "x-mirror": "same root", **SCRIPTED_REL, "p": "strangers",
           "s": "strangers"}
    j, argv = run_stubbed(tmp_path, monkeypatch,
                          [f"x={m['X']}", "--pool", f"p={m['P']}", "--stranger", f"s={m['S']}",
                           "--n", "4"], stub_result("x", succ, rel))
    assert j["lineage"]["roots"] == {"x": "s31", "p": "s11", "s": "s5"}
    assert j["lineage"]["unresolved"] == [] and j["lineage"]["allowed_unresolved"] is False
    assert f"x={m['X']}" in argv and f"p={m['P']}" in argv  # the child gets the same paths
    assert j["models"]["robot"] == m["X"]
    assert j["models"]["resolved"]["robot"] == str(Path(m["X"]).resolve())
    lin.lineage.cache_clear()


def test_test_root_ancestor_behind_a_symlinked_runs_folder_is_found(tmp_path):
    # the physical trace loses this ancestor; the trace on the given path finds s6
    m = _lab(tmp_path)
    with pytest.raises(SystemExit, match="the robot under test x: root s6 is a TEST root"):
        vs.main([str(tmp_path / "o.json"), f"x={m['X6']}", "--pool", f"p={m['P']}",
                 "--stranger", f"s={m['S']}"])
    lin.lineage.cache_clear()


@pytest.mark.parametrize("role", list(ROLES))
@pytest.mark.parametrize("allow", [False, True])
def test_above_run_symlink_into_a_test_root_tree_is_refused(tree, tmp_path, role, allow):
    # lab/runs/who-leads/grp -> phys/runs/who-leads. Y warm-starts from A: on the given path that
    # is the decoy lab A (s31), on the resolved path the physical A (s6). The resolved trace
    # catches it.
    phys = tmp_path / "phys" / "runs" / "who-leads"
    other = "/host-b/x/runs/who-leads"
    _write_cmd(phys / "A", seed=6)
    _write_cmd(phys / "Y", seed=2, init_from=f"{other}/A/model.zip")
    (phys / "Y" / "model.zip").write_bytes(b"")
    _write_cmd(tmp_path / "runs" / "who-leads" / "A", seed=31)
    grp = tmp_path / "runs" / "who-leads" / "grp"
    grp.symlink_to(phys, target_is_directory=True)
    model = grp / "Y" / "model.zip"
    assert lin.lineage(str(model))["root"] == "s31"
    argv = role_argv(tree, role, model) + (["--allow-unresolved"] if allow else [])
    with pytest.raises(SystemExit, match=f"{ROLES[role]}: root s6 is a TEST root .*resolved"):
        vs.main([str(tmp_path / "o.json"), *argv])


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("layout", ["model.zip", "checkpoints/model_7_steps.zip"])
def test_missing_cmd_txt_is_refused_even_with_the_flag(tree, tmp_path, allow, layout):
    m = tmp_path / "runs" / "who-leads" / "NOCMD" / layout
    m.parent.mkdir(parents=True)
    m.write_bytes(b"")
    argv = ok_argv(tree, stranger=f"s={m}") + (["--allow-unresolved"] if allow else [])
    with pytest.raises(SystemExit, match=re.escape(
            f"stranger s: {tmp_path / 'runs' / 'who-leads' / 'NOCMD' / 'cmd.txt'} is missing")):
        vs.main([str(tmp_path / "o.json"), *argv])


def test_robot_named_like_a_scripted_partner_is_refused_before_lineage(tree, tmp_path,
                                                                        monkeypatch):
    monkeypatch.setattr(vs, "check_lineage", lambda *a: pytest.fail("reached the lineage check"))
    for style in ("easy", "firm", "mild", "changer", "wrong"):
        with pytest.raises(SystemExit, match=f"'{style}' is named like a scripted partner"):
            vs.main([str(tmp_path / "o.json"), *ok_argv(tree, x=f"{style}={tree['X']}")])


# --- one tiny run, against cross_eval itself -------------------------------------------------


def _tiny(root: Path, name: str, seed: int) -> str:
    """An untrained run folder (model.zip, vecnormalize.pkl, cmd.txt) with a small network."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    d = root / name
    d.mkdir()

    class Blank(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (tp.policy_obs_dim(0),), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

        def reset(self, seed=None, options=None):
            return np.zeros(self.observation_space.shape, np.float32), {}

        def step(self, a):
            return np.zeros(self.observation_space.shape, np.float32), 0.0, True, False, {}

    vn = VecNormalize(DummyVecEnv([Blank]))
    PPO("MlpPolicy", vn, seed=seed, policy_kwargs={"net_arch": [8]}, device="cpu").save(
        str(d / "model.zip"))
    vn.save(str(d / "vecnormalize.pkl"))
    cfg = {"output_dir": str(d), "seed": seed, "net": "8", "reader": 0, "init_from": "",
           "pool": ""}
    (d / "cmd.txt").write_text("tiny\n" + json.dumps(cfg))
    return str(d / "model.zip")


def test_tiny_run_matches_cross_eval(tmp_path, monkeypatch):
    lin.lineage.cache_clear()
    x, p, s = (_tiny(tmp_path, k, seed) for k, seed in (("x", 0), ("p", 11), ("s", 5)))
    n = 2
    out = tmp_path / "val.json"
    vs.main([str(out), f"x={x}", "--pool", f"p={p}", "--stranger", f"s={s}", "--n", str(n)])
    j = json.loads(out.read_text())
    assert (j["robot"], j["key"], j["scene_set"], j["n"], j["kind"]) == \
        ("x", tp.SELECT_KEY, "picking", n, "T1")
    assert j["models"] == {"robot": x, "pool": {"p": p}, "stranger": {"s": s},
                           "resolved": {"robot": str(Path(x).resolve()),
                                        "pool": {"p": str(Path(p).resolve())},
                                        "stranger": {"s": str(Path(s).resolve())}}}
    assert j["lineage"]["relations"] == {"s": "strangers"}
    assert not list(tmp_path.glob(".val_suite_*"))  # the temporary cross_eval file is gone

    # the same seats through cross_eval.py's own command line, in this process
    ref_out = tmp_path / "ref.json"
    monkeypatch.setattr(sys, "argv", [
        "cross_eval.py", str(ref_out), "--n", str(n), "--key", str(tp.SELECT_KEY),
        "--focus", "x", f"x={x}", f"x-mirror=mirror:{x}", "easy=script:easy",
        "firm=script:firm", "mild=script:mild", "changer=script:changer", "wrong=script:wrong",
        f"p={p}", f"s={s}"])
    lin.lineage.cache_clear()
    ce.main()
    ref = json.loads(ref_out.read_text())
    assert j["cross_eval"]["pairs"] == ref["pairs"]
    assert j["cross_eval"]["trips"] == ref["trips"]
    assert len(ref["pairs"]) == 1 + 2 * 8  # x + x, and both orders with 8 partners

    cell = {(q["a"], q["b"]): q for q in ref["pairs"]}
    group = {"x": "self", "x-mirror": "mirror", "easy": "scripted", "firm": "scripted",
             "mild": "scripted", "changer": "scripted", "wrong": "wrong", "p": "pool",
             "s": "stranger"}
    rate = {}
    for row in j["partners"]:
        name = row["name"]
        orders = [("x", "x")] if name == "x" else [("x", name), (name, "x")]
        assert row["group"] == group[name]
        assert row["relation"] == cell[orders[0]]["relation"]
        assert row["trips"] == n * len(orders)
        assert row["success"] == sum(cell[o]["success"] for o in orders)
        assert row["phases"] == {ph: sum(cell[o]["phases"][ph] for o in orders) for ph in PH}
        for o, got in zip(orders, row["orders"], strict=True):
            assert (got["a"], got["b"], got["success"], got["trips"]) == \
                (*o, cell[o]["success"], n)
        rate[name] = row["success"] / row["trips"]
    assert set(rate) == set(group)
    by_hand = (rate["x-mirror"]
               + (rate["easy"] + rate["firm"] + rate["mild"] + rate["changer"]) / 4
               + rate["p"] + rate["s"]) / 4
    assert j["summary"] == pytest.approx(by_hand)
    lin.lineage.cache_clear()
