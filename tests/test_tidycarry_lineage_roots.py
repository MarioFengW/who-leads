"""Validation roots in the stranger registry, and registry roots matched on their seed part
(lineage.listed_roots), in the training check (check_training) and in val_suite's check."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import lineage as lin  # noqa: E402
import val_suite as vs  # noqa: E402

OTHER = "/host-b/x/runs/who-leads"  # paths written on another host


def _run(root: Path, name: str, **cfg) -> str:
    d = root / "runs" / "who-leads" / name
    d.mkdir(parents=True)
    cfg = {"output_dir": f"{OTHER}/{name}", "seed": 1, "net": "256,256", "reader": 0,
           "init_from": "", "pool": "", **cfg}
    (d / "cmd.txt").write_text("train_ppo ...\n" + json.dumps(cfg))
    (d / "model.zip").write_bytes(b"")
    return str(d / "model.zip")


REG = {"test_roots": ["s6", "s52"], "val_roots": ["s50", "s53"], "train_roots": ["s1", "s5"]}


@pytest.fixture
def tree(tmp_path):
    """X (s1); V (s50, a validation root); W (s53 with a 512,512 net and a Reader:
    "s53/512,512/r5"); B (s52, a test root, 512,512: "s52/512,512"); BR (seed 52, 512,512, Reader
    5: "s52/512,512/r5"); BC warm-started from B (root "s52/512,512"); VC practised with V;
    S5 (s5, a train root whose seed is a prefix of s50..s53)."""
    lin.lineage.cache_clear()
    out = {"X": _run(tmp_path, "X", seed=1), "V": _run(tmp_path, "V", seed=50),
           "W": _run(tmp_path, "W", seed=53, net="512,512", reader=5),
           "B": _run(tmp_path, "B", seed=52, net="512,512"),
           "BR": _run(tmp_path, "BR", seed=52, net="512, 512", reader=5),
           "BC": _run(tmp_path, "BC", seed=7, init_from=f"{OTHER}/B/model.zip"),
           "VC": _run(tmp_path, "VC", seed=8, pool=f"v={OTHER}/V/model.zip"),
           "S5": _run(tmp_path, "S5", seed=5), "P": _run(tmp_path, "P", seed=11)}
    yield out
    lin.lineage.cache_clear()


def test_roots_of_the_fixture(tree):
    roots = {k: lin.lineage(v)["root"] for k, v in tree.items()}
    assert roots == {"X": "s1", "V": "s50", "W": "s53/512,512/r5", "B": "s52/512,512",
                     "BR": "s52/512,512/r5", "BC": "s52/512,512", "VC": "s8", "S5": "s5",
                     "P": "s11"}


def test_seed_part_and_matching():
    assert lin.seed_part("s52/512,512/r5") == "s52" and lin.seed_part("s6") == "s6"
    assert lin.seed_part(f"{lin.UNKNOWN}a/b") is None
    met = ["s1", "s5", "s50/r5", "s52/512,512", "s6/r5/L5/g", f"{lin.UNKNOWN}s52"]
    assert lin.listed_roots(met, ["s52", "s6"]) == ["s52/512,512", "s6/r5/L5/g"]
    assert lin.listed_roots(met, ["s50"]) == ["s50/r5"]
    assert lin.listed_roots(["s5", "s50", "s500"], ["s5"]) == ["s5"]  # no prefix matching
    assert lin.listed_roots(["s52/512,512"], ["s52/512,512"]) == ["s52/512,512"]
    assert lin.listed_roots(["s52"], []) == []


@pytest.mark.parametrize("who, root", [("V", "s50"), ("W", "s53/512,512/r5"), ("VC", "s50")])
def test_training_that_meets_a_validation_root_is_refused(tree, who, root):
    with pytest.raises(SystemExit, match=re.escape(f"roots ['{root}'] are VALIDATION roots")):
        lin.check_training(tree[who], [], REG)  # warm start (VC: through its partner)
    if who != "VC":
        with pytest.raises(SystemExit, match="VALIDATION roots"):
            lin.check_training(tree["X"], [tree[who]], REG)  # as a pool member
    report = lin.check_training(tree[who], [tree["X"]], REG, allow=True)
    assert report["checked"] is False and report["val_roots_met"] == [root]
    assert report["test_roots_met"] == [] and report["unresolved"] == []


@pytest.mark.parametrize("who", ["B", "BR", "BC"])
def test_a_suffixed_test_root_is_refused_in_training(tree, who):
    root = lin.lineage(tree[who])["root"]
    with pytest.raises(SystemExit, match="TEST roots"):
        lin.check_training(tree[who], [], REG)
    with pytest.raises(SystemExit, match="TEST roots"):
        lin.check_training("", [tree["X"], tree[who]], REG)
    report = lin.check_training("", [tree[who]], REG, allow=True)
    assert report["test_roots_met"] == [root] and report["val_roots_met"] == []


def test_both_kinds_are_named_and_clean_runs_pass(tree):
    with pytest.raises(SystemExit, match=r"TEST roots .*; roots \['s50'\] are VALIDATION"):
        lin.check_training(tree["B"], [tree["V"]], REG)
    report = lin.check_training(tree["X"], [tree["S5"], tree["P"]], REG)
    assert report["checked"] is True and report["test_roots_met"] == []
    assert report["val_roots_met"] == [] and report["met"] == ["s1", "s11", "s5"]
    # a registry without val_roots (before Dec 20) checks only the test roots, as before
    old = {"test_roots": ["s6"], "train_roots": []}
    assert lin.check_training("", [tree["V"]], old)["val_roots_met"] == []


def test_repo_registry_lists_are_disjoint_seeds():
    reg = lin.registry()
    seeds = {k: [lin.seed_part(r) for r in reg[k]] for k in ("test_roots", "val_roots",
                                                               "train_roots")}
    for k, v in seeds.items():
        assert len(v) == len(set(v)), k
    assert not set(seeds["test_roots"]) & set(seeds["val_roots"])
    assert not set(seeds["train_roots"]) & (set(seeds["test_roots"]) | set(seeds["val_roots"]))
    assert {"s50", "s53", "s54", "s55", "s57", "s61"} == set(reg["val_roots"])
    assert {"s51", "s52", "s56", "s58", "s59", "s60"} <= set(reg["test_roots"])
    assert {"s62", "s63", "s64", "s65"} <= set(reg["train_roots"])


# --- val_suite: suffixed test roots refused, validation roots recorded ----------------------


def check(tree, strangers, pool=("P",), x="X"):
    return vs.check_lineage(x.lower(), tree[x], {k.lower(): tree[k] for k in pool},
                            {k.lower(): tree[k] for k in strangers}, REG, False)


@pytest.mark.parametrize("who", ["B", "BR", "BC"])
@pytest.mark.parametrize("where", ["x", "pool", "stranger"])
def test_val_suite_refuses_a_suffixed_test_root(tree, who, where):
    root = lin.lineage(tree[who])["root"]
    kw = {"x": {"x": who, "strangers": ("S5",)}, "pool": {"pool": ("P", who), "strangers": ("S5",)},
          "stranger": {"strangers": ("S5", who)}}[where]
    with pytest.raises(SystemExit, match=f"root {root} is a TEST root"):
        check(tree, **kw)


def test_val_suite_records_which_strangers_have_a_validation_root(tree):
    rec = check(tree, ("V", "W", "S5"))
    assert rec["stranger_val_root"] == {"v": True, "w": True, "s5": False}
    assert rec["relations"] == {"v": "strangers", "w": "strangers", "s5": "strangers"}
    assert rec["test_roots_met"] == []
    # a robot under test that met a suffixed test root in training is recorded, not refused
    xt = _run(Path(tree["X"]).parents[3], "XT", seed=3, pool=f"b={OTHER}/BR/model.zip")
    rec = vs.check_lineage("xt", xt, {}, {"s5": tree["S5"]}, REG, False)
    assert rec["test_roots_met"] == ["s52/512,512/r5"]
    assert rec["stranger_val_root"] == {"s5": False}
