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


# --- review cases: seed families in the stranger check, second-hand validation exposure --------


@pytest.fixture
def fam(tmp_path):
    """X53 (s53, a validation root); W512 (seed 53, 512,512: "s53/512,512"); XW trained with
    X53 in its pool (met s53); P8 (s8) practised with X53, so its met is [s53, s8]; plus
    unregistered pairs: A5 (s5) and A5R (s5/r5), A5M practised with A5."""
    lin.lineage.cache_clear()
    out = {"X53": _run(tmp_path, "X53", seed=53),
           "W512": _run(tmp_path, "W512", seed=53, net="512,512"),
           "XW": _run(tmp_path, "XW", seed=9, pool=f"x={OTHER}/X53/model.zip"),
           "P8": _run(tmp_path, "P8", seed=8, pool=f"x={OTHER}/X53/model.zip"),
           "C8": _run(tmp_path, "C8", seed=12, init_from=f"{OTHER}/XW/model.zip"),
           "A5": _run(tmp_path, "A5", seed=5), "A5R": _run(tmp_path, "A5R", seed=5, reader=5),
           "A5M": _run(tmp_path, "A5M", seed=14, pool=f"a={OTHER}/A5/model.zip"),
           "P11": _run(tmp_path, "P11", seed=11), "S1": _run(tmp_path, "S1", seed=1)}
    yield out
    lin.lineage.cache_clear()


def test_x_s53_against_s53_512_is_the_same_root(fam):
    x, w = lin.lineage(fam["X53"]), lin.lineage(fam["W512"])
    assert (x["root"], w["root"]) == ("s53", "s53/512,512")
    assert lin.pair_relation(x, w) == "strangers"  # exact comparison, unchanged
    assert lin.family_relation(x, w, REG) == "same root"
    with pytest.raises(SystemExit, match="stranger w512 is not a stranger to x53: same root"):
        vs.check_lineage("x53", fam["X53"], {"p11": fam["P11"]}, {"w512": fam["W512"]}, REG,
                         False)


def test_x_trained_with_s53_against_s53_512_has_met_it(fam):
    x, w = lin.lineage(fam["XW"]), lin.lineage(fam["W512"])
    assert x["met"] == ["s53", "s9"]
    assert lin.pair_relation(x, w) == "strangers"
    assert lin.family_relation(x, w, REG) == "met"
    assert lin.family_relation(w, x, REG) == "met"
    with pytest.raises(SystemExit, match="stranger w512 is not a stranger to xw: met"):
        vs.check_lineage("xw", fam["XW"], {"p11": fam["P11"]}, {"w512": fam["W512"]}, REG, False)


def test_unregistered_comparisons_are_unchanged(fam):
    t = {k: lin.lineage(fam[k]) for k in ("A5", "A5R", "A5M", "P11", "S1", "X53")}
    for a in t.values():
        for b in t.values():
            assert lin.family_relation(a, b, REG) == lin.pair_relation(a, b) or \
                "s53" in (lin.seed_part(a["root"]), lin.seed_part(b["root"]))
    # s5 is a train root, not a registered family: s5 and s5/r5 stay strangers, as before
    assert lin.family_relation(t["A5"], t["A5R"], REG) == "strangers"
    assert lin.family_relation(t["A5M"], t["A5R"], REG) == "strangers"
    assert lin.family_relation(t["A5M"], t["A5"], REG) == "met"
    rec = vs.check_lineage("a5r", fam["A5R"], {"p11": fam["P11"]}, {"a5": fam["A5"]}, REG,
                           False)
    assert rec["relations"] == {"a5": "strangers"}


def test_a_pool_partner_that_met_a_validation_root_is_refused(fam):
    p8 = lin.lineage(fam["P8"])
    assert p8["root"] == "s8" and p8["met"] == ["s53", "s8"]
    with pytest.raises(SystemExit, match=r"VALIDATION roots .*met through partners"):
        lin.check_training(fam["S1"], [fam["P8"]], REG)
    report = lin.check_training(fam["S1"], [fam["P8"]], REG, allow=True)
    assert report["checked"] is False and report["val_roots_met"] == ["s53"]
    assert report["val_roots_via_partners"] == {fam["P8"]: ["s53"]}
    assert report["test_roots_met"] == [] and report["met"] == ["s1", "s8"]
    # the same through a partner of the warm-start chain (C8 warm-starts from XW, whose pool
    # partner is X53 itself: a first-hand meeting, already counted)
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training(fam["C8"], [], REG)


def test_second_hand_through_a_warm_start_chain_partner(tmp_path):
    lin.lineage.cache_clear()
    _run(tmp_path, "V", seed=50)
    _run(tmp_path, "Q", seed=8, pool=f"v={OTHER}/V/model.zip")  # met s50
    y = _run(tmp_path, "Y", seed=9, pool=f"q={OTHER}/Q/model.zip")  # met s8 only, first hand
    assert lin.lineage(y)["met"] == ["s8", "s9"]
    report = lin.check_training(y, [], REG, allow=True)
    assert report["val_roots_met"] == ["s50"]
    assert list(report["val_roots_via_partners"].values()) == [["s50"]]
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training(y, [], REG)
    lin.lineage.cache_clear()


def test_test_roots_stay_non_transitive(tmp_path):
    """A partner that itself practised with a TEST root is not refused (the scope of the test
    roots is unchanged); a partner with a test root is."""
    lin.lineage.cache_clear()
    _run(tmp_path, "T", seed=6)
    q = _run(tmp_path, "Q", seed=8, pool=f"t={OTHER}/T/model.zip")  # met s6
    assert lin.lineage(q)["met"] == ["s6", "s8"]
    report = lin.check_training("", [q], REG)
    assert report["checked"] is True and report["test_roots_met"] == []
    assert report["val_roots_via_partners"] == {}
    with pytest.raises(SystemExit, match="TEST roots"):
        lin.check_training(q, [], REG)  # as a warm start its own met counts, as before
    lin.lineage.cache_clear()


def test_recorded_validation_exposure_survives_an_off_host_ancestor(tmp_path):
    """Review repro: V (s53) -> P trained with V -> parent trained with P -> child warm-started
    from parent under --allow-heldout (its lineage.json records val_roots_met [s53] through P).
    A warm start from child is refused while parent is on this host, and still refused once the
    parent folder is gone and child's lineage.json is all that is known."""
    import shutil

    lin.lineage.cache_clear()
    _run(tmp_path, "V", seed=53)
    _run(tmp_path, "P", seed=8, pool=f"v={OTHER}/V/model.zip")
    parent = _run(tmp_path, "parent", seed=9, pool=f"p={OTHER}/P/model.zip")
    child = _run(tmp_path, "child", seed=9, init_from=f"{OTHER}/parent/model.zip")
    # what train_ppo writes at the child's launch with --allow-heldout
    trace = lin.check_training(parent, [], REG, allow=True)
    assert trace["val_roots_met"] == ["s53"]
    assert list(trace["val_roots_via_partners"].values()) == [["s53"]]
    trace["root"] = trace["init_from"]["root"]
    (Path(child).parent / "lineage.json").write_text(json.dumps(trace, indent=1))
    lin.lineage.cache_clear()
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training(child, [], REG)
    shutil.rmtree(Path(parent).parent)  # the parent is on another host now
    lin.lineage.cache_clear()
    t = lin.lineage(child)
    assert t["root"] == "s9" and t["val_exposure"] == ["s53"] and t["resolved"]
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training(child, [], REG)  # as a warm start
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training("", [child], REG)  # as a pool partner
    report = lin.check_training(child, [], REG, allow=True)
    assert report["checked"] is False and report["val_roots_met"] == ["s53"]
    assert report["val_roots_via_partners"] == {child: ["s53"]}
    assert report["test_roots_met"] == []
    # the same exposure kept by the index fallback (lineage_index.json built from the tree)
    lin.lineage.cache_clear()
    assert lin.build_index(tmp_path)["child"]["val_exposure"] == ["s53"]
    lin.lineage.cache_clear()


def test_val_exposure_only_where_there_is_some(fam):
    exp = {k: lin.lineage(v).get("val_exposure") for k, v in fam.items()}
    assert exp == {"X53": ["s53"], "W512": ["s53/512,512"], "XW": ["s53"], "P8": ["s53"],
                   "C8": ["s53"], "A5": None, "A5R": None, "A5M": None, "P11": None, "S1": None}
    assert "val_exposure" not in lin.lineage(fam["A5M"])  # lineages without it are unchanged


def test_index_built_with_the_full_tree_keeps_exposure_on_an_index_only_host(tmp_path,
                                                                            monkeypatch):
    """Review repro: V (s53) -> P -> parent -> child, every cmd.txt present, child's
    lineage.json records val_roots_met [s53]. build_index from the full tree, then the ancestors
    and child's lineage.json are gone and only the index tells: child is still refused as a warm
    start and as a pool partner, and the override names s53."""
    import shutil

    lin.lineage.cache_clear()
    _run(tmp_path, "V", seed=53)
    _run(tmp_path, "P", seed=8, pool=f"v={OTHER}/V/model.zip")
    parent = _run(tmp_path, "parent", seed=9, pool=f"p={OTHER}/P/model.zip")
    child = _run(tmp_path, "child", seed=9, init_from=f"{OTHER}/parent/model.zip")
    trace = lin.check_training(parent, [], REG, allow=True)
    trace["root"] = trace["init_from"]["root"]
    (Path(child).parent / "lineage.json").write_text(json.dumps(trace, indent=1))
    lin.lineage.cache_clear()
    # live: P's exposure (it practised with V) reaches parent and child from cmd.txt files alone
    assert lin.lineage(parent)["met"] == ["s8", "s9"]
    assert lin.lineage(parent)["val_exposure"] == ["s53"]
    index = lin.build_index(tmp_path)
    assert index["child"] == {"root": "s9", "met": ["s8", "s9"], "val_exposure": ["s53"]}
    assert index["parent"]["val_exposure"] == ["s53"] and "val_exposure" in index["P"]
    (Path(child).parent / "lineage.json").unlink()
    for name in ("V", "P", "parent"):
        shutil.rmtree(Path(child).parents[1] / name)
    # the index-only host: child's warm start (parent) is looked up in the index
    monkeypatch.setattr(lin, "_index", lambda: index)
    lin.lineage.cache_clear()
    t = lin.lineage(child)
    assert t["root"] == "s9" and t["val_exposure"] == ["s53"] and t["resolved"]
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training(child, [], REG)
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training("", [child], REG)
    report = lin.check_training(child, [], REG, allow=True)
    assert report["checked"] is False and report["val_roots_met"] == ["s53"]
    assert report["val_roots_via_partners"] == {child: ["s53"]}
    assert report["test_roots_met"] == []
    report = lin.check_training("", [child], REG, allow=True)
    assert report["val_roots_met"] == ["s53"] and report["val_roots_via_partners"] == {
        child: ["s53"]}
    lin.lineage.cache_clear()


def test_exposure_from_the_index_makes_a_validation_stranger_met(tmp_path, monkeypatch):
    """Review repro: on an index-only host X (root s9) is known with val_exposure [s53] (its
    met is [s8, s9]); a stranger with root s53 (or s53/512,512) is "met", not "strangers", in
    both directions; X against an ordinary stranger stays "strangers"."""
    lin.lineage.cache_clear()
    index = {"gone/X": {"root": "s9", "met": ["s8", "s9"], "val_exposure": ["s53"]}}
    monkeypatch.setattr(lin, "_index", lambda: index)
    x = _run(tmp_path, "X", seed=9, init_from="/h/runs/who-leads/gone/X/model.zip")
    v = _run(tmp_path, "V", seed=53)
    w = _run(tmp_path, "W", seed=53, net="512,512")
    s5, p11 = _run(tmp_path, "S5", seed=5), _run(tmp_path, "P11", seed=11)
    tx = lin.lineage(x)
    assert tx["met"] == ["s8", "s9"] and tx["val_exposure"] == ["s53"] and tx["resolved"]
    for other in (v, w):
        to = lin.lineage(other)
        assert lin.pair_relation(tx, to) == "strangers"  # met alone does not show it
        assert lin.family_relation(tx, to, REG) == "met"
        assert lin.family_relation(to, tx, REG) == "met"
        with pytest.raises(SystemExit, match="is not a stranger to x: met"):
            vs.check_lineage("x", x, {"p11": p11}, {"v": other}, REG, False)
        with pytest.raises(SystemExit, match="stranger x is not a stranger to v: met"):
            vs.check_lineage("v", other, {"p11": p11}, {"x": x}, REG, False)
    rec = vs.check_lineage("x", x, {"p11": p11}, {"s5": s5}, REG, False)
    assert rec["relations"] == {"s5": "strangers"}
    # a test root in val_exposure-free lineages is unaffected: relations as pair_relation
    assert lin.family_relation(lin.lineage(s5), lin.lineage(p11), REG) == "strangers"
    lin.lineage.cache_clear()
