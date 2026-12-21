"""train_ppo --heldout-self: a robot (any root, test and validation roots included) continued with
itself only (lineage.check_self_only, train_ppo.launch_trace); its result stays that root."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import lineage as lin  # noqa: E402
import train_ppo as tp  # noqa: E402
import val_suite as vs  # noqa: E402

OTHER = "/host-b/x/runs/who-leads"
REG = {"test_roots": ["s6", "s52"], "val_roots": ["s50", "s53"], "train_roots": ["s1", "s5"]}


def _run(root: Path, name: str, **cfg) -> str:
    d = root / "runs" / "who-leads" / name
    d.mkdir(parents=True)
    cfg = {"output_dir": f"{OTHER}/{name}", "seed": 1, "net": "256,256", "reader": 0,
           "init_from": "", "pool": "", **cfg}
    (d / "cmd.txt").write_text("train_ppo ...\n" + json.dumps(cfg))
    (d / "model.zip").write_bytes(b"")
    return str(d / "model.zip")


def _parse(argv):
    cap = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *x, **k):
        cap["a"] = orig(self, ["--output-dir", "/unused", *argv])
        raise SystemExit

    argparse.ArgumentParser.parse_args = grab
    try:
        tp.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return cap["a"]


@pytest.fixture
def tree(tmp_path):
    """V (s50, validation); B (s52 512,512, test: "s52/512,512"); X (s1); P (s11); S5 (s5);
    VP: seed 50 that practised with P (met s11); Q: s8 that practised with V."""
    lin.lineage.cache_clear()
    out = {"V": _run(tmp_path, "V", seed=50), "B": _run(tmp_path, "B", seed=52, net="512,512"),
           "X": _run(tmp_path, "X", seed=1), "P": _run(tmp_path, "P", seed=11),
           "S5": _run(tmp_path, "S5", seed=5),
           "VP": _run(tmp_path, "VP", seed=50, pool=f"p={OTHER}/P/model.zip"),
           "Q": _run(tmp_path, "Q", seed=8, pool=f"v={OTHER}/V/model.zip")}
    out["root"] = tmp_path
    yield out
    lin.lineage.cache_clear()


def _convert(tree, src: str, name: str) -> str:
    """What train_ppo --heldout-self writes at launch: cmd.txt (warm start from src) and
    lineage.json (launch_trace)."""
    seed = json.loads(Path(src).with_name("cmd.txt").read_text().split("\n", 1)[1])["seed"]
    args = _parse(["--init-from", src, "--heldout-self", "--seed", str(seed)])
    trace = tp.launch_trace(args, REG)
    out = _run(tree["root"], name, seed=seed, init_from=f"{OTHER}/{Path(src).parent.name}"
               "/model.zip", heldout_self=True)
    Path(out).with_name("lineage.json").write_text(json.dumps(trace, indent=1))
    lin.lineage.cache_clear()
    return out


def test_flag_parses_and_defaults_off():
    assert _parse([]).heldout_self is False
    assert _parse(["--heldout-self", "--init-from", "m.zip"]).heldout_self is True


@pytest.mark.parametrize("extra, flag", [
    (["--pool", "p=P", "--pool-lanes", "2"], "--pool"),
    (["--pool-lanes", "2"], "--pool-lanes"),
    (["--pool-mirror", "0.5"], "--pool-mirror"),
    (["--scripted", "firm", "--scripted-lanes", "2"], "--scripted"),
    (["--scripted-lanes", "2"], "--scripted-lanes"),
    (["--self-mirror", "0.5"], "--self-mirror"),
    (["--sight-pairs-pool-partner"], "--sight-pairs-pool-partner"),
    (["--allow-heldout"], "--allow-heldout")])
def test_refused_with_any_partner_setting(tree, extra, flag):
    args = _parse(["--init-from", tree["V"], "--heldout-self", *extra])
    with pytest.raises(SystemExit, match=f"refused with .*{flag}"):
        tp.check_heldout_self_args(args)
    with pytest.raises(SystemExit, match="--heldout-self"):
        tp.launch_trace(args, REG)


def test_refused_without_a_warm_start(tree):
    args = _parse(["--heldout-self"])
    with pytest.raises(SystemExit, match="needs --init-from"):
        tp.check_heldout_self_args(args)
    with pytest.raises(SystemExit, match="needs --init-from"):
        lin.check_self_only("", REG)


@pytest.mark.parametrize("who, why", [("VP", "met other roots"), ("Q", "met other roots")])
def test_refused_for_a_robot_that_has_met_others(tree, who, why):
    with pytest.raises(SystemExit, match=f"--heldout-self refused: .*{why}"):
        tp.launch_trace(_parse(["--init-from", tree[who], "--heldout-self"]), REG)


def test_refused_for_an_unresolved_or_self_pool_chain(tree):
    gone = _run(tree["root"], "U", seed=3, init_from="/h/runs/who-leads/nowhere/model.zip")
    with pytest.raises(SystemExit, match="cannot be traced"):
        lin.check_self_only(gone, REG)
    # practised with a copy of its own root: met only s1, but a partner in its chain
    sp = _run(tree["root"], "SP", seed=1, pool=f"x={OTHER}/X/model.zip")
    assert lin.lineage(sp)["met"] == ["s1"]
    with pytest.raises(SystemExit, match="practised with partners"):
        lin.check_self_only(sp, REG)


def test_without_the_flag_held_out_roots_are_still_refused(tree):
    for who in ("V", "B"):
        with pytest.raises(SystemExit, match="held-out stranger check failed"):
            tp.launch_trace(_parse(["--init-from", tree[who]]), REG)
    # and the default trace is what check_training gives, key for key
    args = _parse(["--init-from", tree["X"], "--pool", f"p={tree['P']}", "--pool-lanes", "1"])
    want = lin.check_training(tree["X"], [tree["P"]], REG)
    want["root"] = "s1"
    assert json.dumps(tp.launch_trace(args, REG)) == json.dumps(want)


def test_validation_root_generalist(tree):
    g = _convert(tree, tree["V"], "GV")
    rec = json.loads(Path(g).with_name("lineage.json").read_text())
    assert rec["root"] == "s50" and rec["met"] == ["s50"] and rec["checked"] is True
    assert rec["heldout_self"] is True and rec["partners"] == {}
    assert rec["val_roots_met"] == ["s50"] and rec["test_roots_met"] == []
    t = lin.lineage(g)
    assert t["root"] == "s50" and t["met"] == ["s50"] and t["val_exposure"] == ["s50"]
    # a later run that meets it is refused, as with s50 itself
    with pytest.raises(SystemExit, match=r"roots \['s50'\] are VALIDATION roots"):
        lin.check_training(g, [], REG)
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training(tree["X"], [g], REG)
    # val_suite / cross_eval: a learner against it is a validation-root stranger
    rec = vs.check_lineage("x", tree["X"], {"p": tree["P"]}, {"gv": g, "s5": tree["S5"]}, REG,
                           False)
    assert rec["relations"] == {"gv": "strangers", "s5": "strangers"}
    assert rec["stranger_val_root"] == {"gv": True, "s5": False}
    assert lin.pair_relation(lin.lineage(tree["X"]), t) == "strangers"
    assert lin.pair_relation(lin.lineage(tree["V"]), t) == "same root"
    # converted again (chained), and with the parent folder gone (lineage.json only)
    g2 = _convert(tree, g, "GV2")
    assert lin.lineage(g2)["root"] == "s50" and lin.lineage(g2)["met"] == ["s50"]
    shutil.rmtree(Path(tree["V"]).parent)
    shutil.rmtree(Path(g).parent)
    lin.lineage.cache_clear()
    t2 = lin.lineage(g2)
    assert t2["root"] == "s50" and t2["met"] == ["s50"] and t2["resolved"]
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training("", [g2], REG)
    rec = vs.check_lineage("x", tree["X"], {"p": tree["P"]}, {"gv2": g2}, REG, False)
    assert rec["stranger_val_root"] == {"gv2": True}


def test_test_root_generalist(tree):
    g = _convert(tree, tree["B"], "GB")
    rec = json.loads(Path(g).with_name("lineage.json").read_text())
    assert rec["root"] == "s52/512,512" and rec["met"] == ["s52/512,512"]
    assert rec["test_roots_met"] == ["s52/512,512"] and rec["val_roots_met"] == []
    assert rec["checked"] is True and rec["heldout_self"] is True
    assert lin.lineage(g)["root"] == "s52/512,512"
    with pytest.raises(SystemExit, match="TEST roots"):
        lin.check_training(g, [], REG)
    with pytest.raises(SystemExit, match="TEST roots"):
        lin.check_training(tree["X"], [g], REG)
    for kw in ({"robot": "gb", "spec": g, "pool": {"p": tree["P"]}, "strangers": {"s5": tree["S5"]}},
               {"robot": "x", "spec": tree["X"], "pool": {"p": tree["P"], "gb": g},
                "strangers": {"s5": tree["S5"]}},
               {"robot": "x", "spec": tree["X"], "pool": {"p": tree["P"]},
                "strangers": {"s5": tree["S5"], "gb": g}}):
        with pytest.raises(SystemExit, match="root s52/512,512 is a TEST root"):
            vs.check_lineage(kw["robot"], kw["spec"], kw["pool"], kw["strangers"], REG, False)


def test_a_train_root_is_accepted_too(tree):
    trace = tp.launch_trace(_parse(["--init-from", tree["X"], "--heldout-self"]), REG)
    assert trace["root"] == "s1" and trace["met"] == ["s1"] and trace["checked"] is True
    assert trace["test_roots_met"] == [] and trace["val_roots_met"] == []


@pytest.mark.parametrize("extra", [["--pool", "p=PM", "--pool-lanes", "1"],
                                   ["--scripted", "firm", "--scripted-lanes", "1"]])
def test_cli_refuses_before_writing_anything(tree, extra):
    """The real command line: refused before the output folder is made."""
    out = tree["root"] / "out"
    r = subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out),
                        "--init-from", tree["V"], "--heldout-self", "--lanes", "2", *extra],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--heldout-self is self-play" in r.stderr, r.stderr[-500:]
    assert not out.exists()


# ------------------------------------------------------------------------------------------------
# review heldout-r1: practice history that lineage() does not count, and the output folder
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cfg", [{"scripted": "firm", "scripted_lanes": 2},
                                 {"scripted_lanes": 2}, {"self_mirror": 0.5},
                                 {"pool_mirror": 0.5}, {"pool_lanes": 2},
                                 {"sight_pairs_pool_partner": True}])
def test_refused_for_a_chain_with_scripted_or_mirror_practice(tree, cfg):
    """lineage() sees only pool partners: a validation root trained with scripted lanes or a
    mirror resolves as met only itself, partners none, but is refused."""
    m = _run(tree["root"], "VS", seed=50, **cfg)
    t = lin.lineage(m)
    assert t["met"] == ["s50"] and t["partners"] == [] and t["resolved"]
    with pytest.raises(SystemExit, match=r"VS trained with partners \(" + list(cfg)[0]):
        tp.launch_trace(_parse(["--init-from", m, "--heldout-self"]), REG)
    # further up the chain too: a plain continuation of it
    c = _run(tree["root"], "VSc", seed=50, init_from=f"{OTHER}/VS/model.zip")
    with pytest.raises(SystemExit, match="VS trained with partners"):
        lin.check_self_only(c, REG)
    # the flag-off check is unchanged: lineage() and check_training as before (refused as s50)
    with pytest.raises(SystemExit, match="VALIDATION roots"):
        lin.check_training(c, [], REG)


def test_cut_off_chain_needs_a_heldout_self_record(tree):
    """A same-root pool chain whose ancestor's cmd.txt is gone: the check_training record of
    the continuation does not keep the practice history, so it is refused (fail closed)."""
    sp = _run(tree["root"], "SP", seed=1, pool=f"x={OTHER}/X/model.zip")
    y = _run(tree["root"], "Y", seed=1, init_from=f"{OTHER}/SP/model.zip")
    Path(y).with_name("lineage.json").write_text(
        json.dumps({**lin.check_training(y, [], REG), "root": "s1"}))
    with pytest.raises(SystemExit, match="SP trained with partners"):
        lin.check_self_only(y, REG)
    Path(sp).with_name("cmd.txt").unlink()
    lin.lineage.cache_clear()
    assert lin.lineage(y)["met"] == ["s1"] and lin.lineage(y)["partners"] == []
    with pytest.raises(SystemExit, match="not on this host .* no --heldout-self lineage.json"):
        lin.check_self_only(y, REG)
    # no cmd.txt at all and a non-heldout record: refused too
    Path(y).with_name("cmd.txt").unlink()
    lin.lineage.cache_clear()
    with pytest.raises(SystemExit, match="no readable cmd.txt and no --heldout-self"):
        lin.check_self_only(y, REG)
    # a forged-looking record that met a partner does not vouch either
    z = _run(tree["root"], "Z", seed=1, init_from=f"{OTHER}/gone/model.zip")
    Path(z).with_name("lineage.json").write_text(json.dumps(
        {"root": "s1", "met": ["s1"], "checked": True, "heldout_self": True,
         "partners": {"p": "s1"}}))
    lin.lineage.cache_clear()
    with pytest.raises(SystemExit, match="no --heldout-self lineage.json"):
        lin.check_self_only(z, REG)


def test_cut_off_chain_with_a_heldout_self_record_is_accepted(tree):
    g = _convert(tree, tree["X"], "GX")
    shutil.rmtree(Path(tree["X"]).parent)
    lin.lineage.cache_clear()
    assert lin.self_play_history(g) == []
    assert lin.check_self_only(g, REG)["met"] == ["s1"]


def test_needs_a_new_or_empty_output_folder(tree):
    """Into an ancestor's folder the chain would read A -> B -> A; into another run's folder its
    checkpoints would be relabelled. Flag off: no such rule (unchanged)."""
    b = _convert(tree, tree["V"], "B50")
    anc = str(Path(tree["V"]).parent)
    for out in (anc, str(Path(tree["X"]).parent)):
        a = _parse(["--init-from", b, "--heldout-self"])
        a.output_dir = out
        with pytest.raises(SystemExit, match="needs a new or empty --output-dir"):
            tp.check_heldout_self_args(a)
    empty = tree["root"] / "empty"
    empty.mkdir()
    for out in (str(empty), str(tree["root"] / "new")):
        a = _parse(["--init-from", b, "--heldout-self"])
        a.output_dir = out
        tp.check_heldout_self_args(a)
    a = _parse(["--init-from", tree["X"]])
    a.output_dir = str(Path(tree["P"]).parent)
    tp.check_heldout_self_args(a)  # flag off: not this check's business


def test_cli_refuses_an_ancestor_folder(tree):
    b = _convert(tree, tree["V"], "B50c")
    vdir = Path(tree["V"]).parent
    before = {f.name: f.read_bytes() for f in vdir.iterdir()}
    r = subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(vdir),
                        "--init-from", b, "--heldout-self", "--lanes", "2"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "needs a new or empty --output-dir" in r.stderr, r.stderr[-500:]
    assert {f.name: f.read_bytes() for f in vdir.iterdir()} == before


# ------------------------------------------------------------------------------------------------
# review heldout-r2: model links, and reserving the output folder
# ------------------------------------------------------------------------------------------------


def _link_cases(tree, how):
    """A clean s11 run folder whose model is in fact B's (s52, a test root)."""
    d = Path(_run(tree["root"], "L11", seed=11)).parent
    (d / "model.zip").unlink()
    if how == "symlink":
        (d / "model.zip").symlink_to(tree["B"])
    else:
        import os
        os.link(tree["B"], d / "model.zip")
    return str(d / "model.zip")


@pytest.mark.parametrize("how, why", [("symlink", "is a symlink"), ("hardlink", "hard links")])
def test_refused_for_a_model_that_is_not_its_run_folders_own(tree, how, why):
    m = _link_cases(tree, how)
    assert lin.lineage(m)["root"] == "s11"  # what the metadata at the link says
    with pytest.raises(SystemExit, match=f"not be its run folder's own model: .*{why}"):
        tp.launch_trace(_parse(["--init-from", m, "--heldout-self"]), REG)


def test_refused_for_linked_metadata_or_an_ancestor_link(tree):
    # cmd.txt linked from a clean run into a folder holding another model
    d = Path(_run(tree["root"], "M", seed=11)).parent
    (d / "cmd.txt").unlink()
    (d / "cmd.txt").symlink_to(Path(tree["P"]).with_name("cmd.txt"))
    with pytest.raises(SystemExit, match="cmd.txt is a symlink"):
        lin.check_self_only(str(d / "model.zip"), REG)
    # an ancestor's model is a link to a scripted-trained run's: hidden history
    _run(tree["root"], "SC", seed=11, scripted="firm", scripted_lanes=2)
    a = Path(_run(tree["root"], "A11", seed=11)).parent
    (a / "model.zip").unlink()
    (a / "model.zip").symlink_to(tree["root"] / "runs" / "who-leads" / "SC" / "model.zip")
    c = _run(tree["root"], "C11", seed=11, init_from=f"{OTHER}/A11/model.zip")
    assert lin.lineage(c)["met"] == ["s11"] and lin.lineage(c)["partners"] == []
    with pytest.raises(SystemExit, match="A11/model.zip may not be .*is a symlink"):
        lin.check_self_only(c, REG)
    # a run folder that is a link
    (tree["root"] / "runs" / "who-leads" / "RL").symlink_to(Path(tree["P"]).parent)
    with pytest.raises(SystemExit, match="RL is a symlink"):
        lin.check_self_only(str(tree["root"] / "runs" / "who-leads" / "RL" / "model.zip"), REG)


def _args_out(tree, out):
    a = _parse(["--init-from", tree["X"], "--heldout-self"])
    a.output_dir = str(out)
    return a


def test_claim_reserves_the_output_folder(tree):
    new = tree["root"] / "deep" / "new"
    tp.claim_heldout_output(_args_out(tree, new))
    assert sorted(x.name for x in new.iterdir()) == [tp.HELDOUT_CLAIM]
    # a second launch that passed the new-or-empty check before the first claimed it
    with pytest.raises(SystemExit, match="claimed by another launch"):
        tp.claim_heldout_output(_args_out(tree, new))
    empty = tree["root"] / "empty"
    empty.mkdir()
    tp.claim_heldout_output(_args_out(tree, empty))
    with pytest.raises(SystemExit, match="claimed by another launch"):
        tp.claim_heldout_output(_args_out(tree, empty))
    # filled by something else between the check and the claim
    late = tree["root"] / "late"
    late.mkdir()
    (late / "cmd.txt").write_text("x")
    with pytest.raises(SystemExit, match=r"already holds \['cmd.txt'\]"):
        tp.claim_heldout_output(_args_out(tree, late))
    assert sorted(x.name for x in late.iterdir()) == ["cmd.txt"]  # this attempt's claim removed


@pytest.mark.parametrize("flag", [False, True])
def test_main_claims_only_with_the_flag(tree, monkeypatch, flag):
    """main up to the first environment: the claim file exists with --heldout-self, and flag off
    nothing is claimed (the folder holds what it held before)."""
    class Stop(Exception):
        pass

    def stop(*_a, **_k):
        raise Stop

    out = tree["root"] / f"out_{flag}"
    monkeypatch.setattr(tp, "make_vec_env", stop)
    monkeypatch.setattr(tp, "warm_start_normalizer", lambda a: None)
    argv = ["train_ppo", "--output-dir", str(out), "--init-from", tree["X"], "--lanes", "2"]
    monkeypatch.setattr(sys, "argv", argv + (["--heldout-self"] if flag else []))
    with pytest.raises(Stop):
        tp.main()
    names = sorted(x.name for x in out.iterdir())
    assert (tp.HELDOUT_CLAIM in names) is flag
    assert {"cmd.txt", "lineage.json", "checkpoints"} <= set(names)


# ------------------------------------------------------------------------------------------------
# review heldout-r3: a refused startup leaves no claim
# ------------------------------------------------------------------------------------------------


def test_refused_startup_leaves_no_claim_and_a_retry_works(tree, monkeypatch):
    """The real command line with a source that has no vecnormalize.pkl: refused at the
    warm-start normalizer, before the claim, so the folder is not left claimed; once the source
    is usable the retry claims it, and after run output exists the claim stays."""
    out = tree["root"] / "retry"
    cmd = [sys.executable, str(Path(tp.__file__)), "--output-dir", str(out),
           "--init-from", tree["X"], "--heldout-self", "--lanes", "2"]
    for _ in range(2):  # the retry is refused for the same reason, not as a nonempty folder
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode != 0 and "nonempty" not in r.stderr and "already holds" not in \
            r.stderr and "claimed" not in r.stderr, r.stderr[-500:]
        assert not out.exists() or not any(out.iterdir())

    class Stop(Exception):
        pass

    def stop(*_a, **_k):
        raise Stop

    monkeypatch.setattr(tp, "make_vec_env", stop)
    monkeypatch.setattr(tp, "warm_start_normalizer", lambda a: None)
    monkeypatch.setattr(sys, "argv", ["train_ppo", *cmd[2:]])
    with pytest.raises(Stop):
        tp.main()
    assert tp.HELDOUT_CLAIM in {x.name for x in out.iterdir()}
    with pytest.raises(SystemExit, match="needs a new or empty --output-dir"):
        tp.main()  # run output exists: the claim stays and the retry cannot relabel it
    assert tp.HELDOUT_CLAIM in {x.name for x in out.iterdir()}
