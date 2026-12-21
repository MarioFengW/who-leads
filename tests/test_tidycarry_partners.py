"""Scripted partners (partners.py), the held-out stranger rule (lineage.py) and scripted lanes in
train_ppo's workers."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.partners import STYLES, Scripted
from who_leads.envs.tidycarry.scene import Scene, test_scenes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import lineage as lin  # noqa: E402
import train_ppo as tp  # noqa: E402

CLEAR = Scene("T1", 5, (14.0, 10.0), (), (), (3.0, 5.0), 0.0, (9.0, 5.0), 45.0)


def trip(styles, scene, seed=0, sides=None, steps=1125):
    env = TidyCarryEnv("T1", Params())
    env.reset(scene=scene)
    rng = np.random.default_rng(seed)
    robots = [Scripted(s) for s in styles]
    for i, r in enumerate(robots):
        r.reset(env, i, rng)
        if sides:
            r.side = sides[i]
    start = env.raw_state()["bar_pos"][:2].copy()
    for _ in range(steps):
        *_, term, trunc, info = env.step(np.stack([r.act(env) for r in robots]))
        if term or trunc:
            break
    moved = float(np.hypot(*(env.raw_state()["bar_pos"][:2] - start)))
    return info["outcome"], moved, robots


@pytest.mark.parametrize("styles", [("firm", "easy"), ("easy", "firm"), ("firm", "firm")])
def test_a_leader_carries_on_a_clear_floor(styles):
    outcome, _, _ = trip(styles, CLEAR, sides=(1, 1))
    assert outcome == "success"


def test_two_followers_go_nowhere():
    """Nobody leads: in 10 s the bar only drifts on sensor noise (a leader covers ~3 m)."""
    outcome, moved, _ = trip(("easy", "easy"), CLEAR, steps=250)
    assert moved < 1.0


def test_wrong_partner_heads_for_its_own_spot():
    outcome, moved, robots = trip(("wrong", "easy"), CLEAR, steps=500)
    assert outcome != "success" and moved > 1.0
    assert np.hypot(*(robots[0].wrong_spot - np.asarray(CLEAR.goal))) >= 2.0 - 1e-9


def test_mild_gives_up_when_pulled_the_other_way():
    """Firm (left) against mild (right) round a post: the mild one gives way, they get through."""
    sc = next(s for s in test_scenes("T1", 32, key=3) if s.meta and s.meta.get("line_blocked"))
    outcome, _, robots = trip(("firm", "mild"), sc, sides=(1, -1))
    assert robots[1].gave_up and outcome == "success"


def test_firm_partners_on_opposite_sides_fight():
    sc = next(s for s in test_scenes("T1", 32, key=3) if s.meta and s.meta.get("line_blocked"))
    outcome, _, _ = trip(("firm", "firm"), sc, sides=(1, -1))
    assert outcome in ("detach", "collision")


def test_unknown_style_is_refused():
    with pytest.raises(ValueError):
        Scripted("bossy")
    assert set(STYLES) == {"easy", "firm", "wrong", "mild", "changer", "parker", "offby",
                           "deform"}


# --- lineage and the held-out rule ---------------------------------------------------------


def _run(root: Path, name: str, **cfg) -> Path:
    d = root / "runs" / "who-leads" / name
    d.mkdir(parents=True)
    cfg = {"output_dir": f"/somewhere/else/runs/who-leads/{name}", "seed": 1, "net": "256,256",
           "reader": 0, "init_from": "", "pool": "", **cfg}
    (d / "cmd.txt").write_text("train_ppo ...\n" + json.dumps(cfg))
    return d / "model.zip"


@pytest.fixture
def tree(tmp_path):
    lin.lineage.cache_clear()
    other = "/host-b/x/runs/who-leads"  # paths written on another host
    a = _run(tmp_path, "A", seed=3)
    _run(tmp_path, "B", seed=7, init_from=f"{other}/A/model.zip")
    c = _run(tmp_path, "C", init_from=f"{other}/B/checkpoints/model_5_steps.zip",
             pool=f"d={other}/D/model.zip")
    d = _run(tmp_path, "D", seed=9)
    e = _run(tmp_path, "E", seed=3)  # same seed as A: identical initial weights
    yield {"A": str(a), "C": str(c), "D": str(d), "E": str(e), "root": tmp_path}
    lin.lineage.cache_clear()


def test_lineage_follows_warm_starts_and_partners(tree):
    t = lin.lineage(tree["C"])
    assert t["chain"] == ["C", "B", "A"] and t["root"] == "s3" and t["met"] == ["s3", "s9"]
    assert lin.lineage(tree["E"])["root"] == "s3"  # same seed -> same root


def test_pair_relations(tree):
    c, d, e = (lin.lineage(tree[k]) for k in ("C", "D", "E"))
    assert lin.pair_relation(c, e) == "same root"
    assert lin.pair_relation(c, d) == "met" and lin.pair_relation(d, c) == "met"
    assert lin.pair_relation(d, e) == "strangers"
    assert lin.pair_relation(c, None) == "scripted"


def test_training_that_meets_a_test_root_is_refused(tree):
    reg = {"test_roots": ["s9"], "train_roots": ["s3"]}
    with pytest.raises(SystemExit, match="s9"):
        lin.check_training(tree["C"], [], reg)  # through the warm start's practice partner
    with pytest.raises(SystemExit, match="s9"):
        lin.check_training("", [tree["D"]], reg)  # as a partner
    assert lin.check_training(tree["A"], [tree["E"]], reg)["met"] == ["s3"]


def test_untraceable_provenance_fails_closed(tree):
    """A copied model with no cmd.txt (and no index entry) is unknown: refused as a partner or
    warm start, recorded with allow=True, and never labelled strangers."""
    reg = {"test_roots": ["s9"], "train_roots": ["s3"]}
    copy = tree["root"] / "elsewhere" / "copied"
    copy.mkdir(parents=True)
    m = str(copy / "model.zip")
    t = lin.lineage(m)
    assert t["root"].startswith("unknown:") and not t["resolved"]
    with pytest.raises(SystemExit, match="cannot be traced"):
        lin.check_training("", [m], reg)
    with pytest.raises(SystemExit, match="cannot be traced"):
        lin.check_training(m, [], reg)
    lost = _run(tree["root"], "G", seed=4, pool=f"x={copy}/model.zip")  # ancestor's partner
    child = _run(tree["root"], "H", init_from=str(lost))
    with pytest.raises(SystemExit, match="cannot be traced"):
        lin.check_training(str(child), [], reg)
    report = lin.check_training(m, [tree["D"]], reg, allow=True)
    assert report["checked"] is False and report["test_roots_met"] == ["s9"]
    assert report["unresolved"] == [t["root"]] and report["init_from"]["root"] == t["root"]
    assert lin.pair_relation(t, lin.lineage(tree["A"])) == "unresolved"


def test_allow_records_the_real_root_of_a_held_out_warm_start(tree):
    reg = {"test_roots": ["s9"], "train_roots": []}
    report = lin.check_training(tree["D"], [], reg, allow=True)
    assert report["init_from"]["root"] == "s9" and report["test_roots_met"] == ["s9"]


def test_seed_root_is_canonical():
    assert lin.seed_root({"seed": 6, "net": "256, 256"}) == lin.seed_root({"seed": 6}) == "s6"
    assert lin.seed_root({"seed": "6", "net": " 128,64 ", "reader": 5}) == "s6/128,64/r5"
    assert lin.seed_root({"seed": 6, "net": "256,256", "reader": 0}) == "s6"
    adaptive = {"seed": 6, "reader": 5, "reader_long": 5, "guess_coef": 0.5}
    assert lin.seed_root(adaptive) == "s6/r5/L5/g"
    assert lin.seed_root({"seed": 6, "reader_long": 0, "guess_coef": 0.0}) == "s6"


def test_missing_ancestor_uses_its_recorded_lineage(tree):
    gone = _run(tree["root"], "F", init_from="/h/runs/who-leads/missing/model.zip").parent
    (gone / "lineage.json").write_text(json.dumps({"root": "s42", "met": ["s5"]}))
    t = lin.lineage(str(gone / "model.zip"))
    assert t["root"] == "s42" and t["met"] == ["s42", "s5"]


def test_old_unchecked_bypass_record_is_ignored(tree, monkeypatch):
    """A record written by the old --allow-heldout ({"note": ..., "root": seed root}) is not the
    real ancestry: the copy follows its ancestor (index here) or is unresolved."""
    reg = {"test_roots": ["s6"], "train_roots": ["s1"]}
    legacy = {"note": "--allow-heldout: not checked", "root": "s1"}
    copy = _run(tree["root"], "copyG", init_from="/h/runs/who-leads/_init/v3n2src/line6r/m.zip")
    (copy.parent / "lineage.json").write_text(json.dumps(legacy))
    index = {"_init/v3n2src/line6r": {"root": "s6", "met": ["s6"]}}
    monkeypatch.setattr(lin, "_index", lambda: index)
    assert lin.lineage(str(copy))["root"] == "s6"
    with pytest.raises(SystemExit):
        lin.check_training("", [str(copy)], reg)
    lin.lineage.cache_clear()
    monkeypatch.setattr(lin, "_index", dict)
    t = lin.lineage(str(copy))
    assert not t["resolved"] and t["root"].startswith("unknown:")
    with pytest.raises(SystemExit, match="cannot be traced"):
        lin.check_training(str(copy), [], reg)


# --- scripted lanes in train_ppo ------------------------------------------------------------


def _args(**kw):
    a = argparse.Namespace(lanes=4, pool="", pool_lanes=0, scripted="", scripted_lanes=0,
                           pool_mirror=0.0)
    vars(a).update(kw)
    return a


@pytest.mark.parametrize("bad", [
    dict(scripted="firm:0,easy:0", scripted_lanes=2), dict(scripted="firm:-1", scripted_lanes=1),
    dict(scripted="firm:nan", scripted_lanes=1), dict(scripted="firm:inf", scripted_lanes=1),
    dict(scripted="firm:x", scripted_lanes=1), dict(scripted="firm", scripted_lanes=0),
    dict(scripted_lanes=2), dict(pool="x=m.zip", pool_lanes=-1, scripted="firm", scripted_lanes=2),
    dict(pool="x=m.zip", pool_lanes=3, scripted="firm", scripted_lanes=2),
    dict(pool_mirror=1.5), dict(pool_mirror=float("nan")), dict(lanes=0)])
def test_bad_partner_settings_are_refused_before_workers(bad):
    with pytest.raises(SystemExit):
        tp.check_partner_args(_args(**bad))


def test_huge_weights_do_not_overflow():
    spec = tp.scripted_spec(_args(scripted="firm:1e308,easy:1e308", scripted_lanes=2))
    p = tp.normalized([w for _, w in spec], "--scripted")
    assert np.allclose(p, [0.5, 0.5])
    assert np.allclose(tp.parse_scenes("T1:1e308,T1e:1e308")[1], [0.5, 0.5])
    with pytest.raises(SystemExit):
        tp.parse_scenes("T1:0,T1e:0")


def test_all_partner_lanes_stay_allowed():
    tp.check_partner_args(_args(pool="x=m.zip", pool_lanes=4))
    tp.check_partner_args(_args(pool="x=m.zip", pool_lanes=9))  # more than lanes: all pool
    tp.check_partner_args(_args(pool="x=m.zip", pool_lanes=2, scripted="firm", scripted_lanes=2))
    assert tp.transitions_per_step(_args(pool="x=m.zip", pool_lanes=4)) == 4


def test_lane_kinds_and_transition_count():
    a = _args(pool="x=m.zip", pool_lanes=1, scripted="firm,easy:2", scripted_lanes=2)
    assert [tp.lane_kind(a, i) for i in range(4)] == ["pool", "scripted", "scripted", "self"]
    assert tp.transitions_per_step(a) == 1 + 1 + 1 + 2
    assert tp.scripted_spec(a) == [("firm", 1.0), ("easy", 2.0)]
    assert [tp.lane_kind(_args(scripted_lanes=2), i) for i in range(2)] == ["self", "self"]


def test_scripted_lane_plays_whole_trips():
    """One scripted lane through _worker_body with a fake pipe: the learner gets one seat, and
    finished trips are counted under <kind>@s:<style>."""
    cap = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *x, **k):
        cap["a"] = orig(self, ["--output-dir", "/unused", "--lanes", "4", "--scenes", "T1",
                               "--scripted", "firm,easy", "--scripted-lanes", "2"])
        raise SystemExit

    argparse.ArgumentParser.parse_args = grab
    try:
        tp.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    a = cap["a"]
    sent = []

    class Conn:
        def __init__(self):
            self.n = 0

        def recv(self):
            self.n += 1
            if self.n > 1500:
                raise EOFError
            return ("reset", None) if self.n == 1 else ("step", np.zeros((1, 3), np.float32))

        def send(self, x):
            sent.append(x)

    partners = [(f"s:{s}", Scripted(s), w) for s, w in tp.scripted_spec(a)]
    with pytest.raises(EOFError):
        tp._worker_body(Conn(), 0, a, partners)
    assert sent[0].shape == (1, tp.policy_obs_dim(0))
    kinds = [x[4]["kind"] for x in sent[1:] if x[4]]
    assert kinds and all(k in ("T1@s:firm", "T1@s:easy") for k in kinds)


# --- sweep_checkpoints.sh picks the best checkpoint by the training mix -------------------------


def _sweep_pick(run: Path) -> str:
    text = (Path(__file__).parents[1] / "scripts/tidycarry/sweep_checkpoints.sh").read_text()
    body = text.split('best=$("$VENV_PY" - "$R/$id" <<\'EOF\'\n', 1)[1].split("\nEOF\n", 1)[0]
    out = subprocess.run([sys.executable, "-c", body, str(run)], capture_output=True, text=True,
                         check=True)
    return out.stdout.strip()


@pytest.mark.parametrize("scenes", ["T1:1e308,T4:1e308", "T1:1e308,T1e:1e308,T4:1", "T1:0.4,T4"])
def test_sweep_pick_survives_huge_scene_weights(tmp_path, scenes):
    (tmp_path / "cmd.txt").write_text("train_ppo ...\n" + json.dumps({"scenes": scenes}))
    for name, outcome in (("model", "success"), ("model_5_steps", "timeout")):
        d = tmp_path / "ck" / name
        d.mkdir(parents=True)
        rows = [{"kind": k, "outcome": outcome} for k in ("T1", "T4")]
        (d / "trips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _sweep_pick(tmp_path) == "model"
    scores = json.loads((tmp_path / "best.json").read_text())["scores"]
    assert scores == {"model": 1.0, "model_5_steps": 0.0}
