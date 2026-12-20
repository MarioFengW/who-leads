"""informed_lead.py on a small synthetic H1 matrix and self-play files."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import informed_lead as il  # noqa: E402

X, S, Y = "/runs/X/model.zip", "/runs/S/checkpoints/model_10_steps.zip", "/runs/Y/model.zip"


SPEC = {"rules": "spec", "scenes": "spec"}


def trip(a, b, seed, side, blocked=True, outcome="timeout", kind="T1", **kw):
    return {"a": a, "b": b, "kind": kind, "seed": seed, "post_side": side, "blocked": blocked,
            "outcome": outcome, **kw}


def seats(**kw):
    return {"key": 8, "meta": {**SPEC, "sight": {"seats": {
        name: {"range": r, "mirror": m, "model": path} for name, (path, m, r) in kw.items()}}}}


@pytest.fixture
def files(tmp_path):
    # X's own self-play in a cross_eval file with sight seats (x4 is the unprefixed seat)
    x_self = {**seats(x=(X, False, None), x0=(X, False, 0.0), xm=(X, True, None)),
              "trips": [trip("x", "x", 1, "left"), trip("x", "x", 2, "left"),
                        trip("x", "x", 3, "right"), trip("x", "x", 4, "not_reached"),
                        trip("x", "x", 5, "left"), trip("x", "x", 5, "right"),  # conflict
                        trip("x", "x", 6, "left", blocked=False),
                        trip("x0", "x0", 7, "left"),  # blind: not a habit
                        trip("xm", "xm", 8, "left")]}  # mirrored: not a habit
    # S's in a val_suite file (the cross_eval result inside; names from "models")
    s_self = {"robot": "s", "key": 8, "models": {"robot": S, "pool": {}, "stranger": {"y": Y}},
              "cross_eval": {"key": 8, "meta": SPEC, "trips": [
                  trip("s", "s", 1, "right"), trip("s", "s", 2, "left"),
                  trip("s", "s", 3, "left"), trip("s", "s", 4, "right")]}}
    # Y's in a plain cross_eval file: needs --alias
    y_self = {"key": 8, "meta": SPEC, "trips": [trip("yy", "yy", 1, "left"),
                                     trip("zz", "zz", 1, "right")]}  # zz: not named
    h1 = {**seats(x4=(X, False, 4.0), x0=(X, False, 0.0), s0=(S, False, 0.0),
                  s4=(S, False, None), mx0=(X, True, 0.0), firm=(None, False, None)),
          "trips": [
              # X informed (4 m) with a blind S; habits disagree on 1 (X left, S right)
              trip("x4", "s0", 1, "left", outcome="success", seat_ranges=[4.0, 0.0],
                   informed_seat=0, lead_share=0.8, post_collision=False),
              trip("s0", "x4", 1, "right", outcome="collision", seat_ranges=[0.0, 4.0],
                   informed_seat=1, lead_share=0.4, post_collision=True),
              trip("x4", "s0", 2, "left", seat_ranges=[4.0, 0.0], informed_seat=0),  # agree
              trip("x4", "s0", 3, "not_reached", seat_ranges=[4.0, 0.0], informed_seat=0),
              trip("x4", "s0", 4, "left", seat_ranges=[4.0, 0.0], informed_seat=0),  # no habit
              # X blind with S sighted (rules' range): S informed, the bar goes S's way
              trip("x0", "s4", 3, "left", seat_ranges=[0.0, 4.0], informed_seat=1,
                   lead_share=0.9),
              # X with its blind mirror: the mirror's habit is X's flipped
              trip("x4", "mx0", 1, "left", outcome="success", seat_ranges=[4.0, 0.0],
                   informed_seat=0, lead_share=0.7),
              trip("x0", "x4", 1, "left", seat_ranges=[0.0, 4.0], informed_seat=1,
                   lead_share=0.6),
              trip("x4", "firm", 1, "left", seat_ranges=[4.0, 4.0], informed_seat=None),
          ]}
    paths = {}
    for name, doc in (("x", x_self), ("s", s_self), ("y", y_self), ("h1", h1)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(doc))
    return paths


def test_robot_names():
    assert il.robot_id(X) == "X" and il.robot_id(S) == "S@10"


def k(seed, kind="T1", rules="spec", scenes="spec", key=8):
    return (kind, rules, scenes, key, seed)


def test_habits(files):
    docs = [json.loads(files[n].read_text()) for n in ("x", "s", "y")]
    h = il.habits(docs, {"yy": "Y"})
    assert h["X"] == {k(1): "left", k(2): "left", k(3): "right"}
    assert h["S@10"] == {k(1): "right", k(2): "left", k(3): "left", k(4): "right"}
    assert h["Y"] == {k(1): "left"}  # zz is not named: a plain file's seat may be mirrored
    assert il.habits(docs[2:], {}) == {}


def test_a_plain_file_seat_is_used_only_when_named(files):
    doc = json.loads(files["y"].read_text())
    assert set(il.seat_table(doc, {"yy": "Y"})) == {"yy"}
    assert il.habits([doc], {"zz": "Z"}) == {"Z": {k(1): "right"}}


def test_an_alias_never_renames_a_seat_with_a_path(files):
    """x4 is X by the H1 file's path: an alias naming it as another robot is refused, in the H1
    file as in a self-play file with paths; an alias that agrees is harmless."""
    base = ["--h1", str(files["h1"]), "--self", str(files["x"]), str(files["s"])]
    with pytest.raises(SystemExit, match="aliases name seats of plain files only"):
        il.main([*base, "--alias", "x4=Other"])
    with pytest.raises(SystemExit, match="aliases name seats of plain files only"):
        il.main([*base, "--alias", "s=Other"])  # the val_suite file's X is S@10
    same = il.main([*base, "--alias", "x4=X"])
    assert same == il.main(base)


def test_habits_do_not_cross_kinds_or_layouts(files, tmp_path):
    """The same seeds on T4 or on the historical layout are other scenes: their habits are not
    used for T1 spec trips, and an H1 file with no matching self-play is refused."""
    x = json.loads(files["x"].read_text())
    other = []
    for kind, scenes in (("T4", "spec"), ("T1", "historical")):
        doc = json.loads(json.dumps(x))
        doc["meta"]["scenes"] = scenes
        for t in doc["trips"]:  # every side flipped
            t["kind"], t["post_side"] = kind, il.FLIP.get(t["post_side"], t["post_side"])
        other.append(doc)
    h = il.habits(other + [json.loads(files["s"].read_text())], {})
    assert k(1, "T4") in h["X"] and k(1, scenes="historical") in h["X"] and k(1) not in h["X"]
    paths = []
    for i, doc in enumerate(other):
        paths.append(tmp_path / f"o{i}.json")
        paths[-1].write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="no self-play on the H1 scenes"):
        il.main(["--h1", str(files["h1"]), "--self", *map(str, paths)])
    # with X's T1 spec self-play too, the flipped habits change nothing
    mixed = il.main(["--h1", str(files["h1"]), "--self", str(files["x"]), str(files["s"]),
                     *map(str, paths)])
    assert mixed == il.main(["--h1", str(files["h1"]), "--self", str(files["x"]),
                             str(files["s"])])
    no_layout = tmp_path / "nl.json"
    no_layout.write_text(json.dumps({**x, "meta": {"sight": x["meta"]["sight"]}}))
    with pytest.raises(SystemExit, match="meta.rules"):
        il.main(["--h1", str(files["h1"]), "--self", str(no_layout)])


def test_table(files, capsys):
    out = il.main(["--h1", str(files["h1"]), "--self", str(files["x"]), str(files["s"]),
                   str(files["y"]), "--alias", "yy=Y"])
    got = {(r["robot"], r["pair_type"]): r for r in out}
    assert set(got) == {("X", "other 4+0"), ("S@10", "other 0+4"), ("X", "other 0+4"),
                        ("S@10", "other 4+0"),("X", "mirror 4+0"), ("X", "self 0+4")}
    x40 = got[("X", "other 4+0")]
    assert (x40["trips"], x40["success"], x40["post_collisions"]) == (5, 1, 1)
    # disagreeing: seed 1 twice and seed 3 (not reached); seed 2 agrees, seed 4 has no X habit
    assert (x40["disagree"], x40["reached"], x40["informed_wins"]) == (3, 2, 1)
    assert x40["informed_win_share"] == 0.5
    assert x40["lead_share_mean"] == 0.6 and x40["lead_share_n"] == 2
    assert {k: got[("S@10", "other 0+4")][k] for k in ("trips", "disagree", "informed_wins")} \
        == {"trips": 5, "disagree": 3, "informed_wins": 1}
    x04 = got[("X", "other 0+4")]
    assert (x04["disagree"], x04["reached"], x04["informed_wins"]) == (1, 1, 1)  # S's way
    m = got[("X", "mirror 4+0")]
    assert (m["disagree"], m["reached"], m["informed_wins"], m["lead_share_mean"]) == \
        (1, 1, 1, 0.7)
    s = got[("X", "self 0+4")]
    assert (s["disagree"], s["informed_win_share"], s["lead_share_mean"]) == (0, None, 0.6)
    text = capsys.readouterr().out
    assert "1/2 (50%) of 3" in text and "habits" in text
    only = il.main(["--h1", str(files["h1"]), "--self", str(files["x"]), str(files["s"]),
                    "--focus", "S@10", "--json", str(files["h1"].with_name("o.json"))])
    assert {r["robot"] for r in only} == {"S@10"}
    assert json.loads(files["h1"].with_name("o.json").read_text()) == only


def test_refusals(files, tmp_path):
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"key": 8, "meta": SPEC, "trips": []}))
    with pytest.raises(SystemExit, match="meta.sight"):
        il.main(["--h1", str(plain), "--self", str(files["x"])])
    with pytest.raises(SystemExit, match="NAME=ROBOT"):
        il.main(["--h1", str(files["h1"]), "--self", str(files["x"]), "--alias", "yy"])


def test_post_collision_of_older_rows():
    assert il._post_collision({"outcome": "collision", "bumped": ["bar/obstacle_0"]})
    assert not il._post_collision({"outcome": "collision", "bumped": ["arena_1/bar"]})
    assert not il._post_collision({"outcome": "collision", "bumped": ["bar/obstacle_0"],
                                   "post_collision": False})


def test_self_play_on_another_key_is_refused(files, tmp_path):
    """Same kind and layout, wrong key (self-play on the default test key 7, H1 on the picking key
    8): the seeds name other scenes, so the files are refused rather than giving a table with no
    disagreement. Also refused: a robot (S) missing self-play on some blocked H1 scene, and a file
    without a key."""
    def moved(name, key, drop=()):
        doc = json.loads(files[name].read_text())
        res = doc.get("cross_eval", doc)
        doc["key"] = res["key"] = key
        res["trips"] = [t for t in res["trips"] if t["seed"] not in drop]
        out = tmp_path / f"{name}{key}{len(drop)}.json"
        out.write_text(json.dumps(doc))
        return str(out)

    h1 = str(files["h1"])
    with pytest.raises(SystemExit, match=r"no self-play on the H1 scenes .*X \(8 of 8 blocked trips\)"):
        il.main(["--h1", h1, "--self", moved("x", 7), str(files["s"])])
    with pytest.raises(SystemExit, match=r"for: S@10 \(2 of 6 blocked trips\);"):
        il.main(["--h1", h1, "--self", str(files["x"]), moved("s", 8, drop=(3,))])
    nokey = json.loads(files["x"].read_text())
    del nokey["key"]
    path = tmp_path / "nokey.json"
    path.write_text(json.dumps(nokey))
    with pytest.raises(SystemExit, match="no scene key"):
        il.main(["--h1", h1, "--self", str(path), str(files["s"])])
    # self-play on the scenes that never reached the post (X, seed 4) is not missing self-play
    _, played = il.self_play([json.loads(files["x"].read_text())], {})
    assert k(4) in played["X"] and k(4) not in il.habits([json.loads(files["x"].read_text())], {})["X"]
