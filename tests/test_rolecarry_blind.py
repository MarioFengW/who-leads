"""The blind human pilot's logic (src/who_leads/rolecarry/blind.py), without a window."""

import json
from collections import Counter

import pytest

from who_leads.rolecarry.blind import MAPS, PARTNERS, QUESTIONS, BlindRun, schedule
from who_leads.rolecarry.demo3d import Demo3DSession, KeyInput, load_preset_scene


def test_schedule_is_balanced():
    firsts = Counter()
    for n in range(1, 7):
        g = schedule(n)
        assert g[0].practice and not any(x.practice for x in g[1:])
        assert len(g) == 7
        assert Counter((x.partner, x.map) for x in g[1:]) == {
            (p, m): 1 for p in PARTNERS for m in MAPS
        }
        assert len({(x.partner, x.letter) for x in g[1:]}) == 3  # one letter per partner
        assert schedule(n) == g
        firsts[g[1].partner] += 1
    assert set(firsts.values()) == {2}
    with pytest.raises(ValueError):
        schedule(0)


def test_blind_run_logs_and_hides_the_partner(tmp_path):
    def quick(g):  # short games against a script
        return Demo3DSession(
            tmp_path, policy_spec="comply", scene=load_preset_scene(*g.map), time_limit_s=0.4
        )

    run = BlindRun(tmp_path, 2, tmp_path / "out", make=quick)
    shown, steps = [], 0
    while run.phase != "done":
        shown.append(run.text())
        if run.phase == "ready":
            run.key("3")  # not a rating yet: ignored
            run.key("return")
        elif run.phase == "play":
            run.tick(KeyInput(dx=1.0))
        elif run.phase == "rate":
            run.key("9")  # out of range: ignored
            run.key("4")
        elif run.phase == "rank":
            run.key("b")
            run.key("b")  # the same letter twice: ignored
            run.key("c")
        steps += 1
        assert steps < 1000
    d = json.loads((run.dir / "games.json").read_text())
    assert d["rank"] == ["B", "C", "A"]
    assert len(d["games"]) == 7
    assert d["games"][0]["ratings"] == []
    assert all(g["ratings"] == [4] * len(QUESTIONS) for g in d["games"][1:])
    assert all(len(g["log"][0]) == len(g["log_columns"].split()) for g in d["games"])
    assert json.loads((run.dir / "key.json").read_text()).keys() == {"A", "B", "C"}
    text = " ".join(shown) + (run.dir / "games.json").read_text().replace("replay.json", "")
    assert not any(p in text for p in PARTNERS)
    with pytest.raises(FileExistsError):
        BlindRun(tmp_path, 2, tmp_path / "out", make=quick)
