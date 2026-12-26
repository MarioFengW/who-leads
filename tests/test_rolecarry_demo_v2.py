"""Demo app v2 without a window: key state, pacing and the TidyBot drawing."""

import math
import re
from pathlib import Path

import mujoco
import numpy as np
import pytest

from who_leads.rolecarry.demo3d import Demo3DSession, KeyInput, load_preset_scene
from who_leads.rolecarry.demo3d_v2 import STEP_S, KeyTracker, Pacer
from who_leads.rolecarry.tidybot_view import TidyBotView

REPO = Path(__file__).resolve().parents[1]


class Timers:
    """tkinter's after / after_cancel with a hand-driven clock."""

    def __init__(self):
        self.now, self.todo, self.n = 0, {}, 0

    def after(self, ms, f):
        self.n += 1
        self.todo[self.n] = (self.now + ms, f)
        return self.n

    def cancel(self, k):
        del self.todo[k]

    def advance(self, ms):
        self.now += ms
        for k in [k for k, (t, _) in self.todo.items() if t <= self.now]:
            self.todo.pop(k)[1]()


@pytest.fixture
def keys():
    t, presses = Timers(), []
    return KeyTracker(t.after, t.cancel, presses.append), t, presses


def test_auto_repeat_is_one_press(keys):
    k, t, presses = keys
    k.press("tab", 0)
    for _ in range(20):  # X11 sends release + press for a held key
        k.release("tab", t.now)
        k.press("tab", t.now)
        t.advance(40)
        assert k.down("tab")
    assert presses == ["tab"]
    k.release("tab", t.now)
    t.advance(10)
    t.advance(10)
    assert not k.down("tab")
    k.press("tab", t.now)
    assert presses == ["tab", "tab"]


def test_taps_queued_during_a_long_load_all_count(keys):
    k, t, presses = keys
    for stamp in (0, 150, 300):  # handled in one go, before any timer runs
        k.press("c", stamp)
        k.release("c", stamp + 60)
    t.advance(10)
    t.advance(10)
    assert presses == ["c"] * 3 and not k.held


def test_a_press_queued_behind_a_slow_frame_is_still_a_repeat(keys):
    k, t, presses = keys
    k.press("d", 0)
    k.release("d", 40)
    t.advance(120)  # the frame blocked the loop: the first timer runs before the queued press
    k.press("d", 40)
    t.advance(120)
    assert k.down("d") and presses == ["d"]


def test_focus_loss_releases_everything(keys):
    k, t, _ = keys
    k.press("w", 0)
    k.press("space", 5)
    k.release("space", 90)
    k.release_all()
    t.advance(100)
    assert not k.held and not t.todo


@pytest.mark.parametrize("frame_s", [0.004, 0.015, 0.055, 0.12])
def test_game_time_follows_the_wall_clock(frame_s):
    now = [0.0]
    p, steps = Pacer(lambda: now[0]), 0
    while now[0] < 20:
        steps += p.due()
        now[0] += frame_s
        now[0] += p.wait_ms() / 1000
    assert steps * STEP_S == pytest.approx(20, abs=0.3)


def test_pacer_does_not_jump_after_a_long_pause():
    now = [0.0]
    p = Pacer(lambda: now[0], max_steps=5)
    now[0] = 3.0
    assert p.due() == 5
    assert p.due() == 0
    now[0] = 9.0
    p.restart()
    assert p.due() == 0


def _play(view: bool):
    """Follow a passive script, then push sideways; returns the states, with or without drawing."""
    s = Demo3DSession(REPO, policy_spec="comply", scene=load_preset_scene("T4", 1001))
    v = TidyBotView(s.scene, s.params) if view else None
    states, errors = [], []
    for k in range(150):
        s.step(KeyInput(dx=0.7, dy=0.7) if k > 20 else KeyInput(dx=1.0))
        states.append(np.concatenate([s.env.data.qpos, s.env.data.qvel]))
        if v:
            v.update(s.env.raw_state(), fresh=k == 0)
            errors.append(v.error.max(axis=0))
    return np.array(states), np.array(errors), v, s


def test_drawing_changes_nothing_and_the_hands_hold_the_bar():
    plain, *_ = _play(False)
    drawn, err, v, s = _play(True)
    assert np.array_equal(plain, drawn)
    assert err[:, 0].max() < 1e-3 and err[:, 1].max() < math.radians(1)
    raw = s.env.raw_state()
    for i in (0, 1):
        base = v.data.body(f"r{i}/base_link").xpos[:2]
        assert np.allclose(base, raw["robot_pose"][i, :2])
    assert np.allclose(v.data.body("bar").xpos, raw["bar_pos"])


@pytest.mark.parametrize("side", [1, -1])
def test_arm_reaches_every_allowed_angle_without_touching_the_bar(side):
    s = Demo3DSession(REPO, policy_spec="comply")
    v, p = TidyBotView(s.scene, s.params), s.params
    m, d = v.model, v.data
    arm = [
        g for g in range(m.ngeom)
        if (n := m.body(m.geom_bodyid[g]).name).startswith("r0/")
        and any(k in n for k in ("gen3", "shoulder", "arm_", "spherical", "bracelet"))
    ]
    assert len(arm) == 8
    for k, deg in enumerate(range(0, 121, 10)):
        y = math.radians(deg * side)
        c, sn = math.cos(y), math.sin(y)
        raw = dict(
            robot_pose=np.array([[0, 0, 0], [2 * p.grasp_offset * c, 2 * p.grasp_offset * sn, 0]]),
            bar_pos=np.array([p.grasp_offset * c, p.grasp_offset * sn, p.grasp_height]),
            bar_quat=np.array([math.cos(y / 2), 0, 0, math.sin(y / 2)]),
            bar_mat=np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]),
        )
        v.update(raw, fresh=k == 0)
        assert v.error[0][0] < 1e-3, deg
        near = min(mujoco.mj_geomDistance(m, d, g, m.geom("bar").id, 1.0, None) for g in arm)
        assert near > 0.01, (deg, near)


def test_the_partner_is_never_called_ai_on_screen():
    src = (REPO / "scripts/rolecarry/demo3d_app_v2.py").read_text()
    assert not re.search(r"\bAI\b", src)
