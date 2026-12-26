"""Demo app v2: the game of `demo3d_app.py` (v1, kept as it was) with TidyBots in the 3D view.

Same physics, policies, maps, key bindings and 2D map as v1. New: robots drawn as TidyBots (V
switches to v1's boxes), one more camera, game time that follows the wall clock, no repeated key
presses, keys released when the window loses the focus, and the partner is called "policy".

  .venv/bin/python scripts/rolecarry/demo3d_app_v2.py                 # play
  .venv/bin/python scripts/rolecarry/demo3d_app_v2.py --blind 1       # blind pilot, player 1
  .venv/bin/python scripts/rolecarry/demo3d_app_v2.py --pace v1       # v1's (slower) pace
  MUJOCO_GL=egl .venv/bin/python scripts/rolecarry/demo3d_app_v2.py --selftest OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(Path(__file__).resolve().parent)]

from demo3d_app import MuJoCoCamRenderer, render_topdown_2d  # noqa: E402

from who_leads.envs.tidycarry.scene import Shape  # noqa: E402
from who_leads.rolecarry.blind import BlindRun  # noqa: E402
from who_leads.rolecarry.demo3d import (  # noqa: E402
    PRESET_SEEDS,
    Demo3DSession,
    KeyInput,
    load_preset_scene,
    validate_scene,
    with_obstacles,
)
from who_leads.rolecarry.demo3d_v2 import KeyTracker, Pacer  # noqa: E402
from who_leads.rolecarry.tidybot_view import (  # noqa: E402
    FRAME_BUDGET_MS,
    MODES,
    QUALITY,
    TidyBotView,
    set_camera,
)

BG, PANEL, FG = "#1a1e26", "#11141a", "#eef2f8"
SIZE_3D, SIZE_2D = (620, 440), (440, 320)


class RobotCamera:
    """The 3D view: TidyBots, or v1's boxes (chosen, or if the TidyBots cannot be drawn)."""

    def __init__(self, robots: str = "tidybot", quality: str = "auto"):
        self.robots = robots
        self.level = 0 if quality == "auto" else int(quality)
        self.tune = quality == "auto"
        self.boxes = MuJoCoCamRenderer(*SIZE_3D)
        self.view: TidyBotView | None = None
        self.renderer = None
        self.frame_ms = 0.0
        self.error = ""
        self.rebuilt = False  # the last call built a model, which takes longer than a frame
        self._map = self._env = None

    @property
    def label(self) -> str:
        return f"tidybot q{self.level}" if self.robots == "tidybot" else "boxes"

    def _open(self) -> None:
        import mujoco

        if self.renderer is not None:
            self.renderer.close()
        samples, shadow = QUALITY[self.level]
        self.view.model.vis.quality.offsamples = samples
        self.renderer = mujoco.Renderer(self.view.model, SIZE_3D[1], SIZE_3D[0])
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadow

    def _draw(self, cam) -> np.ndarray:
        self.renderer.update_scene(self.view.data, camera=cam)
        return self.renderer.render()

    def _tune(self, cam) -> None:
        """Lower the quality until a frame is fast enough (once, at the first frame)."""
        while True:
            self._draw(cam)
            ms = []
            for _ in range(3):
                t = time.perf_counter()
                self._draw(cam)
                ms.append(1000 * (time.perf_counter() - t))
            if np.median(ms) <= FRAME_BUDGET_MS or self.level == len(QUALITY) - 1:
                self.tune = False
                return
            self.level += 1
            self._open()

    def _tidybot(self, env, mode: str, seat: int) -> Image.Image:
        import mujoco

        raw = env.raw_state()
        sc = env.scene
        key = (sc.arena, sc.walls, sc.obstacles, sc.goal)
        if self.view is None or key != self._map:
            self.view, self._map, self._env = TidyBotView(sc, env.params), key, None
            self._open()
            self.rebuilt = True
        self.view.update(raw, fresh=env is not self._env)
        self._env = env
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        set_camera(cam, mode, raw, sc.arena, seat)
        if self.tune:
            self._tune(cam)
        return Image.fromarray(self._draw(cam))

    def render(self, env, mode: str, seat: int) -> Image.Image | None:
        t = time.perf_counter()
        self.rebuilt = False
        img = None
        if self.robots == "tidybot":
            try:
                img = self._tidybot(env, mode, seat)
            except Exception as exc:  # a demo must go on: fall back to the boxes
                self.error, self.robots = str(exc), "boxes"
                print(f"TidyBot view failed, using boxes: {exc}", file=sys.stderr)
        if img is None:
            img = self.boxes.render(env, mode, seat)
        self.frame_ms = 1000 * (time.perf_counter() - t)
        return img

    def close(self) -> None:
        self.boxes.close()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def role_text(role_hat: float | None) -> str:
    if role_hat is None:
        return "n/a"
    return "you lead, I follow" if role_hat > 0.45 else "you are passive, I lead"


def steer(keys: KeyTracker) -> KeyInput:
    d = keys.down
    return KeyInput(
        dx=d("d", "right") - d("a", "left"),
        dy=d("w", "up") - d("s", "down"),
        turn=d("j") - d("l"),
        brake=bool(d("space")),
    )


def key_name(event) -> str:
    k = event.keysym.lower()
    return {"kp_enter": "return"}.get(k, k.removeprefix("kp_"))


class Window:
    """Two pictures and a text line, the keys, and the clock; shared by the demo and the pilot."""

    def __init__(self, title: str, font, on_key, cam: RobotCamera, pace: str):
        import tkinter as tk

        self.root = root = tk.Tk()
        root.title(title)
        root.configure(bg=BG)
        top = tk.Frame(root, bg=BG)
        top.pack(padx=8, pady=6)
        self.lbl_3d, self.lbl_2d = tk.Label(top, bg=PANEL), tk.Label(top, bg=PANEL)
        self.lbl_3d.grid(row=0, column=0, padx=6)
        self.lbl_2d.grid(row=0, column=1, padx=6)
        self.text = tk.StringVar()
        tk.Label(
            root, textvariable=self.text, fg=FG, bg=BG, font=font, justify="left", wraplength=1060
        ).pack(fill="x", padx=12, pady=6)
        self._images: dict = {}
        self.cam, self.pace = cam, pace
        self.pacer = Pacer(time.perf_counter)
        self.keys = KeyTracker(root.after, root.after_cancel, on_key)

        def press(e):
            self.keys.press(key_name(e), e.time)
            return "break"  # Tab must not move the focus

        root.bind("<KeyPress>", press)
        root.bind("<KeyRelease>", lambda e: self.keys.release(key_name(e), e.time))
        root.bind("<FocusOut>", lambda e: self.keys.release_all())

    def show(self, env, mode: str, seat: int, map_img: Image.Image) -> None:
        from PIL import ImageTk

        img = self.cam.render(env, mode, seat)
        for name, label, im in (("3d", self.lbl_3d, img), ("2d", self.lbl_2d, map_img)):
            if im is not None:
                self._images[name] = ImageTk.PhotoImage(im)
                label.configure(image=self._images[name])
        if self.cam.rebuilt:
            self.pacer.restart()

    def run(self, frame) -> None:
        """`frame(n)` plays n steps and draws; it returns False to close the window."""

        def tick() -> None:
            n = 1 if self.pace == "v1" else self.pacer.due()
            if frame(n) is False:
                self.root.destroy()
                return
            self.root.after(40 if self.pace == "v1" else self.pacer.wait_ms(), tick)

        self.root.after(40, tick)
        self.root.mainloop()
        self.cam.close()


def run_gui(policy_spec: str | None, robots: str, quality: str, pace: str) -> None:
    sess = Demo3DSession(REPO, policy_spec=policy_spec)
    cam = RobotCamera(robots, quality)
    cam_idx = preset_idx = 0
    edit_mode = False
    edit_shape = "cylinder"
    status = (
        "WASD/Arrows move, J/L turn, Space brake, Tab seat, C cam, V robots, P policy, N map, "
        "M edit, K save, R reset"
    )

    def on_key(k: str) -> None:
        nonlocal cam_idx, preset_idx, edit_mode, edit_shape, status
        if k == "c":
            cam_idx = (cam_idx + 1) % len(MODES)
        elif k == "v":
            cam.robots = "boxes" if cam.robots == "tidybot" else "tidybot"
        elif k == "m":
            edit_mode = not edit_mode
            status = (
                "EDIT MODE (Left-click add, Right-click delete, 1=cylinder 2=box, M=play)"
                if edit_mode
                else "PLAY MODE"
            )
        elif k in ("1", "2"):
            edit_shape = "cylinder" if k == "1" else "box"
        elif k == "k":
            status = f"Saved replay: {sess.save_replay(REPO / 'demo_replays').name}"
        elif k == "escape":
            win.closing = True
        elif k in ("r", "tab", "p", "n"):
            if k == "r":
                sess.reset()
            elif k == "tab":
                sess.swap_seat()
            elif k == "p":
                sess.set_policy(sess.policy_idx + 1)
            else:
                preset_idx = (preset_idx + 1) % len(PRESET_SEEDS)
                sess.reset(load_preset_scene(*PRESET_SEEDS[preset_idx], sess.params))
            win.pacer.restart()

    win = Window(
        "TidyCarry 3D: carry the bar with our policy (v2)",
        ("DejaVu Sans Mono", 11),
        on_key,
        cam,
        pace,
    )
    win.closing = False

    def on_click(event, delete: bool) -> None:
        nonlocal status
        if not edit_mode:
            return
        (aw, ah), (w, h), pad = sess.scene.arena, SIZE_2D, 16  # the inverse of render_topdown_2d
        sc = min((w - 2 * pad) / aw, (h - 2 * pad) / ah)
        wx = (event.x - (w - aw * sc) / 2) / sc
        wy = ah - (event.y - (h - ah * sc) / 2) / sc
        obs = list(sess.scene.obstacles)
        if delete:
            dist = [math.dist(o.center, (wx, wy)) for o in obs]
            if not obs or min(dist) >= 1.2:
                return
            obs.pop(int(np.argmin(dist)))
        elif edit_shape == "cylinder":
            obs.append(Shape("cylinder", (wx, wy), radius=0.45))
        else:
            obs.append(Shape("box", (wx, wy), half=(0.45, 0.35), yaw=0.0))
        cand = with_obstacles(sess.scene, obs)
        ok, msg, _ = validate_scene(cand, sess.params)
        if ok:
            sess.reset(cand)
        status = f"Edit OK: {msg}" if ok else f"Edit rejected: {msg}"

    win.lbl_2d.bind("<Button-1>", lambda e: on_click(e, False))
    win.lbl_2d.bind("<Button-3>", lambda e: on_click(e, True))

    def frame(n: int):
        if win.closing:
            return False
        if not edit_mode:
            for _ in range(n):
                sess.step(steer(win.keys))
        tel = sess.last_tel
        win.show(sess.env, MODES[cam_idx], sess.human_seat, render_topdown_2d(sess, tel, *SIZE_2D))
        rh = tel.role_hat
        k = round((rh or 0.0) * 16)
        gauge = "n/a" if rh is None else f"[{'#' * k}{'-' * (16 - k)}] {rh:.2f}"
        win.text.set(
            f"Policy: {sess.policy_label} | Map: {sess.scene.task} | "
            f"You: {('Blue(0)', 'Orange(1)')[sess.human_seat]} | Cam: {MODES[cam_idx]} | "
            f"Robots: {cam.label} ({cam.frame_ms:.0f} ms)\n"
            f"Time: {tel.time:5.1f}s | Speed: {tel.bar_speed:.2f} m/s | "
            f"Goal: {tel.dist_goal:.2f}m | "
            f"Force you/policy: {tel.f_human:4.1f}/{tel.f_ai:4.1f} N | "
            f"Outcome: {tel.outcome or 'LIVE'}\n"
            f"Policy role estimate: {gauge}\n{status}"
        )

    win.run(frame)


def run_blind(player: int, robots: str, quality: str, pace: str, script=None) -> BlindRun:
    """The blind pilot (EVAL_V4.md section 5) in v2's window: no policy name, role estimate, forces,
    partner arrow or shortcuts. `script(run)` -> KeyInput plays it in a smoke test."""
    run = BlindRun(REPO, player, REPO / "demo_replays" / "blind")
    cam = RobotCamera(robots, quality)

    def on_key(k: str) -> None:
        before = run.sess, run.phase
        run.key(k)
        if (run.sess, run.phase) != before:  # a new game was loaded or started
            win.pacer.restart()

    win = Window("TidyCarry: carry the bar together", ("DejaVu Sans", 14), on_key, cam, pace)
    info = None

    def frame(n: int):
        nonlocal info
        for _ in range(1 if script else n):
            if run.phase != "play" and not script:
                break
            keys = script(run) if script else None
            run.tick(keys or steer(win.keys))
        sess = run.sess
        map_img = render_topdown_2d(sess, sess.last_tel, show_ai=False)
        win.show(sess.env, "third", sess.human_seat, map_img)
        win.text.set(run.text())
        now = dict(app="v2", robots=cam.label, pace=pace)
        if now != info:  # what this player saw
            info = now
            (run.dir / "app.json").write_text(json.dumps(info))
        return not (script and run.phase == "done")

    win.run(frame)
    return run


def run_selftest(out: Path, robots: str, quality: str) -> None:
    """Headless: one game (let go, push, let go), a picture from every camera, timing."""
    out.mkdir(parents=True, exist_ok=True)
    sess, cam = Demo3DSession(REPO), RobotCamera(robots, quality)
    base = load_preset_scene("T4", 1001, sess.params)
    custom = with_obstacles(base, [*base.obstacles, Shape("cylinder", (7.0, 2.2), radius=0.45)])
    ok, msg, _ = validate_scene(custom, sess.params)
    assert ok, f"expected a valid custom map: {msg}"
    sess.reset(custom)
    step_ms, k = [], 0
    while not sess.done:
        push = 125 <= k < 225
        tel = sess.step(KeyInput(dx=0.7, dy=0.7) if push else KeyInput())
        step_ms.append(tel.step_ms)
        k += 1
        if k in (100, 200) or sess.done:
            sheet = Image.new("RGB", (SIZE_3D[0] * 2, SIZE_3D[1] * 2 + 24), (26, 30, 38))
            for j, mode in enumerate(MODES):
                img = cam.render(sess.env, mode, sess.human_seat)
                assert img is not None, f"no 3D picture: {cam.boxes.error}"
                sheet.paste(img, (SIZE_3D[0] * (j % 2), SIZE_3D[1] * (j // 2)))
            line = (
                f"t={tel.time:.1f}s goal={tel.dist_goal:.2f}m outcome={tel.outcome or 'running'} | "
                f"force you/policy {tel.f_human:.1f}/{tel.f_ai:.1f} N | "
                f"policy role estimate: {role_text(tel.role_hat)} | {cam.label}"
            )
            ImageDraw.Draw(sheet).text((10, SIZE_3D[1] * 2 + 6), line, fill=(235, 240, 248))
            sheet.save(out / f"step_{k:04d}.png")
    replay = sess.save_replay(out)
    sess.swap_seat()
    sess.set_policy(1)
    for _ in range(25):
        sess.step(KeyInput(brake=True))
    assert cam.render(sess.env, "third", sess.human_seat) is not None
    print(
        f"[selftest v2] outcome={tel.outcome} t={tel.time:.1f}s | step median "
        f"{np.median(step_ms):.2f} ms | frame {cam.frame_ms:.0f} ms, robots={cam.label}"
        f"{' FALLBACK: ' + cam.error if cam.error else ''} | {replay.name}"
    )
    cam.close()
    assert not cam.error, cam.error


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", default=None, metavar="DIR", help="headless test, saves pictures")
    ap.add_argument("--policy", default=None, help="policy checkpoint, comply or geo")
    ap.add_argument("--blind", type=int, default=None, metavar="N", help="blind pilot, player N")
    ap.add_argument("--robots", choices=("tidybot", "boxes"), default="tidybot")
    ap.add_argument(
        "--quality", choices=("auto", "0", "1", "2"), default="auto", help="0 best, 2 fastest"
    )
    ap.add_argument("--pace", choices=("real", "v1"), default="real", help="real: wall clock")
    a = ap.parse_args()
    if a.selftest:
        run_selftest(Path(a.selftest), a.robots, a.quality)
    elif a.blind is not None:
        run_blind(a.blind, a.robots, a.quality, a.pace)
    else:
        run_gui(a.policy, a.robots, a.quality, a.pace)


if __name__ == "__main__":
    main()
