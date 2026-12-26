"""3D interactive keyboard demo app for rolecarry (PLAN Dec 21 17:10).

Works on laptops (Linux / macOS / Windows) using built-in tkinter + Pillow + MuJoCo, with a live
3D MuJoCo camera view (third-person / first-person / overhead) beside a 2D tactical minimap &
obstacle editor, live AI role-head indicator, and wrist-force gauge.

Usage:
  # Interactive play on a laptop:
  .venv/bin/python scripts/rolecarry/demo3d_app.py

  # Blind pilot, player number 1, 2, 3, ... (practice + 6 games, saved in demo_replays/blind)
  .venv/bin/python scripts/rolecarry/demo3d_app.py --blind 1

  # Headless self-test on a server (saves screenshots + replay + timing report):
  .venv/bin/python scripts/rolecarry/demo3d_app.py \
      --selftest results/rolecarry/diag/Z_demo_suite/demo_selftest
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from who_leads.envs.tidycarry.scene import Shape  # noqa: E402
from who_leads.rolecarry.blind import BlindRun  # noqa: E402
from who_leads.rolecarry.demo3d import (  # noqa: E402
    PRESET_SEEDS,
    Demo3DSession,
    KeyInput,
    StepTelemetry,
    load_preset_scene,
    validate_scene,
    with_obstacles,
)


class MuJoCoCamRenderer:
    """Renders 3D MuJoCo RGB frames (third-person / first-person / top-down), with graceful
    fallback to None if no OpenGL context is available on a headless server."""

    MODES = ("third", "first", "top")

    def __init__(self, width: int = 640, height: int = 440):
        self.width, self.height = width, height
        self._renderer = None
        self._model = None
        self.ok = True
        self.error = ""

    def render(self, env, mode: str, human_seat: int) -> Image.Image | None:
        if not self.ok:
            return None
        try:
            import mujoco

            if self._model is not env.model:
                if self._renderer is not None:
                    self._renderer.close()
                self._renderer = mujoco.Renderer(env.model, height=self.height, width=self.width)
                self._model = env.model
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam)
            raw = env.raw_state()
            bar = np.asarray(raw["bar_pos"][:2], float)
            w, h = env.scene.arena
            if mode == "top":
                cam.lookat[:] = [w / 2, h / 2, 0.2]
                cam.distance = 13.5
                cam.elevation = -89.0
                cam.azimuth = 90.0
            elif mode == "first":
                rp = np.asarray(raw["robot_pose"][human_seat, :2], float)
                d = bar - rp
                ang = math.degrees(math.atan2(float(d[1]), float(d[0])))
                cam.lookat[:] = [float(bar[0]), float(bar[1]), 0.55]
                cam.distance = 3.2
                cam.elevation = -22.0
                cam.azimuth = ang
            else:  # third-person chase camera
                cam.lookat[:] = [float(bar[0]), float(bar[1]), 0.35]
                cam.distance = 7.0
                cam.elevation = -42.0
                cam.azimuth = 90.0
            self._renderer.update_scene(env.data, camera=cam)
            rgb = self._renderer.render()
            return Image.fromarray(rgb)
        except Exception as exc:
            self.ok = False
            self.error = str(exc)
            return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def render_topdown_2d(
    session: Demo3DSession,
    tel: StepTelemetry,
    width: int = 440,
    height: int = 320,
    show_ai: bool = True,
) -> Image.Image:
    """Clean 2D tactical view of the arena, obstacles, goal, robots, bar, and command arrows."""
    img = Image.new("RGB", (width, height), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    aw, ah = session.scene.arena
    pad = 16
    scale = min((width - 2 * pad) / aw, (height - 2 * pad) / ah)
    ox = (width - aw * scale) / 2
    oy = (height - ah * scale) / 2

    def pt(x: float, y: float) -> tuple[float, float]:
        return ox + x * scale, oy + (ah - y) * scale

    # Arena border
    x0, y0 = pt(0, ah)
    x1, y1 = pt(aw, 0)
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(60, 70, 85), width=2)

    # Goal disk (0.25 m success radius + 1.0 m outer ring)
    gx, gy = pt(*session.scene.goal)
    r_outer = 1.0 * scale
    r_inner = 0.25 * scale
    draw.ellipse(
        [gx - r_outer, gy - r_outer, gx + r_outer, gy + r_outer], outline=(180, 225, 195), width=2
    )
    draw.ellipse(
        [gx - r_inner, gy - r_inner, gx + r_inner, gy + r_inner],
        fill=(120, 215, 145),
        outline=(35, 140, 65),
        width=2,
    )

    # Obstacles & interior walls
    for shape in (*session.scene.walls, *session.scene.obstacles):
        cx, cy = shape.center
        if shape.type == "cylinder":
            px, py = pt(cx, cy)
            rr = shape.radius * scale
            draw.ellipse(
                [px - rr, py - rr, px + rr, py + rr],
                fill=(135, 145, 160),
                outline=(65, 75, 90),
                width=2,
            )
        else:
            hx, hy = shape.half
            c, s = math.cos(shape.yaw), math.sin(shape.yaw)
            corners = [
                pt(cx + sx * hx * c - sy * hy * s, cy + sx * hx * s + sy * hy * c)
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            draw.polygon(corners, fill=(135, 145, 160), outline=(65, 75, 90))

    # Bar
    r0_px = pt(*tel.robots_xy[0])
    r1_px = pt(*tel.robots_xy[1])
    draw.line([r0_px, r1_px], fill=(50, 50, 55), width=5)

    # Robots (blue=seat 0, orange=seat 1)
    colors = [(55, 115, 220), (235, 135, 40)]
    for i, rpx in enumerate((r0_px, r1_px)):
        rr = 0.27 * scale
        is_human = i == session.human_seat
        outline = (10, 10, 15) if is_human else (255, 255, 255)
        draw.ellipse(
            [rpx[0] - rr, rpx[1] - rr, rpx[0] + rr, rpx[1] + rr],
            fill=colors[i],
            outline=outline,
            width=3 if is_human else 2,
        )

    # Command arrows from bar center
    bx, by = pt(*tel.bar_xy)
    arrow_s = 1.2 * scale
    arrows = [(tel.human_cmd, (35, 100, 225))]
    if show_ai:  # hidden in the blind pilot
        arrows.append((tel.ai_cmd, (225, 110, 25)))
    for vec, col in arrows:
        if math.hypot(*vec) > 0.05:
            ex, ey = bx + vec[0] * arrow_s, by - vec[1] * arrow_s
            draw.line([bx, by, ex, ey], fill=col, width=3)
            draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=col)

    return img


def compose_selftest_frame(
    session: Demo3DSession, tel: StepTelemetry, cam_img: Image.Image | None, caption: str
) -> Image.Image:
    td = render_topdown_2d(session, tel, 460, 340)
    if cam_img is not None:
        cam_resized = cam_img.resize((460, 340))
        out = Image.new("RGB", (940, 420), (26, 30, 38))
        out.paste(cam_resized, (10, 10))
        out.paste(td, (475, 10))
    else:
        out = Image.new("RGB", (480, 420), (26, 30, 38))
        out.paste(td, (10, 10))
    draw = ImageDraw.Draw(out)
    rh = f"{tel.role_hat:.2f}" if tel.role_hat is not None else "n/a"
    role_txt = (
        "AI thinks YOU LEAD (AI follows)"
        if (tel.role_hat or 0) > 0.45
        else "AI thinks YOU PASSIVE (AI leads)"
    )
    lines = [
        (
            f"{caption} | policy={session.policy_label} | human=seat{session.human_seat} | "
            f"t={tel.time:.1f}s | outcome={tel.outcome or 'running'}"
        ),
        (
            f"speed={tel.bar_speed:.2f} m/s | d_goal={tel.dist_goal:.2f} m | "
            f"wrist F: human={tel.f_human:.1f}N AI={tel.f_ai:.1f}N (cap 22N)"
        ),
        f"role_head={rh} -> {role_txt} | step={tel.step_ms:.1f} ms (budget 40 ms)",
    ]
    for idx, line in enumerate(lines):
        draw.text((14, 358 + idx * 19), line, fill=(235, 240, 248))
    return out


def run_selftest(out_dir: Path) -> None:
    """Headless test: obstacle edit, D5 controls, seat swap, 3D render, real-time speed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = Demo3DSession(REPO)
    cam = MuJoCoCamRenderer(640, 440)

    # 1. Test custom obstacle addition + validation
    base_scene = load_preset_scene("T4", 1001, sess.params)
    custom = with_obstacles(
        base_scene, [*base_scene.obstacles, Shape("cylinder", (7.0, 2.2), radius=0.45)]
    )
    ok, msg, nd = validate_scene(custom, sess.params)
    print(f"[selftest] custom obstacle validation: ok={ok}, nd={nd}, msg={msg}")
    assert ok, f"Expected valid custom scene: {msg}"

    # 2. Phase A: human passive (released keys) -> AI leads for 5 s
    sess.reset(custom)
    step_ms = []
    for _ in range(125):  # 5 s
        tel = sess.step(KeyInput())
        step_ms.append(tel.step_ms)
        if sess.done:
            break
    cimg = cam.render(sess.env, "third", sess.human_seat)
    compose_selftest_frame(sess, tel, cimg, "1_AI_leads_passive").save(out_dir / "1_ai_leads.png")
    print(
        f"[selftest] after 5s passive: d_goal={tel.dist_goal:.2f}m, "
        f"role_hat={tel.role_hat}, f_h={tel.f_human:.1f}N, 3d_ok={cam.ok}"
    )

    # 3. Phase B: human presses UP-RIGHT for 4 s -> AI yields and follows
    for _ in range(100):  # 4 s
        tel = sess.step(KeyInput(dx=0.7, dy=0.7))
        step_ms.append(tel.step_ms)
        if sess.done:
            break
    cimg = cam.render(sess.env, "first", sess.human_seat)
    compose_selftest_frame(sess, tel, cimg, "2_Human_leads_first_person").save(
        out_dir / "2_human_leads.png"
    )
    print(
        f"[selftest] after 4s human push: outcome={tel.outcome}, "
        f"role_hat={tel.role_hat}, f_h={tel.f_human:.1f}N"
    )

    # 4. Phase C: human releases -> AI takes over to finish (up to 35 s)
    for _ in range(875):
        tel = sess.step(KeyInput())
        step_ms.append(tel.step_ms)
        if sess.done:
            break
    cimg = cam.render(sess.env, "top", sess.human_seat)
    compose_selftest_frame(sess, tel, cimg, "3_AI_takeover_end").save(out_dir / "3_ai_takeover.png")
    rp_path = sess.save_replay(out_dir)

    # 5. Swap seat + cycle policy smoke check
    sess.swap_seat()
    sess.set_policy(1)
    for _ in range(25):
        tel2 = sess.step(KeyInput(brake=True))
        step_ms.append(tel2.step_ms)
    cam.close()
    print(
        f"[selftest] DONE: outcome={tel.outcome} t={tel.time:.1f}s d_end={tel.dist_goal:.2f}m | "
        f"step_ms med={np.median(step_ms):.2f} p95={np.percentile(step_ms, 95):.2f} (40ms cap) | "
        f"3D_renderer={'OK' if cam.ok else 'FALLBACK (' + cam.error + ')'} | replay={rp_path.name}"
    )


def run_gui(policy_spec: str | None) -> None:
    import tkinter as tk

    from PIL import ImageTk

    sess = Demo3DSession(REPO, policy_spec=policy_spec)
    cam = MuJoCoCamRenderer(620, 440)
    cam_idx = 0
    preset_idx = 0
    edit_mode = False
    edit_shape = "cylinder"  # "cylinder" | "box"
    held_keys: set[str] = set()
    status_msg = (
        "Playing: WASD/Arrows steer, Space brake, J/L turn, "
        "Tab seat, C cam, P policy, N map, M edit, K save, R reset"
    )

    root = tk.Tk()
    root.title("TidyCarry 3D — RoleCarry Interactive Demo (D5 physics)")
    root.configure(bg="#1a1e26")

    top_frame = tk.Frame(root, bg="#1a1e26")
    top_frame.pack(padx=8, pady=6)
    lbl_3d = tk.Label(top_frame, bg="#11141a")
    lbl_3d.grid(row=0, column=0, padx=6)
    lbl_2d = tk.Label(top_frame, bg="#11141a")
    lbl_2d.grid(row=0, column=1, padx=6)

    hud_var = tk.StringVar(value=status_msg)
    hud = tk.Label(
        root,
        textvariable=hud_var,
        fg="#eef2f8",
        bg="#1a1e26",
        font=("DejaVu Sans Mono", 11),
        justify="left",
    )
    hud.pack(fill="x", padx=12, pady=4)

    refs = {"im3": None, "im2": None}

    def canvas_to_world(cx: int, cy: int, w: int = 440, h: int = 320) -> tuple[float, float]:
        aw, ah = sess.scene.arena
        pad = 16
        sc = min((w - 2 * pad) / aw, (h - 2 * pad) / ah)
        ox, oy = (w - aw * sc) / 2, (h - ah * sc) / 2
        return (cx - ox) / sc, ah - (cy - oy) / sc

    def on_2d_click(event, delete: bool = False) -> None:
        nonlocal status_msg
        if not edit_mode:
            return
        wx, wy = canvas_to_world(event.x, event.y)
        obs = list(sess.scene.obstacles)
        if delete:
            if obs:
                dists = [math.hypot(o.center[0] - wx, o.center[1] - wy) for o in obs]
                j = int(np.argmin(dists))
                if dists[j] < 1.2:
                    obs.pop(j)
        else:
            if edit_shape == "cylinder":
                obs.append(Shape("cylinder", (wx, wy), radius=0.45))
            else:
                obs.append(Shape("box", (wx, wy), half=(0.45, 0.35), yaw=0.0))
        cand = with_obstacles(sess.scene, obs)
        ok, msg, _ = validate_scene(cand, sess.params)
        if ok:
            sess.reset(cand)
            status_msg = f"Edit OK: {msg}"
        else:
            status_msg = f"Edit rejected: {msg}"

    lbl_2d.bind("<Button-1>", lambda e: on_2d_click(e, False))
    lbl_2d.bind("<Button-3>", lambda e: on_2d_click(e, True))

    def on_press(e) -> None:
        nonlocal cam_idx, preset_idx, edit_mode, edit_shape, status_msg
        k = e.keysym.lower()
        held_keys.add(k)
        if k == "r":
            sess.reset()
        elif k == "tab":
            sess.swap_seat()
            return "break"
        elif k == "c":
            cam_idx = (cam_idx + 1) % len(cam.MODES)
        elif k == "p":
            sess.set_policy(sess.policy_idx + 1)
        elif k == "n":
            preset_idx = (preset_idx + 1) % len(PRESET_SEEDS)
            sess.reset(load_preset_scene(*PRESET_SEEDS[preset_idx], sess.params))
        elif k == "m":
            edit_mode = not edit_mode
            status_msg = (
                "EDIT MODE (Left-click add, Right-click delete, 1=cyl 2=box, M=play)"
                if edit_mode
                else "PLAY MODE"
            )
        elif k == "1":
            edit_shape = "cylinder"
        elif k == "2":
            edit_shape = "box"
        elif k == "k":
            p = sess.save_replay(REPO / "demo_replays")
            status_msg = f"Saved replay: {p.name}"
        elif k == "escape":
            cam.close()
            root.destroy()

    def on_release(e) -> None:
        held_keys.discard(e.keysym.lower())

    root.bind("<KeyPress>", on_press)
    root.bind("<KeyRelease>", on_release)

    def current_keys() -> KeyInput:
        dx = (1.0 if ("d" in held_keys or "right" in held_keys) else 0.0) - (
            1.0 if ("a" in held_keys or "left" in held_keys) else 0.0
        )
        dy = (1.0 if ("w" in held_keys or "up" in held_keys) else 0.0) - (
            1.0 if ("s" in held_keys or "down" in held_keys) else 0.0
        )
        turn = (1.0 if "j" in held_keys else 0.0) - (1.0 if "l" in held_keys else 0.0)
        return KeyInput(dx=dx, dy=dy, turn=turn, brake=("space" in held_keys))

    def tick() -> None:
        tel = sess.last_tel if edit_mode else sess.step(current_keys())
        assert tel is not None
        im3 = cam.render(sess.env, cam.MODES[cam_idx], sess.human_seat)
        im2 = render_topdown_2d(sess, tel, 440, 320)
        if im3 is not None:
            refs["im3"] = ImageTk.PhotoImage(im3)
            lbl_3d.configure(image=refs["im3"])
        refs["im2"] = ImageTk.PhotoImage(im2)
        lbl_2d.configure(image=refs["im2"])
        rh = f"{tel.role_hat:.2f}" if tel.role_hat is not None else "n/a"
        bar_len = int(round((tel.role_hat or 0.0) * 16))
        meter = "#" * bar_len + "-" * (16 - bar_len)
        seat_s = "Blue(0)" if sess.human_seat == 0 else "Orange(1)"
        hud_var.set(
            f"Policy: {sess.policy_label} | Map: {sess.scene.task} | "
            f"Seat: {seat_s} | Cam: {cam.MODES[cam_idx]}\n"
            f"Time: {tel.time:5.1f}s | Speed: {tel.bar_speed:.2f} m/s | "
            f"Goal: {tel.dist_goal:.2f}m | Force H/AI: {tel.f_human:4.1f}/{tel.f_ai:4.1f} N | "
            f"Outcome: {tel.outcome or 'LIVE'}\n"
            f"AI Role Head [{meter}] {rh}  |  {status_msg}"
        )
        root.after(40, tick)  # 25 Hz

    root.after(40, tick)
    root.mainloop()
    cam.close()


def run_blind(player: int, auto_close: bool = False, script=None) -> BlindRun:
    """The blind pilot's window: same views and keys as the demo, but no policy name, role gauge,
    forces, partner arrow or shortcuts. `script(run)` -> KeyInput plays it in the smoke test."""
    import tkinter as tk

    from PIL import ImageTk

    run = BlindRun(REPO, player, REPO / "demo_replays" / "blind")
    cam = MuJoCoCamRenderer(620, 440)
    held: set[str] = set()
    root = tk.Tk()
    root.title("TidyCarry: carry the bar together")
    root.configure(bg="#1a1e26")
    top = tk.Frame(root, bg="#1a1e26")
    top.pack(padx=8, pady=6)
    lbl_3d, lbl_2d = tk.Label(top, bg="#11141a"), tk.Label(top, bg="#11141a")
    lbl_3d.grid(row=0, column=0, padx=6)
    lbl_2d.grid(row=0, column=1, padx=6)
    hud = tk.StringVar()
    font = ("DejaVu Sans", 14)
    tk.Label(
        root,
        textvariable=hud,
        fg="#eef2f8",
        bg="#1a1e26",
        font=font,
        justify="left",
        wraplength=1060,
    ).pack(fill="x", padx=12, pady=8)
    refs = {}

    def on_press(e) -> None:
        k = e.keysym.lower()
        k = {"kp_enter": "return"}.get(k, k.removeprefix("kp_"))
        if k not in held:  # ignore auto-repeat
            held.add(k)
            run.key(k)

    root.bind("<KeyPress>", on_press)
    root.bind("<KeyRelease>", lambda e: held.discard(e.keysym.lower().removeprefix("kp_")))

    def down(*names: str) -> float:
        return float(any(n in held for n in names))

    def tick() -> None:
        keys = script(run) if script else None
        run.tick(
            keys
            or KeyInput(
                dx=down("d", "right") - down("a", "left"),
                dy=down("w", "up") - down("s", "down"),
                turn=down("j") - down("l"),
                brake="space" in held,
            )
        )
        tel = run.sess.last_tel
        im3 = cam.render(run.sess.env, "third", run.sess.human_seat)
        if im3 is not None:
            refs["im3"] = ImageTk.PhotoImage(im3)
            lbl_3d.configure(image=refs["im3"])
        refs["im2"] = ImageTk.PhotoImage(render_topdown_2d(run.sess, tel, show_ai=False))
        lbl_2d.configure(image=refs["im2"])
        hud.set(run.text())
        if auto_close and run.phase == "done":
            root.destroy()
            return
        root.after(1 if script else 40, tick)

    root.after(40, tick)
    root.mainloop()
    cam.close()
    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--selftest", default=None, help="Run headless selftest and save screenshots to DIR"
    )
    ap.add_argument("--policy", default=None, help="Optional policy checkpoint or comply/geo")
    ap.add_argument("--blind", type=int, default=None, metavar="N", help="Blind pilot, player N")
    a = ap.parse_args()
    if a.selftest:
        run_selftest(Path(a.selftest))
    elif a.blind is not None:
        run_blind(a.blind)
    else:
        run_gui(a.policy)


if __name__ == "__main__":
    main()
