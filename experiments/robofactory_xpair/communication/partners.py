"""Single-process paired expert substitution. Run from the patched RoboFactory root."""
import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import torch
import eval_multi_dp as rf
from robofactory.planner.run import MP_SOLUTIONS


def reset_scene(env, task, seed):
    np.random.seed(seed)
    u = env.unwrapped
    if task == 'PlaceFood-rf':
        # The table builder resets the pot base but can leave its lid raised.
        # Close it before reset renders the initial camera observations.
        u.pot.set_qpos(torch.zeros_like(u.pot.get_qpos()))
        u.pot.set_qvel(torch.zeros_like(u.pot.get_qvel()))
    obs, info = env.reset(seed=seed)
    if task == 'PlaceFood-rf':
        assert u.pot.get_qpos().abs().max().item() < 1e-6
        assert u.pot.get_qvel().abs().max().item() < 1e-6
    return obs, info


class Done(Exception):
    pass


class Trial:
    """Drive the stock script one control target at a time and substitute DP targets."""
    def __init__(self, env, task, models, seed, pair, limit, local):
        self.env = env
        self.unwrapped = env.unwrapped

        self.task = task
        self.seed = seed
        self.pair = pair
        self.limit = limit
        self.models = models
        self.learned = [i for i, kind in enumerate(pair) if kind == "D"]
        self.local = local
        self.keys = ["panda-0", "panda-1"]
        self.objects = (["meat", "pot"] if task == "PlaceFood-rf" else ["cubeA", "cubeB"])
        self.steps = self.sub = self.fallbacks = 0
        self.success = False
        self.first = None
        self.last = None
        self.script_end = None
        self.trace = []

    def positions(self):
        return np.stack([getattr(self.unwrapped, k).pose.p.cpu().numpy()[0] for k in self.objects])

    def observe(self, obs, commands):
        for i in self.learned:
            q = commands[self.keys[i]]
            if self.local:
                q = np.concatenate([q, np.zeros_like(q)])
            self.models[i].update_obs(rf.get_model_input(obs, q, i))

    def reset(self, seed):
        obs, info = reset_scene(self.env, self.task, seed)
        self.initial = self.positions()
        self.peak = self.initial[:, 2].copy()
        self.agent = self.unwrapped.agent
        agents = self.agent.agents
        self.planner = rf.PandaArmMotionPlanningSolver(
            self.env, base_pose=[a.robot.pose for a in agents], vis=False,
            visualize_target_grasp_pose=False, print_env_info=False, is_multi_agent=True)
        for i in self.learned:
            self.models[i].runner.reset_obs()
        self.observe(obs, {k: np.append(obs['agent'][k]['qpos'][0, :-2].numpy(), 1.)
                           for k in self.keys})
        return obs, info

    def chunk(self):
        self.paths = {}
        for i in self.learned:
            # Arm-specific noise stays paired even when its partner is replaced.
            torch.manual_seed(self.seed * 10000 + 2 * (self.sub // 6) + i)
            actions = self.models[i].get_action()
            assert actions.shape == (6, 8) and np.isfinite(actions).all()
            prev = self.unwrapped.agent.agents[i].robot.get_qpos()[0, :-2].cpu().numpy()
            self.paths[i] = []
            for action in actions:
                try:
                    _, pos, *_ = self.planner.planner[i].TOPP(
                        np.vstack([prev, action[:-1]]), 0.05, verbose=False)
                except Exception:
                    self.fallbacks += 1
                    pos = []
                if not len(pos):
                    pos = [prev]
                self.paths[i].append([np.append(q, action[-1]) for q in pos])
                prev = action[:-1]

    def step(self, scripted):
        if self.learned and self.sub % 6 == 0:
            self.chunk()
        paths = {i: self.paths[i][self.sub % 6] for i in self.learned}
        count = max([1] + [len(p) for p in paths.values()])
        self.last = scripted
        for j in range(count):
            actual = dict(scripted)
            for i, path in paths.items():
                actual[self.keys[i]] = path[min(j, len(path)-1)]
            self.steps += 1
            if j < count-1 or not self.learned:
                self.unwrapped._step_action(actual)
                self.unwrapped._elapsed_steps += 1
            else:
                obs, _, _, _, info = self.env.step(actual)
                self.observe(obs, actual)
        self.sub += 1
        pos = self.positions()
        self.peak = np.maximum(self.peak, pos[:, 2])
        lid = (float(self.unwrapped.pot.get_qpos()[0, 0])
               if self.task == "PlaceFood-rf" else None)
        self.trace.append([self.steps, lid, *pos.flatten().tolist()])
        if not self.learned:
            info = self.unwrapped.evaluate()
        self.success = bool(info["success"].item())
        if self.success and self.first is None:
            self.first = self.sub
        if self.learned and self.sub % 6 == 0 and (self.success or self.sub >= self.limit * 6):
            raise Done
        return None, None, False, False, info

    def run(self):
        np.random.seed(self.seed)
        try:
            if self.pair == "DD":
                self.reset(self.seed)
                self.last = {}
            else:
                MP_SOLUTIONS[self.task](self, seed=self.seed, vis=False)
                self.script_end = self.sub
                assert self.last is not None
            while self.learned:
                self.step(self.last)
        except Done:
            pass
        return dict(scene=self.seed, pair=self.pair, success=self.success, sub=self.sub,
                    first=self.first, steps=self.steps, script_end=self.script_end,
                    initial=self.initial.tolist(), final=self.positions().tolist(),
                    trace=self.trace, rise=(self.peak-self.initial[:, 2]).tolist(), fallbacks=self.fallbacks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("output", type=Path)
    p.add_argument("weights", nargs=2)
    p.add_argument("--local", action="store_true")
    p.add_argument("--start", type=int, default=1000)
    p.add_argument("--stop", type=int, default=1050)
    p.add_argument("--limit", type=int, default=200)
    args = p.parse_args()
    if os.environ.get("RF_POLICY_DEVICE") == "cpu" and not torch.cuda.is_available():
        torch.cuda.synchronize = lambda *a, **kw: None
    args.output.mkdir(exist_ok=True, parents=True)
    task = rf.yaml.safe_load(Path(args.config).read_text())["task_name"] + "-rf"
    env = rf.gym.make(task, config=args.config, obs_mode="rgb", control_mode="pd_joint_pos",
                      render_mode="sensors", reward_mode="dense", sim_backend="cpu",
                      render_backend="cpu", enable_shadow=True, parallel_in_single_scene=False,
                      sensor_configs=dict(shader_pack=rf.Args.shader),
                      human_render_camera_configs=dict(shader_pack=rf.Args.shader),
                      viewer_camera_configs=dict(shader_pack=rf.Args.shader))
    models = {}
    try:
        for seed in range(args.start, args.stop):
            initial = None
            for pair in ("EE", "DD", "DE", "ED"):
                dest = args.output / f"{seed}-{pair}.json"
                if dest.exists():
                    result = json.loads(dest.read_text())
                    assert result.get('reset_version') == 2 or task != 'PlaceFood-rf'
                    assert result.get('shader') == rf.Args.shader
                    assert result['weights'] == args.weights and result['limit'] == args.limit
                else:
                    print(time.ctime(), seed, pair, flush=True)
                    for i, kind in enumerate(pair):
                        if kind == "D" and i not in models:
                            w = Path(args.weights[i])
                            models[i] = rf.DP(task, int(w.stem), 150, id=i, ckpt_dir=str(w.parent))
                    result = Trial(env, task, models, seed, pair, args.limit, args.local).run()
                    result.update(reset_version=2, weights=args.weights, limit=args.limit, shader=rf.Args.shader)
                if initial is None:
                    initial = result["initial"]
                np.testing.assert_allclose(result["initial"], initial, atol=1e-6)
                if not dest.exists():
                    dest.with_suffix(".tmp").write_text(json.dumps(result))
                    dest.with_suffix(".tmp").replace(dest)
                    print(time.ctime(), pair, result["success"], result["sub"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
