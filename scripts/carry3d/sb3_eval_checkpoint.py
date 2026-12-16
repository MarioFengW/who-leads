"""Eval-only: score a saved sb3_pair checkpoint (model_<N>_steps.zip + matching
model_vecnormalize_<N>_steps.pkl) with the same evaluate() as the final model.
usage: sb3_eval_checkpoint.py RUN_DIR STEPS OUT_JSON [--recurrent]"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts/carry3d")
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from sb3_pair import PairEnv, RobotVecEnv, evaluate  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("steps", type=int)
p.add_argument("out", type=Path)
p.add_argument("--recurrent", action="store_true")
p.add_argument("--eval-goals", type=float, nargs="+", default=[-0.9, -0.45, 0.0, 0.45, 0.9])
a = p.parse_args()
from sb3_pair import refuse_post_range  # noqa: E402
refuse_post_range(None, 'sb3_eval_checkpoint', a.run)  # legacy sidecar, before loading
ck = a.run / "checkpoints"
venv = VecNormalize.load(str(ck / f"model_vecnormalize_{a.steps}_steps.pkl"),
                         RobotVecEnv(DummyVecEnv([lambda: PairEnv(0, 4.8, 0.25, 1.0)])))
venv.training = False
from sb3_pair import refuse_post_range, vecnorm_task, vecnorm_waypoint  # noqa: E402
refuse_post_range(venv, 'sb3_eval_checkpoint', a.run)
if vecnorm_waypoint(venv) is not None or vecnorm_task(venv) not in (None, "openfloor"):
    raise SystemExit(f"sb3_eval_checkpoint: {a.run} was trained on --task {vecnorm_task(venv)} "
                     f"{'with the waypoint ' if vecnorm_waypoint(venv) else ''}; this tool scores the Open Floor only "
                     "(use onepost_eval.py)")
if a.recurrent:
    from sb3_contrib import RecurrentPPO as Algo
else:
    from stable_baselines3 import PPO as Algo
model = Algo.load(ck / f"model_{a.steps}_steps.zip", device="cpu")
args = argparse.Namespace(width=4.8, success_radius=0.25, recurrent=a.recurrent,
                          eval_goals=a.eval_goals)
rows = evaluate(model, venv, args, ["both", "informed_minus", "informed_plus", "both_blind"])
a.out.write_text(json.dumps({"run": str(a.run), "steps": a.steps, "rows": rows}, indent=1) + "\n")
print(json.dumps([(r["mode"], r["goal_y"], r["ok25"]) for r in rows]))
