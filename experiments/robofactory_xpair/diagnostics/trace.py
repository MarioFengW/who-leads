"""Read-only Lift Barrier instrumentation for eval_multi_dp.py --fast."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path('policy/Diffusion-Policy').resolve()))
import eval_multi_dp as rf
import numpy as np
import os


def sample(env, action, index):
    obj = env.barrier
    pose = obj.pose.to_transformation_matrix()[0].cpu().numpy()
    meta = env.annotation_data['barrier']
    arms = []
    for i, arm in enumerate(env.agent.agents):
        tcp = arm.tcp.pose.p[0].cpu().numpy()
        local = np.array(meta['contact_points_pose'][i+1])[:3, 3] * meta['scale']
        target = pose[:3, :3] @ local + pose[:3, 3]
        force = [float(env.scene.get_pairwise_contact_forces(f, obj).norm())
                 for f in (arm.finger1_link, arm.finger2_link)]
        arms.append(dict(tcp=tcp.tolist(), distance=float(np.linalg.norm(tcp-target)),
                         cmd=float(action[f'panda-{i}'][-1]),
                         width=float(arm.robot.get_qpos()[0, -2:].sum()),
                         force=force, grasp=bool(arm.is_grasping(obj).item())))
    return dict(sub=index, tick=int(env._elapsed_steps[0]), arms=arms,
                xyz=pose[:3, 3].tolist(), quat=obj.pose.q[0].tolist(),
                velocity=obj.linear_velocity[0].tolist())


class Trace(rf.gym.Wrapper):
    index = 0

    def step(self, action):
        result = super().step(action)
        self.index += 1
        row = sample(self.unwrapped, action, self.index)
        row['success'] = bool(result[-1]['success'].item())
        print('TRACE', json.dumps(row, allow_nan=False), flush=True)
        return result


if __name__ == '__main__':
    # ManiSkill syncs CUDA after rendering even with CPU sensors and CPU-only DP.
    if not rf.torch.cuda.is_available() and os.environ.get("RF_POLICY_DEVICE") == "cpu" and os.environ.get("RF_RENDER_BACKEND") == "cpu":
        rf.torch.cuda.synchronize = lambda: None
    args = rf.tyro.cli(rf.Args)
    if not args.fast or args.config != 'configs/table/lift_barrier.yaml':
        raise ValueError('Use --fast on Lift Barrier')
    make = rf.gym.make
    if not os.getenv("RF_TRACE_OFF"):
        rf.gym.make = lambda *a, **kw: Trace(make(*a, **kw))
    rf.main(args)
