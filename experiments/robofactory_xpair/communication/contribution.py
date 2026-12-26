"""Intervene on fixed commands to measure task dependence on each role and relative timing."""
from pathlib import Path
import argparse
import json
import os
import numpy as np
from partners import Trial, rf, torch, reset_scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['PlaceFood-rf','TwoRobotsStackCube-rf'])
    parser.add_argument('--source', choices=['EE','DD'], default='EE')
    parser.add_argument('--start', type=int, default=1000)
    parser.add_argument('--stop', type=int, default=1050)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    assert os.environ.get('RF_POLICY_DEVICE') == 'cpu' and not torch.cuda.is_available()
    torch.cuda.synchronize = lambda *a, **kw: None
    food = args.task == 'PlaceFood-rf'
    config = 'configs/table/' + ('place_food' if food else 'two_robots_stack_cube') + '.yaml'
    root = Path.home() / 'rf_logs' / 'contribution' / ('PlaceFood-closed' if food else args.task) / args.source
    root.mkdir(parents=True, exist_ok=True)
    env = rf.gym.make(args.task, config=config, obs_mode='rgb', control_mode='pd_joint_pos',
                      render_mode='sensors', reward_mode='dense', sim_backend='cpu',
                      render_backend='cpu', enable_shadow=True, parallel_in_single_scene=False,
                      sensor_configs=dict(shader_pack=rf.Args.shader),
                      human_render_camera_configs=dict(shader_pack=rf.Args.shader),
                      viewer_camera_configs=dict(shader_pack=rf.Args.shader))
    u = env.unwrapped
    models = {}
    if args.source == 'DD':
        if food:
            weights = json.loads((Path.home()/'rf_logs/partners/food-default/1000-DD.json').read_text())['weights']
        else:
            weights = [f'Local{args.task}_Agent{i}_150_seed100_ep60/60.ckpt' for i in range(2)]
        for i,w in enumerate(weights):
            models[i] = rf.DP(args.task, int(Path(w).stem), 150, id=i, ckpt_dir=str(Path(w).parent))
    step = u._step_action
    keys = ['panda-0','panda-1']
    dt = float(u.control_timestep)
    try:
        for seed in range(args.start, args.stop, args.stride):
            target = root/f'{seed}.json'
            if target.exists():
                continue
            commands = []
            def capture(action):
                if isinstance(action, dict) and all(k in action for k in keys):
                    commands.append(np.stack([np.asarray(action[k]).reshape(8).copy() for k in keys]))
                return step(action)
            trial = Trial(env,args.task,models,seed,args.source,200,not food)
            u._step_action = capture
            try:
                record = trial.run()
            finally:
                u._step_action = step
            assert len(commands) == record['steps'], (len(commands), record['steps'])
            commands = np.asarray(commands)
            n = len(commands)
            delay = round(2.0/dt)
            def replay(idle=None, late=None, extra=0):
                np.random.seed(seed)
                obs,_ = reset_scene(env, args.task, seed)
                np.testing.assert_allclose(trial.positions(), record['initial'], atol=1e-6)
                home = [np.append(obs['agent'][k]['qpos'][0,:7].numpy(),1.) for k in keys]
                peak_lid = 0.
                for t in range(n+extra):
                    action = {}
                    for i,k in enumerate(keys):
                        index = t - (delay if late == i else 0)
                        action[k] = home[i] if i == idle or index < 0 else commands[min(index,n-1),i]
                    step(action)
                    u._elapsed_steps += 1
                    if food:
                        peak_lid = max(peak_lid, float(u.pot.get_qpos()[0,0]))
                if food and idle == 1:
                    lid_check.append(peak_lid)
                return bool(u.evaluate()['success'].item())
            lid_check = []
            normal = replay()
            result = dict(scene=seed, recorded=record['success'], replay=normal, ticks=n, dt=dt,
                          idle0=replay(idle=0), idle1=replay(idle=1),
                          padded=replay(extra=delay), late0=replay(late=0,extra=delay),
                          late1=replay(late=1,extra=delay))
            result["idle1_lid_peak"] = lid_check
            np.savez_compressed(root/f'{seed}.npz', commands=commands)
            target.with_suffix('.tmp').write_text(json.dumps(result))
            target.with_suffix('.tmp').replace(target)
            print(result,flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
