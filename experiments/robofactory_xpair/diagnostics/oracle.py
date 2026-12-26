"""Run the stock fast evaluator with a timing gate before sub-action execution."""
import hashlib
import inspect
import json
import os
import numpy as np
from trace import rf, sample
from gates import Gate

gate = Gate(os.environ['MODE'])
last = None
mask = None
step = 0


def intervene(env, action, j, max_step):
    global last, mask, step
    if j == 0:
        if last is None:
            last = [np.append(a.robot.get_qpos()[0,:7].cpu().numpy(), 1.) for a in env.agent.agents]
        previous = [float(a[-1]) for a in last]
        proposed = [float(action[f'panda-{i}'][-1]) for i in range(2)]
        # Only oracle gates see the simulator state.
        if gate.mode in ('base','fixed'):
            dist, width = None, None
        else:
            arms = sample(env, action, step)['arms']
            dist = [a['distance'] for a in arms]
            width = [a['width'] for a in arms]
        mask = gate.choose(step, dist, width, previous, proposed)
        if mask != ['pass','pass']:
            print('GATE', json.dumps(dict(sub=step+1, mask=mask, dist=dist, width=width,
                                         previous=previous, proposed=proposed)))
    for i, mode in enumerate(mask):
        if mode == 'pass':
            continue
        key = f'panda-{i}'
        # Do not mutate stored TOPP paths.
        cmd = action[key].copy()
        if mode in ('freeze','clamp'):
            cmd[:7] = last[i][:7]
        if mode in ('freeze','open'):
            cmd[-1] = last[i][-1]
        action[key] = cmd
    if j == max_step-1:
        last = [action[f'panda-{i}'].copy() for i in range(2)]
        step += 1


class Observed(rf.gym.Wrapper):
    def step(self, action):
        result = super().step(action)
        row = sample(self.unwrapped, action, step)
        row['success'] = bool(result[-1]['success'].item())
        print('TRACE', json.dumps(row, allow_nan=False), flush=True)
        return result


def main():
    gpu = os.environ.get('RF_POLICY_DEVICE') == 'cuda:0'
    if gpu:
        if rf.torch.cuda.device_count() != 1 or os.environ.get('RF_RENDER_BACKEND') != 'gpu':
            raise ValueError('GPU protocol requires one visible GPU')
        rf.torch.backends.cudnn.benchmark = False
        rf.torch.backends.cudnn.deterministic = True
    else:
        if rf.torch.cuda.is_available() or os.environ.get('RF_POLICY_DEVICE') != 'cpu' or os.environ.get('RF_RENDER_BACKEND') != 'cpu':
            raise ValueError('CPU protocol requires CUDA disabled')
        rf.torch.cuda.synchronize = lambda: None
    args = rf.tyro.cli(rf.Args)
    if not args.fast or args.config != 'configs/table/lift_barrier.yaml':
        raise ValueError('Lift Barrier --fast required')
    make = rf.gym.make
    rf.gym.make = lambda *a, **kw: Observed(make(*a, **kw))
    # Preserve original sampling order within each scene/perturbation. Check
    # the RNG state before every arm call including after paths diverge.
    original = rf.DP.get_action
    def logged(self, *a, **kw):
        state = rf.torch.get_rng_state().numpy().tobytes()
        if gpu:
            state += rf.torch.cuda.get_rng_state().numpy().tobytes()
        digest = hashlib.sha256(state).hexdigest()[:20]
        print('RNG', digest)
        return original(self, *a, **kw)
    rf.DP.get_action = logged
    src = inspect.getsource(rf.main)
    anchor = '                if args.fast and j < max_step - 1:'
    if src.count(anchor) != 1:
        raise ValueError('unexpected evaluator version')
    src = src.replace(anchor, '                intervene(env.unwrapped, true_action, j, max_step)\n'+anchor)
    scope = dict(vars(rf), intervene=intervene)
    exec(compile(src, '<instrumented eval_multi_dp.main>', 'exec'), scope)
    scope['main'](args)
    print('WAITS', json.dumps(gate.waits))


if __name__ == '__main__':
    main()
