"""Cache one frozen Local observation embedding per demo frame, never future actions."""
from pathlib import Path
import os
import sys

import h5py
import numpy as np
import torch
import zarr
from diffusion_policy.common.sampler import get_val_mask
import eval_multi_dp as rf

LIFT = os.environ.get('INTENT_TASK','stack') == 'lift'
TASK = "LiftBarrier-rf" if LIFT else "LocalTwoRobotsStackCube-rf"
DATA = Path.home()/'RoboFactory/robofactory/data' if LIFT else Path('data')
EPOCH = 150 if LIFT else 60


def policy(i, device):
    return rf.get_policy(f"checkpoints/{TASK}_Agent{i}_150_seed100_ep{EPOCH}/{EPOCH}.ckpt",
                         None, device).requires_grad_(False)


def targets(xyz, commands):
    # Fixed horizons in demonstration control steps. No samples cross episode ends.
    n = len(commands)
    t = np.arange(n)
    future = np.minimum(t[:, None]+[6,18,36], n)
    trace = xyz[future, :3].reshape(n,9)
    closed = (commands[future-1,7] < 0).astype('f')
    moving = np.linalg.norm(xyz[future[:,0],:3]-xyz[:n,:3],axis=-1) > .01
    return np.column_stack((trace, closed, moving)).astype('f')


@torch.no_grad()
def build(root, i):
    device = os.getenv('RF_POLICY_DEVICE','cuda:0')
    p = policy(i, device)
    data = zarr.open(f'{DATA}/zarr_data/{TASK}_Agent{i}_150.zarr','r')
    ends = data['meta/episode_ends'][:]
    actions = data['data/action'][:]
    states = data['data/state'][:]
    assert len(ends)==150 and np.all(states[:,8:]==0)
    hist, future, labels, val = [], [], [], []
    mask = get_val_mask(150, .02, 42)
    import json
    base = DATA/'h5_data' / (TASK if LIFT else TASK.replace('Local','Comm'))
    episodes = json.loads(base.with_suffix('.json').read_text())['episodes']
    with h5py.File(base.with_suffix('.h5'),'r') as f:
        for j,(lo,hi) in enumerate(zip([0,*ends[:-1]],ends)):
            a = actions[lo:hi]
            t = np.arange(lo, hi)
            hist.append(np.maximum(t[:,None]+[-2,-1,0],lo))
            future.append(np.clip(t[:,None]+np.arange(-2,6), lo, hi-1))
            tr = f["traj_"+str(episodes[j]['episode_id'])]
            if LIFT:
                from lift_inputs import tcp
                q = tr[f'obs/agent/panda-{i}/qpos'][:]
                xyz = tcp(q)
                np.testing.assert_allclose(a,tr[f'actions/panda-{i}'][:],atol=1e-6)
                states[lo+1:hi] = a[:-1]
                states[lo,:7] = q[0,:7]
                states[lo,7] = 1.
            else:
                xyz = tr['obs/extra/'+('left','right')[i]+'_arm_tcp'][:]
            assert len(xyz)==len(a)+1
            np.testing.assert_allclose(states[lo+1:hi,:8],a[:-1])
            labels.append(targets(xyz,a))
            val.extend([mask[j]]*len(a))
    z = []
    for start in range(0,len(actions),100):
        frames = data['data/head_camera'][start:start+100]
        for offset in range(0,len(frames),20):
            x = torch.as_tensor(frames[offset:offset+20], device=device).float()/255
            b = start+offset
            q = torch.as_tensor(states[b:b+len(x)],device=device)
            out = p.obs_encoder(p.normalizer.normalize({'head_cam':x,'agent_pos':q}))
            if LIFT:
                out = torch.nn.functional.pad(out,(0,8))
            z.append(out.cpu())
        if start%5000 == 0:
            print('arm', i, start, '/',len(actions),flush=True)
    z = torch.cat(z)
    assert z.shape == (len(actions),528) and torch.isfinite(z).all()
    a = p.normalizer['action'].normalize(torch.as_tensor(actions,device=device)).cpu()
    torch.save(dict(z=z, actions=a, hist=torch.tensor(np.vstack(hist)), future=torch.tensor(np.vstack(future)),
                    labels=torch.tensor(np.vstack(labels)), val=torch.tensor(np.asarray(val,dtype=bool))),root/f'arm{i}.tmp')
    (root/f'arm{i}.tmp').replace(root/f'arm{i}.pt')


if __name__ == '__main__':
    torch.set_num_threads(2)
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True,parents=True)
    for i in range(2):
        if not (root/f'arm{i}.pt').exists():
            build(root,i)
