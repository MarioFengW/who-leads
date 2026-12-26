"""Memory-light replacement for parse_h5_to_pkl_multi.py + parse_pkl_to_zarr_dp.py (same output).
Reads one episode at a time from the ManiSkill h5 and appends to each agent's zarr, so large tasks
(e.g. PassShoe) fit in RAM. Fields match parse_pkl_to_zarr_dp.py: head_camera (NCHW uint8),
tcp_action / state / action (= the agent's joint action), meta/episode_ends.
Also writes partner_future: the other arm's joint action RF_AUX_AHEAD (default 10) steps later, clamped at
the episode end (target of the optional partner-prediction head; ignored by normal training).
Usage: python h5_to_zarr_stream.py <task_name> <load_num> <agent_num> [out_name]   (run from robofactory/)"""
import os
import sys, json, h5py, numpy as np, zarr
task, num, nag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out_name = sys.argv[4] if len(sys.argv) > 4 else task
ahead = int(os.environ.get('RF_AUX_AHEAD', '10'))
eps = json.load(open(f'data/h5_data/{task}.json'))['episodes'][:num]
f = h5py.File(f'data/h5_data/{task}.h5', 'r')
comp = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
outs, totals, ends = [], [0] * nag, [[] for _ in range(nag)]
for a in range(nag):
    root = zarr.group(f'data/zarr_data/{out_name}_Agent{a}_{num}.zarr', overwrite=True)
    outs.append(root)
for k, ep in enumerate(eps):
    tr = f[f"traj_{ep['episode_id']}"]
    L = tr['actions']['panda-0'].shape[0]
    acts = [tr['actions'][f'panda-{a}'][:L].astype('float32') for a in range(nag)]
    for a in range(nag):
        rgb = tr['obs']['sensor_data'][f'head_camera_agent{a}']['rgb'][:L]
        act = tr['actions'][f'panda-{a}'][:L].astype('float32')
        n = min(L, len(rgb)); rgb = np.moveaxis(rgb[:n], -1, 1); act = act[:n]
        p = acts[(a + 1) % nag]
        fut = p[np.minimum(np.arange(n) + ahead, len(p) - 1)]
        r = outs[a]
        if k == 0:
            r.create_dataset('data/head_camera', data=rgb, chunks=(100, *rgb.shape[1:]), compressor=comp)
            for name in ('tcp_action', 'state', 'action'):
                r.create_dataset(f'data/{name}', data=act, chunks=(100, act.shape[1]), dtype='float32', compressor=comp)
            r.create_dataset('data/partner_future', data=fut, chunks=(100, fut.shape[1]), dtype='float32', compressor=comp)
        else:
            r['data/head_camera'].append(rgb)
            for name in ('tcp_action', 'state', 'action'):
                r[f'data/{name}'].append(act)
            r['data/partner_future'].append(fut)
        totals[a] += n; ends[a].append(totals[a])
    print(f'episode {k + 1}/{len(eps)}', end='\r', flush=True)
for a in range(nag):
    outs[a].create_dataset('meta/episode_ends', data=np.array(ends[a]), dtype='int64', compressor=comp)
print('\ndone', totals)
