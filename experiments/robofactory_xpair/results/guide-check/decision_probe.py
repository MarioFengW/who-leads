"""Offline Lift Barrier hold/close test. Run with compat folder on PYTHONPATH."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import zarr
from model import Guide, resize

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('guide', type=Path)
p.add_argument('ego', type=Path, help='arm 0 Zarr')
p.add_argument('partner', type=Path, help='aligned arm 1 Zarr')
p.add_argument('output', type=Path)
p.add_argument('--validation-only', action='store_true',
               help='only when the stores are those used to train the guide')
args = p.parse_args()
ck = torch.load(args.guide, weights_only=True, map_location='cpu')
assert ck['ego'] == 0
g = Guide()
g.load_state_dict(ck['state'])
g.eval()
own, other = [zarr.open(str(s), 'r') for s in (args.ego, args.partner)]
ends = own['meta/episode_ends'][:]
assert np.array_equal(ends, other['meta/episode_ends'][:])
a, b = own['data/action'][:], other['data/action'][:]
records = []
modes = ['mean', 'predicted', 'actual_joints', 'actual_gripper', 'actual_both']
for e, (l, r) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
    if args.validation_only and e not in ck['validation_episodes']:
        continue
    closes = np.flatnonzero(a[l:r, -1] < .99)
    if not len(closes):
        continue
    t = l + closes[0]
    w = t - 12
    # Ego has already arrived. The partner's approach is still in progress.
    if w-l < 3 or t+6 > r or np.max(abs(a[w-3:t] - a[t-1])) > .002:
        continue
    if np.linalg.norm(b[w, :7] - b[t-1, :7]) < .02:
        continue
    hold = np.repeat(a[t-1:t], 6, 0)
    close = a[t:t+6]
    c = (torch.from_numpy(np.stack([hold, close])) - g.mean[0]) / g.scale[0]
    frames = own['data/head_camera'][w-2:t+1]
    imgs = resize(torch.from_numpy(np.stack([frames[:3], frames[-3:]])).flatten(0, 1)/255).reshape(2, 3, 3, 64, 80)
    states = torch.from_numpy(np.stack([a[w-3:w], a[t-3:t]]))
    true = (torch.from_numpy(np.stack([b[w:w+6], b[t:t+6]])) - g.mean[1]) / g.scale[1]
    with torch.no_grad():
        pred = g.predict(imgs, states)
        joints, gripper = pred.clone(), pred.clone()
        joints[:, :, :7] = true[:, :, :7]
        gripper[:, :, 7] = true[:, :, 7]
        scores = g.scores(c, torch.cat([torch.zeros_like(pred), pred, joints, gripper, true]))
        records.append([e, w-l, t-l, *(scores[1] - scores[0]).numpy()])
if not records:
    raise SystemExit('No qualifying pairs')
with args.output.open('x') as f:
    writer = csv.writer(f)
    writer.writerow(['episode', 'early', 'ready'] + [f'{m}_{s}' for m in modes for s in ('early', 'ready')])
    writer.writerows(records)
print('paired episodes', len(records))
for j, name in enumerate(modes):
    s = np.array(records)[:, 3+j*2:5+j*2]
    print(name, 'hold early', sum(s[:, 0] < 0), 'close when ready', sum(s[:, 1] > 0),
          'both', sum((s[:, 0] < 0) & (s[:, 1] > 0)))
