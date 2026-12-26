"""CPU-only timing audit. Run with the PC robofactory Python, redirect stdout to CSV.
Indices count recorded commands, not simulation seconds or observed physical contact.
"""
import csv
from pathlib import Path
import sys

import h5py
import numpy as np


def arm_events(actions):
    grip = actions[:, -1]
    start = np.flatnonzero(grip < .999)[0]
    close = np.flatnonzero(grip <= 0)[0]
    release = np.flatnonzero((grip[1:] > 0) & (grip[:-1] <= 0)) + 1
    # Count consecutive repeated joint targets just before the close ramp.
    moves = np.linalg.norm(np.diff(actions[:start, :7], axis=0), axis=1)
    moving = np.flatnonzero(moves > 1e-6)
    hold = len(moves) - moving[-1] - 1 if len(moving) else len(moves)
    return start, close, release[0] if len(release) else None, hold


def main():
    writer = csv.writer(sys.stdout)
    writer.writerow(['dataset', 'episode'] + [f'{name}_{arm}' for arm in (0, 1)
                    for name in ('start', 'close_midpoint', 'release_midpoint', 'hold_steps')])
    for task in ('LiftBarrier', 'LiftBarrierJit', 'LiftBarrierRx', 'PassShoe'):
        repo = 'RoboFactory_rx' if task == 'LiftBarrierRx' else 'RoboFactory'
        path = Path.home() / repo / 'robofactory/data/h5_data' / f'{task}-rf.h5'
        with h5py.File(path, 'r') as data:
            for key in sorted(k for k in data if k.startswith('traj_')):
                actions = data[key]['actions']
                writer.writerow([task, key, *arm_events(actions['panda-0'][:]),
                                 *arm_events(actions['panda-1'][:])])


if __name__ == '__main__':
    main()
