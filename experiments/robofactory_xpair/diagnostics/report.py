"""Summarize complete scenes only. Grasp means ManiSkill's two-finger force test."""
import csv
import json
import re
import sys
from pathlib import Path


def read(p):
    lines = p.read_text().splitlines()
    steps, ticks = map(int, re.fullmatch(r'iterations (\d+) env_steps (\d+)', lines[-2]).groups())
    if lines[-1] not in ('success', 'failed'):
        raise ValueError(p)
    ok = lines[-1] == 'success'
    rows = [json.loads(l[6:]) for l in lines if l.startswith('TRACE ')]
    if (len(rows) != 6*(steps - int(not ok)) or rows[-1]['tick'] != ticks
            or rows[-1]['success'] != ok
            or any(r['sub'] != i for i, r in enumerate(rows, 1))):
        raise ValueError(p)
    return rows


def height_gap(r):
    # Two local contact points differ by 444 mm along object x.
    # R[2,0] converts the local x axis to world z for a wxyz quaternion.
    w, x, y, z = r['quat']
    return round(abs(444 * 2 * (x*z - w*y)))


def summarize(rows):
    result = dict(success=int(rows[-1]['success']), subactions=len(rows),
                  max_z_mm=round(1000*max(r['xyz'][2] for r in rows)),
                  both_steps=sum(all(a['grasp'] for a in r['arms']) for r in rows))
    peak = max(rows, key=lambda r: r['xyz'][2])
    result['handle_height_gap_at_peak_mm'] = height_gap(peak)
    for i in range(2):
        arm = [r['arms'][i] for r in rows]
        result[f'dist{i}_at_peak_mm'] = round(1000*peak['arms'][i]['distance'])
        close = next((j for j,a in enumerate(arm) if a['cmd'] <= 0), None)
        result[f'close{i}'] = close+1 if close is not None else None
        result[f'dist{i}_at_close_mm'] = round(1000*arm[close]['distance']) if close is not None else None
        result[f'first_grasp{i}'] = next((j for j,a in enumerate(arm,1) if a['grasp']), None)
        result[f'grasp_steps{i}'] = sum(a['grasp'] for a in arm)
        result[f'end_grasp{i}'] = int(arm[-1]['grasp'])
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'rf_logs/failure-lb'
    writer = None
    for path in sorted(root.glob('*.log')):
        seed, cond = path.stem.split('_')
        if cond == 'control':
            if path.read_text().splitlines()[-2:] != (root/f'{seed}_normal.log').read_text().splitlines()[-2:]:
                raise ValueError('Control disagrees on outcome or duration')
            continue
        record = dict(scene=seed, condition=cond, **summarize(read(path)))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=record)
            writer.writeheader()
        writer.writerow(record)
