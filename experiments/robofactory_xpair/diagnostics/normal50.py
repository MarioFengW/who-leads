"""Paired normal-timing results, restricted to complete triples."""
from pathlib import Path
import csv
import sys
from score import check


def evaluate(root, s):
    out = dict(scene=s)
    for mode in ('base','lift','both'):
        rows, draws, gates, waits = check(root/mode/f'{s}_normal.log', 'normal', mode)
        if mode == 'base':
            ref, noise = rows, draws
        else:
            n = min(len(noise),len(draws))
            if draws[:n] != noise[:n]:
                raise ValueError(f'{s} {mode} RNG mismatch')
            start = gates[0]['sub']-1 if gates else len(ref)
            if rows[:start]!=ref[:start] or (not gates and len(rows)!=len(ref)):
                raise ValueError(f'{s} {mode} diverged before first intervention')
        out[mode] = int(rows[-1]['success'])
        out[mode+'_steps'] = len(rows)
        out[mode+'_grasp_wait'] = waits['grasp']
        out[mode+'_lift_wait'] = waits['lift']
    return out


def publish(root, target):
    target.mkdir(parents=True, exist_ok=True)
    rows = [evaluate(root,s) for s in range(1000,1050)
            if all((root/m/f'{s}_normal.log').exists() for m in ('base','lift','both'))]
    if not rows:
        return
    with (target/'normal.tmp').open('w') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (target/'normal.tmp').replace(target/'normal.csv')
    with (target/'report.tmp').open('w') as f:
        print('# Normal timing, complete matched scenes only\n',file=f)
        print('|Scenes|Matched|No gate|B lift|B wins/losses|C both|C wins/losses|',file=f)
        print('|---|---:|---:|---:|---:|---:|---:|',file=f)
        for lo,hi in [(1000,1049),(1010,1049),(1000,1009)]:
            batch=[r for r in rows if lo<=r['scene']<=hi]
            if not batch:
                continue
            cells=[f'{lo}–{hi}',len(batch),sum(r['base'] for r in batch)]
            for m in ('lift','both'):
                diff=[r[m]-r['base'] for r in batch]
                cells.extend([sum(r[m] for r in batch),f'{diff.count(1)}/{diff.count(-1)}'])
            print('|'+'|'.join(map(str,cells))+'|',file=f)
        print('\nWins and losses compare each controller with the same policies running without a gate.',file=f)
    (target/'report.tmp').replace(target/'report.md')


if __name__=='__main__':
    publish(Path(sys.argv[1]),Path(sys.argv[2]))
