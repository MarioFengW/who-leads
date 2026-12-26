"""Paired, completed pilot trials only. + means success unique to row."""
import json
from pathlib import Path


def compare(scores, ref):
    common = scores.keys() & ref.keys()
    wins = sum(scores[k]>ref[k] for k in common)
    losses = sum(scores[k]<ref[k] for k in common)
    return f'+{wins}/-{losses} n={len(common)}' if common else '—'


def report(root):
    scores, logs = {}, {}
    for mode in sorted(root.glob('*')):
        if not mode.is_dir() or mode.name=='check':
            continue
        scores[mode.name] = rows = {}
        logs[mode.name] = stats = []
        for seed in range(1000,1010):
            f = mode/f'{seed}.txt'
            if f.exists() and f.read_text().strip() in ('0','1'):
                rows[seed] = int(f.read_text())
                if f.with_suffix('.json').exists():
                    stats.append(json.loads(f.with_suffix('.json').read_text()))
    print('\n',root.name)
    print('mode            wins   vs self         vs full         vs random       messages / available   triggered arms')
    for name,rows in scores.items():
        if not rows:
            continue
        keys = ['self','full',name.split('_')[0]+'_random']
        cmp = [compare(rows,scores.get(key,{})) if name!=key else '—' for key in keys]
        stats = logs[name]
        totals = ''
        if stats:
            got = sum(sum(s['received']) for s in stats)
            avail = sum(2*s['steps'] for s in stats)
            hits = sum(t is not None for s in stats for t in s['starts'])
            totals = f'{got}/{avail} ({len(stats)} logs)'
            if '_' in name:
                totals += f'    {hits}/{2*len(stats)}'
        print(f'{name:16}{sum(rows.values())}/{len(rows):<5}'+''.join(f'{c:16}' for c in cmp)+totals)


if __name__=='__main__':
    for task in ['stack','lift']:
        report(Path.home()/'rf_logs'/('intent-'+task))
