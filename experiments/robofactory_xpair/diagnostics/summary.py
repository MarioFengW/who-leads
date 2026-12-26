"""Group trace signatures without treating a missed sensor reading as proof of a miss."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from report import read, summarize


def signature(r):
    if r['success']:
        return 'success'
    if not r['grasp_steps0'] and not r['grasp_steps1']:
        return 'neither'
    for i in (0, 1):
        if not r[f'grasp_steps{i}']:
            return f'only_arm{1-i}'
    if not r['both_steps']:
        return 'disjoint'
    if not (r['end_grasp0'] and r['end_grasp1']):
        return 'lost_overlap'
    return 'both_at_timeout'


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'rf_logs/failure-lb'
    cases = defaultdict(dict)
    for p in sorted(root.glob('*.log')):
        scene, cond = p.stem.split('_')
        if cond != 'control':
            cases[cond][scene] = signature(summarize(read(p)))
    for cond, data in cases.items():
        print(cond, len(data), dict(Counter(data.values())))
        if cond != 'normal':
            normal = cases.get('normal', {})
            matched = [v for s,v in data.items() if normal.get(s)=='success']
            print('  among normal successes',len(matched),dict(Counter(matched)))
