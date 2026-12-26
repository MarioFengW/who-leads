"""Count paired outcome changes. Never pool baseline failures into delay losses."""
from pathlib import Path
import csv
import sys
from report import read


def paired(data):
    for cond in ('late', 'reverse', 'slow'):
        pairs = [(s, row['normal'], row[cond]) for s, row in sorted(data.items())
                 if 'normal' in row and cond in row]
        if not pairs:
            continue
        lost = [s for s, n, p in pairs if n and not p]
        gains = [s for s, n, p in pairs if not n and p]
        yield [cond, len(pairs), sum(n for _, n, _ in pairs), sum(p for _, _, p in pairs),
               len(lost), len(gains), sum(not n and not p for _, n, p in pairs),
               ' '.join(lost), ' '.join(gains)]


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'rf_logs/failure-lb'
    data = {}
    for p in root.glob('*.log'):
        seed, cond = p.stem.split('_')
        if cond != 'control':
            data.setdefault(seed, {})[cond] = read(p)[-1]['success']
    out = csv.writer(sys.stdout)
    out.writerow(['condition','paired','normal_success','perturbed_success','lost','gained',
                  'both_failed','lost_scenes','gained_scenes'])
    out.writerows(paired(data))
