"""Paired counts. EE uses the script's final condition. All D pairs use DP chunk boundaries."""
from collections import Counter
from pathlib import Path
import json
import sys

for root in map(Path, sys.argv[1:]):
    pairs = ['EE', 'DE', 'ED', 'DD']
    rows = {}
    for path in root.glob('*.json'):
        r = json.loads(path.read_text())
        assert len(r['trace']) == r['sub'] and r['trace'][-1][0] == r['steps']
        rows.setdefault(r['scene'], {})[r['pair']] = r
    full = {s: d for s, d in rows.items() if all(k in d for k in pairs)}
    print(root.name, len(full), 'complete matched scenes')
    for pair in pairs:
        batch = [d[pair] for d in full.values()]
        print(pair, sum(r['success'] for r in batch), 'successes,',
              sum(r['fallbacks'] for r in batch), 'TOPP fallbacks')
    good = {s: d for s, d in full.items() if d['EE']['success']}
    print('EE succeeded, patterns in DE ED DD order',
          Counter(''.join(str(int(d[k]['success'])) for k in pairs[1:]) for d in good.values()))
    print('Both mixed pairs succeed and DD fails',
          sorted(s for s, d in good.items() if d['DE']['success'] and d['ED']['success']
                 and not d['DD']['success']))
