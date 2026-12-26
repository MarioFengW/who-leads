"""Paired replay effects. Positive values mean more successes with the original motion."""
import json
from pathlib import Path

for folder in sorted((Path.home()/'rf_logs/contribution').glob('*/*')):
    if not folder.is_dir() or folder.parent.name == "PlaceFood-rf":
        continue
    rows = [json.loads(f.read_text()) for f in sorted(folder.glob('*.json'))]
    valid = [r for r in rows if r['recorded']==r['replay']]
    print(folder.parent.name,folder.name,len(rows),'total',len(valid),'reproduced')
    if not valid:
        continue
    for k in ['idle0','idle1','late0','late1']:
        base = 'padded' if k.startswith('late') else 'replay'
        lost = sum(r[base] and not r[k] for r in valid)
        won = sum(r[k] and not r[base] for r in valid)
        print(k, sum(r[base] for r in valid),'to',sum(r[k] for r in valid),
              'lost',lost,'gained',won,'original advantage %.1f pp' % (100*(lost-won)/len(valid)))
