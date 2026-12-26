"""pick48.py TASK: the first 48 key-1 decision scenes of a task (v3's own rule), checking that the first 16 are the registered ones."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
import v4  # noqa: E402
v4.init()
import v3  # noqa: E402
t = sys.argv[1]; k = v4.TASKS.index(t); v3.TASKS = (t,)
b = [(k, t, *x[2:]) for x in v3._pick_decision_scenes(1, 48, 192)]
old = [x for x in json.loads((H.parent / "V4_eval/picked_key1.json").read_text()) if x[1] == t]
from who_leads.envs.tidycarry.scene import test_scenes  # noqa: E402
a, c = test_scenes(t, 16, key=1), test_scenes(t, 48, key=1)
print(t, len(b), "last index", b[-1][2], "first 16 as registered:", json.loads(json.dumps(b[:16])) == old, "| plain scenes 0-15 unchanged:", all(x == y for x, y in zip(a, c)))
(H / f"pick48_{t}.json").write_text(json.dumps(b))
