"""Does the learner steer along the route (field 0 direction) or straight at the goal? Over decisions
where the two directions differ by more than 30 degrees, compare the cosine of the learner's world
command with each."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))
from who_leads.rolecarry.bank import SceneBank, bank_name
banks = {t: SceneBank(REPO / "cache/rolecarry/banks" / bank_name(t, "eval", 0, 512)) for t in ("T1", "T4", "T8")}
for folder in sys.argv[1:]:
    cr, cs, cr_all, cs_all, n = [], [], [], [], 0
    for f in sorted(Path(folder).glob("ep*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"]))
        routes = banks[m["task"]].routes(m["bank_index"]); goal = np.asarray(routes.scene.goal)
        for b, aw in zip(z["bar"][::5], z["a_world"][::5]):
            if np.linalg.norm(aw) < 0.2 or np.hypot(*(goal - b)) < 1.0:
                continue
            r = routes.direction(b, 0); r = r / (np.linalg.norm(r) + 1e-9)
            s = (goal - b) / np.linalg.norm(goal - b); u = aw / np.linalg.norm(aw)
            cr_all.append(u @ r); cs_all.append(u @ s)
            if r @ s < np.cos(np.radians(30)):
                cr.append(u @ r); cs.append(u @ s)
    print(f"{folder}: all n={len(cr_all)} cos(route)={np.mean(cr_all):.2f} cos(straight)={np.mean(cs_all):.2f}"
          f" | where they differ >30deg n={len(cr)} cos(route)={np.mean(cr):.2f} cos(straight)={np.mean(cs):.2f}")
