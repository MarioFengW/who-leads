"""Can the sideways rest be closed at all? P3S's stuck episodes, same scene, script inside the last metre (base_*.json, geo1m), by where the goal lay at the end of the policy's own episode."""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from stuck_read import *  # noqa: F403
B = {(e["name"], e["row"], e["task"], e["i"], e["seat"]): e for k in range(3) for e in json.loads((H / f"base_{k}.json").read_text()) if e["variant"] == "geo1m"}
r = {}
for e, x in zip(E, X):
    if e["name"][:3] != "P3S" or not len(x) or not (e["outcome"] == "timeout" and .25 <= e["d_end"] < 1.5): continue
    b = bar(x[-1:, 6:], x[-1:, :2])[0]; t = np.degrees(np.arctan2(abs(b[1]), b[0]))
    r.setdefault("behind" if t >= 135 else "sideways" if t >= 45 else "toward partner", []).append(B[e["name"], e["row"], e["task"], e["i"], e["seat"]]["outcome"])
for k, v in r.items(): print(k, len(v), {o: round(v.count(o) / len(v), 2) for o in ("success", "timeout", "collision", "detach")})
