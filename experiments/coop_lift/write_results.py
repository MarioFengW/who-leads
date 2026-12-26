"""Write RESULTS.md: one row per trained policy pair with its benchmark numbers."""
import json, sys, os
d = sys.argv[1]; out = sys.argv[2]
R = json.load(open(os.path.join(d, "eval_results.json")))
INFO = {
 "blind":        ("Blind", "own joints, hand, gripper + pot pose", "no"),
 "blind_side":   ("Blind + agreed route", "same as Blind + route flag", "yes"),
 "force_side":   ("Force + agreed route", "Blind + own wrist force/torque + route flag", "yes"),
 "force":        ("Force", "Blind + own wrist force/torque", "no"),
 "partner_side": ("Partner-aware + agreed route (upper bound)", "Blind + other arm's hand position + route flag", "yes"),
}
partners = ["each other", "scripted slow (0.5x)", "scripted fast (1.7x)", "scripted late start (+30)"]
L = ["# coop-lift results", "",
     "Each row is a pair of per-arm policies (arm 0 and arm 1, trained separately). Numbers are success rates over the episodes shown; half the episodes use the left route and half the right.",
     "Partners: *each other* = the two trained policies together. The scripted partners replace arm 1 with a scripted arm whose style never appeared in the demos (demos used speeds 0.6x to 1.4x and no delay).", "",
     "## Training setup (all rows)", "",
     "- Data: 240 scripted joint demos, route and speed (0.6x to 1.4x) randomized, action noise 0.08, labels are the clean expert actions.",
     "- Model: MLP 3x512, predicts 10-step action chunks, executes 5 then replans. Behavior cloning (MSE), 60 epochs, AdamW 1e-3, CPU.",
     "- Success: pot in goal area, lifted, tilt < 30 deg, both arms holding.", "",
     "## Phase 2: behavior cloning baselines (Dec 13, 2026)", "",
     "| ID | Policy | Sees | Route agreed? | " + " | ".join(p.replace("scripted ", "vs ") for p in partners) + " | Pillar hit (each other) |",
     "|---|---|---|---|" + "---|" * len(partners) + "---|"]
for k, tag in enumerate(["blind", "blind_side", "force", "force_side", "partner_side"], 1):
    if tag not in R: continue
    name, sees, side = INFO[tag]; rows = R[tag]; n = rows[partners[0]]["n"]
    cells = [f"{rows[p]['success']*100:.0f}%" for p in partners]
    L.append(f"| BC-{k} | {name} | {sees} | {side} | " + " | ".join(cells) + f" | {rows['each other']['hit']*100:.0f}% |")
L += ["", f"n = {n} episodes per cell. Raw numbers: policies/eval_results.json.", ""]
open(out, "w").write("\n".join(L)); print("\n".join(L))
