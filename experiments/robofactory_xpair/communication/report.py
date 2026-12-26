"""Only score scenes with valid outcomes from both runs."""
from pathlib import Path
import sys

for task in sys.argv[1:] or ["PlaceFood-rf", "TwoRobotsStackCube-rf"]:
    data = {}
    for mode in ["Local", "Peer", "Joint"]:
        folder = Path.home() / "RoboFactory_rx/robofactory/comm" / task / mode
        data[mode] = {int(p.stem): int(p.read_text()) for p in folder.glob("[0-9]*.txt")
                      if p.read_text().strip() in ("0", "1") and 1000 <= int(p.stem) <= 1049}
    a, b, joint = data.values()
    scenes = sorted(a.keys() & b.keys())
    wins = [s for s in scenes if b[s] > a[s]]
    losses = [s for s in scenes if b[s] < a[s]]
    print(task, len(scenes), "pairs, local", sum(a[s] for s in scenes),
          "peer", sum(b[s] for s in scenes), "gained", wins, "lost", losses)
    matched = sorted(a.keys() & joint.keys())
    if matched:
        print(task, len(matched), "Local vs Joint scenes", sum(a[s] for s in matched),
              sum(joint[s] for s in matched), "gained", [s for s in matched if joint[s]>a[s]],
              "lost", [s for s in matched if joint[s]<a[s]])
    shared = sorted(a.keys() & b.keys() & joint.keys())
    if shared:
        print(task, len(shared), "matched triples",
              {k: sum(scores[s] for s in shared) for k, scores in data.items()})
    if sys.argv[1:] and len(scenes) != 50:
        raise SystemExit("Incomplete evaluation")
