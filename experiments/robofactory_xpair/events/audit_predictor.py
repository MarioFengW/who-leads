"""Compare an old and new predictor on the original validation set or independent paired stores."""
import argparse
import json

import numpy as np
import torch

from demo_data import Demos, load_base, suffix, windows
from event_model import EVENTS, load_net
from forecast import metrics, predict


def timing_report(logits, labels, frames, ends):
    result = metrics(logits, labels)
    guesses = logits.argmax(1)
    episode = np.searchsorted(ends, frames.numpy(), side='right')
    for i, name in enumerate(EVENTS[1:], start=1):
        target = labels == i
        selected = guesses == i
        hits = target & selected
        if not (target | selected).any():
            continue
        result[name] = dict(correct=int(hits.sum()), positive=int(target.sum()),
                            predicted=int(selected.sum()),
                            episodes_hit=len(set(episode[hits.numpy()])),
                            episodes_positive=len(set(episode[target.numpy()])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--checkpoint", help="Override path to the original base checkpoint")
    parser.add_argument("--stores", nargs=2, help="Independent stores. Uses every episode.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    old = torch.load(args.before, weights_only=True, map_location="cpu")
    cfg = old["config"]
    arm = old["arm"]
    path = args.checkpoint or cfg["checkpoint"]
    base = load_base(path, args.device)
    paths = args.stores or [cfg["arm0"], cfg["arm1"]]
    data = Demos(base, paths, arm, old["target"], None if args.stores else cfg["limit"],
                 cfg["encode_batch"], forecast_only=True)
    if not args.stores and data.ends.tolist() != old["ends"]:
        raise ValueError("Episode boundaries changed")
    ids = range(len(data.ends)) if args.stores else old["validation"]
    frames = windows(data.ends, ids)
    for label, source in (("before", args.before), ("after", args.after)):
        net, meta = load_net(source, base, arm, suffix(path))
        if old["target"] != meta["target"] or (not args.stores and
                (old["validation"] != meta["validation"] or old["ends"] != meta["ends"])):
            raise ValueError("Cannot compare different targets or validation splits")
        logits = predict(net, data.rgb.to(base.device), data.state.to(base.device), frames, 128)
        stats = timing_report(logits, data.labels[frames], frames, data.ends)
        print(json.dumps(dict(model=label, episodes=len(ids), **stats), allow_nan=False))


if __name__ == "__main__":
    main()
