"""Retrain only the event-conditioning adapter on top of a frozen (corrected) predictor.

The frozen predictor checkpoint supplies the forecaster weights, class prior, split and
data paths. The adapter is reinitialized to zero, so the result starts as the base DP.
Training uses the predictor's own fit episodes, checkpoint selection its tuning episodes,
and the original 15 validation episodes stay untouched for offline diagnostics.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from demo_data import Demos, load_base, suffix, windows
from event_model import load_net
from train import fit_adapter, report


def digest(tensors):
    h = hashlib.sha256()
    for name, x in sorted(tensors.items()):
        h.update(name.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def frozen_state(net):
    return {k: v for k, v in net.state_dict().items() if not k.startswith("adapter.")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictor", type=Path, help="best.pt from refit.py")
    p.add_argument("out", type=Path)
    p.add_argument("--teacher", type=float, required=True,
                   help="probability of conditioning on the recorded event instead of the forecast")
    p.add_argument("--center", action="store_true", help="condition on forecast minus class prior")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--max-batches", type=int)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not 0 <= args.teacher <= 1 or min(args.epochs, args.lr, args.batch) <= 0:
        p.error("Invalid teacher probability or training settings")
    source = torch.load(args.predictor, map_location="cpu", weights_only=True)
    cfg = source["config"]
    if source["target"] != "command" or "refit" not in source:
        p.error("Expected a refit command predictor")
    base = load_base(cfg["checkpoint"], args.device)
    base_hash = digest(base.state_dict())
    net, payload = load_net(args.predictor, base, cfg["arm"], suffix(cfg["checkpoint"]))
    net.center = args.center
    predictor_hash = digest(frozen_state(net))
    if predictor_hash != digest({k: v for k, v in source["state"].items() if not k.startswith("adapter.")}):
        raise RuntimeError("Loaded predictor differs from file")
    net.requires_grad_(False).eval()
    torch.nn.init.zeros_(net.adapter.weight)
    net.adapter.requires_grad_(True)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    data = Demos(base, [cfg["arm0"], cfg["arm1"]], cfg["arm"], "command", cfg["limit"], cfg["encode_batch"])
    if data.ends.tolist() != payload["ends"]:
        raise ValueError("Episode boundaries changed")
    refit = payload["refit"]
    train, tune = windows(data.ends, refit["train_ids"]), windows(data.ends, refit["tune_ids"])
    report(stage="data", train=len(train), tune=len(tune),
           train_counts=data.labels[train].bincount(minlength=5).tolist())
    meta = {k: v for k, v in payload.items() if k != "state"}
    meta.update(center=args.center, config=dict(cfg, out=str(args.out), teacher=args.teacher,
                                                epochs=args.epochs, lr=args.lr, batch=args.batch),
                adapter_retrain=dict(vars(args), predictor=str(args.predictor), out=str(args.out),
                                     predictor_sha256=predictor_hash, base_sha256=base_hash))
    (args.out / "run.json").write_text(json.dumps(meta, indent=2, default=str))
    fit_adapter(base, net, data, train, tune, args, meta)
    after = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
    checks = dict(
        predictor_unchanged=digest({k: v for k, v in after["state"].items() if not k.startswith("adapter.")}) == predictor_hash,
        live_predictor_unchanged=digest(frozen_state(net)) == predictor_hash,
        base_unchanged=digest(base.state_dict()) == base_hash,
        adapter_norm=after["state"]["adapter.weight"].norm().item())
    report(stage="checks", **checks)
    if not all(v for k, v in checks.items() if k != "adapter_norm"):
        raise RuntimeError(f"Frozen weights changed: {checks}")
    (args.out / "checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
