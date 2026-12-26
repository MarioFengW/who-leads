"""Fit the local event predictor, then the frozen DP's event-conditioning adapter."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from demo_data import Demos, load_base, suffix, windows
from forecast import fit_timing
from event_model import EVENTS, EventModel, HISTORY, denoise_loss


def report(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def save(path, net, meta):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(meta, state=net.state_dict()), tmp)
    tmp.replace(path)


@torch.no_grad()
def forecast_metrics(net, data, val, args):
    net.eval()
    logits = []
    for t in val.split(args.batch):
        _, images, q, _, _ = data.batch(t, args.device)
        logits.append(net(images, q).cpu())
    x = torch.cat(logits)
    y = data.labels[val]
    event = y != 0
    return dict(nll=F.cross_entropy(x, y).item(),
                brier=((x.softmax(1) - F.one_hot(y, len(EVENTS)))**2).sum(1).mean().item(),
                recall=(x.argmax(1)[event] == y[event]).float().mean().item() if event.any() else None,
                false_alarm=(x.argmax(1)[~event] != 0).float().mean().item() if (~event).any() else None)


def fit_forecaster(net, data, train, val, args):
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.forecast_lr)
    best = float("inf")
    for epoch in range(args.forecast_epochs):
        net.train()
        for t in train[torch.randperm(len(train))].split(args.batch):
            _, images, state, labels, _ = data.batch(t, args.device)
            loss = F.cross_entropy(net(images, state), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        metrics = forecast_metrics(net, data, val, args)
        report(stage="forecast", epoch=epoch+1, **metrics)
        if metrics["nll"] < best:
            best = metrics["nll"]
            best_state = deepcopy(net.state_dict())
            best_metrics = dict(metrics, epoch=epoch+1)
    net.load_state_dict(best_state)
    net.eval().requires_grad_(False)
    net.adapter.requires_grad_(True)
    return best_metrics


def enrich(indices, labels, generator):
    """Keep all windows and add one set of event windows for adapter fitting."""
    positive = indices[labels[indices] != 0]
    if len(positive):
        extra = positive[torch.randint(len(positive), (len(indices)//2,), generator=generator)]
        indices = torch.cat((indices, extra))
    return indices[torch.randperm(len(indices), generator=generator)]


def diffusion_batch(base, actions, generator):
    noise = torch.randn(actions.shape, device=base.device, generator=generator)
    times = torch.randint(base.noise_scheduler.config.num_train_timesteps, (len(actions),),
                          device=base.device, generator=generator)
    return noise, times


@torch.no_grad()
def validate(base, net, data, val, args):
    # Match diffusion noise and timesteps across inputs and epochs.
    gen = torch.Generator(device=base.device).manual_seed(args.seed+1)
    errors = []
    for t in val.split(args.batch):
        ctx, rgb, q, y, actions = data.batch(t, base.device)
        noise, times = diffusion_batch(base, actions, gen)
        oracle = F.one_hot(y, len(EVENTS)).float()
        pred = net(rgb, q).softmax(1)
        conditions = (ctx, net.condition(ctx, net.prior), net.condition(ctx, pred),
                      net.condition(ctx, oracle))
        errors.append(torch.stack([denoise_loss(base, c, actions, noise, times)
                                   for c in conditions], 1).cpu())
    return dict(zip(("base", "prior", "soft", "oracle"), torch.cat(errors).mean(0).tolist()))


def fit_adapter(base, net, data, train, val, args, meta):
    opt = torch.optim.AdamW(net.adapter.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)
    val = enrich(val, data.labels, gen)
    if args.max_batches:
        val = val[:args.max_batches * args.batch]
    best = float("inf")
    for epoch in range(args.epochs):
        order = enrich(train, data.labels, gen)
        if args.max_batches:
            order = order[:args.max_batches * args.batch]
        for t in order.split(args.batch):
            ctx, rgb, q, labels, actions = data.batch(t, base.device)
            # Mix true events and the frozen local forecast to limit exposure bias.
            oracle = F.one_hot(labels, len(EVENTS)).float()
            prob = net(rgb, q).softmax(1)
            choose = torch.rand(len(t), 1, device=base.device) < args.teacher
            conditioned = net.condition(ctx, torch.where(choose, oracle, prob))
            noise, times = diffusion_batch(base, actions, None)
            loss = denoise_loss(base, conditioned, actions, noise, times).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.adapter.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        metrics = validate(base, net, data, val, args)
        report(stage="adapter", epoch=epoch+1, **metrics)
        if metrics["soft"] < best:
            best = metrics["soft"]
            save(args.out / "best.pt", net, dict(meta, epoch=epoch+1, denoising=metrics))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("arm0")
    p.add_argument("arm1")
    p.add_argument("out", type=Path)
    p.add_argument("--arm", type=int, choices=(0, 1), default=0)
    p.add_argument("--target", choices=("command", "arrival"), default="command")
    p.add_argument("--proprio", action="store_true", help="event forecast uses only prior own commands")
    p.add_argument("--legacy-forecast", action="store_true", help="original raw-frame training")
    p.add_argument("--max-false-alarm", type=float, default=.005)
    p.add_argument("--forecast-epochs", type=int, default=15)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--teacher", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--forecast-lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--encode-batch", type=int, default=32)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-batches", type=int, help="debug cap per adapter epoch and validation")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=100)
    args = p.parse_args()
    if (min(args.forecast_epochs, args.epochs, args.batch, args.encode_batch, args.lr, args.forecast_lr) <= 0
            or not 0 <= args.max_false_alarm <= 1 or not 0 <= args.teacher <= 1
            or (args.max_batches is not None and args.max_batches < 1)):
        p.error("Invalid count, learning rate or teacher probability")
    args.out.mkdir(parents=True, exist_ok=False)
    base = load_base(args.checkpoint, args.device)
    # Workspace initialization resets the seeds.
    torch.manual_seed(args.seed)
    paths = [args.arm0, args.arm1]
    data = Demos(base, paths, args.arm, args.target, args.limit, args.encode_batch)
    ids = np.random.default_rng(args.seed).permutation(len(data.ends))
    split = max(1, len(ids)//10)
    train = windows(data.ends, ids[split:])
    val = windows(data.ends, ids[:split])
    counts = data.labels[train].bincount(minlength=len(EVENTS))
    if not counts[0] or not counts[1:].sum():
        raise ValueError("Need both events and non-events. Check partner and gripper convention.")
    motion = args.target == "command" and not args.legacy_forecast
    net = EventModel(base.obs_feature_dim * HISTORY, args.proprio, motion=motion).to(base.device)
    net.prior.copy_(counts.float() / counts.sum())
    config = dict(vars(args), out=str(args.out))
    meta = dict(motion=motion, arm=args.arm, target=args.target, checkpoint=suffix(args.checkpoint),
                events=EVENTS, proprio=args.proprio, config=config, ends=data.ends.tolist(),
                validation=ids[:split].tolist())
    (args.out / "run.json").write_text(json.dumps(meta, indent=2))
    report(stage="data", events=EVENTS, train_counts=counts.tolist(),
           val_counts=data.labels[val].bincount(minlength=len(EVENTS)).tolist())
    if motion:
        meta["forecast"] = fit_timing(net, data, train, val, args, report)
    else:
        meta["forecast"] = fit_forecaster(net, data, train, val, args)
    fit_adapter(base, net, data, train, val, args, meta)


if __name__ == "__main__":
    main()
