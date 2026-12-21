"""Warm start of train_ppo.py (--init-from): the source's normalizer and weights, its inputs
placed where they sit in this run's Reader layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from lanes import run_cfg
from reader import TOUCH_DIM, policy_obs_dim

from who_leads.envs.tidycarry.obs import OBS_DIM


def reader_layout(cfg) -> tuple[int, int]:
    """(short windows, long windows) of a config (dict or namespace)."""
    cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    return int(cfg.get("reader") or 0), int(cfg.get("reader_long") or 0)


def input_map(src: tuple[int, int], new: tuple[int, int]) -> np.ndarray:
    """Where each input of a model with Reader layout `src` (short, long windows) sits in layout
    `new`: the base observation and time stay, short window i stays short window i, long window j
    stays long window j. New windows are extra inputs (start silent, so the warm-started robot acts
    exactly as before). Refuses a layout that drops windows."""
    if new[0] < src[0] or new[1] < src[1]:
        raise SystemExit(f"warm start: Reader layout {src} (short, long windows) cannot become "
                         f"{new}: windows would be dropped or relabelled")
    base = OBS_DIM + 1

    def win(start: int, k: int) -> list[int]:
        return list(range(start + k * TOUCH_DIM, start + (k + 1) * TOUCH_DIM))

    idx = list(range(base))
    for k in range(src[0]):
        idx += win(base, k)
    for k in range(src[1]):
        idx += win(base + new[0] * TOUCH_DIM, k)
    return np.array(idx, int)


def warm_start_normalizer(args) -> dict:
    """Load --init-from's normalizer and map its inputs to this run's Reader layout (input_map).
    Returns {"norm", "imap", "fresh", "n_old", "n_new"} for warm_start_policy."""
    import pickle

    src = Path(args.init_from)
    vn_src = src.with_name(src.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if src.name.startswith("model_") else src.with_name("vecnormalize.pkl")
    with open(vn_src, "rb") as f:
        old = pickle.load(f)
    fresh = np.where(old.obs_rms.var < 1e-6)[0] if args.fresh_reset else np.zeros(0, int)
    old.obs_rms.mean[fresh], old.obs_rms.var[fresh] = 0.0, 1.0
    n_old, n_new = old.obs_rms.mean.shape[0], policy_obs_dim(args.reader, args.reader_long)
    src_cfg = run_cfg(src)
    given = tuple(int(x) for x in args.init_layout.split(",")) if args.init_layout else None
    if given is not None and (len(given) != 2 or min(given) < 0):
        raise SystemExit(f"--init-layout must be SHORT,LONG windows, got {args.init_layout!r}")
    if src_cfg is not None:
        src_layout = reader_layout(src_cfg)
        if given is not None and given != src_layout:
            raise SystemExit(f"--init-layout {given} disagrees with {src}'s cmd.txt {src_layout}")
    elif given is not None:
        src_layout = given
    elif n_old == OBS_DIM + 1:  # no Reader inputs: nothing to place
        src_layout = (0, 0)
    else:  # width alone cannot tell short windows from long ones
        raise SystemExit(f"warm start: {src} has Reader inputs ({n_old} in all) but no cmd.txt "
                         f"to tell its layout; pass --init-layout SHORT,LONG")
    args.init_layout = f"{src_layout[0]},{src_layout[1]}"  # recorded in this run's cmd.txt
    imap = input_map(src_layout, reader_layout(args))
    if len(imap) != n_old:
        raise SystemExit(f"warm start: {src} has {n_old} inputs, its config says {len(imap)}")
    if n_old != n_new or not np.array_equal(imap, np.arange(n_new)):
        mean, var = np.zeros(n_new), np.ones(n_new)  # new inputs start silent
        mean[imap], var[imap] = old.obs_rms.mean, old.obs_rms.var
        old.obs_rms.mean, old.obs_rms.var = mean, var
    cap = getattr(args, "warm_norm_count", 0.0)
    if cap:  # opt-in only: a small count lets the first rollouts overwrite the saved statistics
        old.obs_rms.count = min(old.obs_rms.count, cap)
        old.ret_rms.count = min(old.ret_rms.count, cap)
    return {"norm": old, "imap": imap, "fresh": imap[fresh], "n_old": n_old, "n_new": n_new}


def warm_start_policy(model, args, warm: dict) -> None:
    """Copy --init-from's weights into `model`: first layers get each old input's column where
    that input now sits (new inputs: zero columns); a guess head may be added or dropped."""
    import torch
    from stable_baselines3.common.save_util import load_from_zip_file

    _, saved, _ = load_from_zip_file(str(args.init_from), device="cpu")
    state = saved["policy"]
    imap, n_old, n_new, fresh = warm["imap"], warm["n_old"], warm["n_new"], warm["fresh"]
    widened = []
    mine = model.policy.state_dict()
    moved = n_old != n_new or not np.array_equal(imap, np.arange(n_new))
    for key, w in mine.items():
        # first layers: same inputs where they now sit, new = 0; a --critic-lane critic's first
        # layer is wider than n_new (its privileged columns, after the actor's input: zero too)
        if key in state and key.endswith("0.weight") and (moved or w.shape[1] != n_new):
            assert state[key].shape == (w.shape[0], n_old), key
            grown = torch.zeros(w.shape[0], w.shape[1], dtype=state[key].dtype)
            grown[:, torch.as_tensor(imap)] = state[key]
            state[key] = grown
            widened.append(key)
        elif key in state:
            assert state[key].shape == w.shape, (key, state[key].shape, w.shape)
    new_head = [k for k in mine if k not in state]  # a guess head (or feed) the source lacks
    dropped = [k for k in state if k not in mine]  # a guess head this run does not use
    if any(k.startswith("guess_feed_net.") for k in dropped):  # the source acts on its guess
        raise SystemExit(f"warm start: {args.init_from} feeds its guess into its actions "
                         "(--guess-feed); dropping the feed would change how it acts, so continue "
                         "it with --guess-feed")
    assert all(k.startswith(("guess_net.", "guess_feed_net.", "advisor_net."))
               for k in new_head + dropped), \
        new_head + dropped
    state = {k: v for k, v in state.items() if k in mine}
    if widened or new_head or dropped:
        model.policy.load_state_dict({**mine, **state})
        print(f"warm start widened {widened} to {n_new} inputs; new {new_head}")
    else:
        model.set_parameters(str(args.init_from), exact_match=True, device="cpu")
    with torch.no_grad():
        for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
            net[0].weight[:, fresh] = 0.0
    print(f"warm start from {args.init_from}: {len(fresh)} fresh channels {fresh.tolist()}")
