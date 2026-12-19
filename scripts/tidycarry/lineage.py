"""Who has met whom: the warm-start lineage of a trained robot, and the held-out stranger rule.

    python scripts/tidycarry/lineage.py MODEL.zip ...   # print chain, root and met roots

A robot's chain is its run, the run it was warm-started from (cmd.txt "init_from"), and so on back
to a run with no warm start. Its root is that first run's initial weights: "s<seed>" (plus
"/<net>" if the net is not 256,256 and "/r<W>" with a Reader), so two fresh runs with the same seed
are relatives. It has met: its own root and the root of every practice partner (cmd.txt "pool") of
every run in its chain.

docs/unified-env/strangers.json lists the TEST roots (never-met strangers for the stranger study).
`check_training` refuses a run whose warm start or practice partners have met a test root. Paths in
cmd.txt are absolute on the host that wrote them; everything after "runs/who-leads/" is looked up
under the local runs folder, so lineage works on any host with the same layout. Where an ancestor
folder is not on this host: a run's own lineage.json (train_ppo writes it at launch) is used first,
then the "aliases" of strangers.json (copies made without cmd.txt), then
docs/unified-env/lineage_index.json (old runs, keyed by folder path under runs/who-leads,
built by `--index CMD_TREE`); otherwise the root is "unknown:<folder>".
"""

from __future__ import annotations

import json
import sys
from functools import cache
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[2] / "docs" / "unified-env" / "strangers.json"
INDEX = REGISTRY.with_name("lineage_index.json")  # old runs, built from every host's cmd.txt
MARK = "runs/who-leads/"


def run_dir(model: str | Path) -> Path:
    p = Path(model)
    return p.parent.parent if p.parent.name == "checkpoints" else p.parent


def _runs_root(path: Path) -> Path | None:
    for q in path.absolute().parents:
        if q.name == "who-leads" and q.parent.name == "runs":
            return q
    return None


def localize(path: str, near: Path) -> Path:
    """`path` from some host's cmd.txt, under the runs folder that holds `near`."""
    root = _runs_root(near)
    if root is not None and MARK in path:
        return root / path.split(MARK, 1)[1]
    return Path(path)


def _cfg(run: Path) -> dict | None:
    f = run / "cmd.txt"
    if not f.exists():
        return None
    parts = f.read_text().split("\n", 1)
    try:
        return json.loads(parts[1])
    except (IndexError, json.JSONDecodeError):
        return None


def seed_root(cfg: dict) -> str:
    root = f"s{cfg.get('seed')}"
    if str(cfg.get("net", "256,256")) != "256,256":
        root += f"/{cfg['net']}"
    if cfg.get("reader"):
        root += f"/r{cfg['reader']}"
    return root


def pool_paths(cfg: dict) -> list[str]:
    return [x.split("=", 1)[1] for x in cfg["pool"].split(",")] if cfg.get("pool") else []


def _rel(run: Path, cfg: dict | None = None) -> str:
    """The run's folder path under runs/who-leads: from the output_dir in its cmd.txt (right for
    copies too, e.g. models gathered into an eval folder), else from the path itself, else just
    the folder name."""
    for p in (str(cfg.get("output_dir", "")) if cfg else "", str(run)):
        if MARK in p:
            return p.split(MARK, 1)[1].strip("/")
    return run.name


@cache
def _index() -> dict:
    return json.loads(INDEX.read_text()) if INDEX.exists() else {}


def _known(run: Path, cfg: dict | None) -> dict | None:
    """Root and met roots recorded for a run (its lineage.json, else the aliases, else the index),
    or None."""
    f = run / "lineage.json"
    if f.exists():
        t = json.loads(f.read_text())
        if "root" in t:
            return {"root": t["root"], "met": sorted(set(t.get("met", [])) | {t["root"]})}
    key = _rel(run, cfg)
    alias = registry().get("aliases", {}).get(key)
    if alias:
        return {"root": alias, "met": [alias]}
    return _index().get(key)


@cache
def lineage(model: str) -> dict:
    """{"chain": [run names, newest first], "root": str, "met": sorted roots, "partners": paths}"""
    run, chain, partners, extra = run_dir(model), [], [], set()
    for _ in range(100):
        cfg = _cfg(run)
        name = Path(cfg["output_dir"]).name if cfg and cfg.get("output_dir") else run.name
        chain.append(name)
        known = _known(run, cfg) if cfg is None or (
            cfg.get("init_from") and not _reachable(cfg, run)) else None
        if known is not None:
            root = known["root"]
            extra |= set(known["met"])
            partners += [str(localize(p, run)) for p in pool_paths(cfg)] if cfg else []
            break
        if cfg is None:
            root = f"unknown:{name}"
            break
        partners += [str(localize(p, run)) for p in pool_paths(cfg)]
        if not cfg.get("init_from"):
            root = seed_root(cfg)
            break
        run = run_dir(localize(cfg["init_from"], run))
    else:
        raise SystemExit(f"lineage of {model}: warm-start chain longer than 100 runs")
    met = {root} | extra | {lineage(p)["root"] for p in partners}
    return {"chain": chain, "root": root, "met": sorted(met), "partners": partners}


def _reachable(cfg: dict, run: Path) -> bool:
    return (run_dir(localize(cfg["init_from"], run)) / "cmd.txt").exists()


def build_index(tree: Path) -> dict:
    """{folder path under runs/who-leads: {"root", "met"}} for every cmd.txt under
    tree/runs/who-leads (a copy of all hosts' cmd.txt files, same layout)."""
    root = tree / "runs" / "who-leads"
    out = {}
    for f in sorted(root.rglob("cmd.txt")):
        t = lineage(str(f.parent / "model.zip"))
        out[str(f.parent.relative_to(root))] = {"root": t["root"], "met": t["met"]}
    return out


def registry(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text())


def check_training(init_from: str, pool: list[str], reg: dict | None = None) -> dict:
    """What a new run would meet (its warm start's lineage and its partners' roots). Raises
    SystemExit if any of it is a test root."""
    reg = reg if reg is not None else registry()
    report = {"init_from": lineage(init_from) if init_from else None,
              "partners": {p: lineage(p)["root"] for p in pool}}
    met = set(report["init_from"]["met"] if init_from else []) | set(report["partners"].values())
    report["met"] = sorted(met)
    bad = sorted(met & set(reg["test_roots"]))
    if bad:
        raise SystemExit(f"held-out strangers would be met in training: roots {bad} are TEST roots "
                         f"in {REGISTRY.name}; report: {json.dumps(report, indent=1)}")
    return report


def pair_relation(a: dict | None, b: dict | None) -> str:
    """'same root', 'met' (one practised with the other's root), 'strangers', or 'scripted'."""
    if a is None or b is None:
        return "scripted"
    if a["root"] == b["root"]:
        return "same root"
    if b["root"] in a["met"] or a["root"] in b["met"]:
        return "met"
    return "strangers"


if __name__ == "__main__":
    if sys.argv[1:2] == ["--index"]:
        idx = build_index(Path(sys.argv[2]))
        INDEX.write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n")
        print(f"{len(idx)} runs -> {INDEX}")
    else:
        for m in sys.argv[1:]:
            print(m, json.dumps(lineage(m), indent=1))
