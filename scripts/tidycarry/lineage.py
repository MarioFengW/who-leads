"""Who has met whom: the warm-start lineage of a trained robot, and the held-out stranger rule.

    python scripts/tidycarry/lineage.py MODEL.zip ...   # print chain, root and met roots

A robot's chain is its run, the run it was warm-started from (cmd.txt "init_from"), and so on back
to a run with no warm start. Its root is that first run's initial weights: "s<seed>" (plus
"/<net>" if the net is not 256,256 and "/r<W>" with a Reader), so two fresh runs with the same seed
are relatives. It has met: its own root and the root of every practice partner (cmd.txt "pool") of
every run in its chain.

docs/unified-env/strangers.json lists the TEST roots (never-met strangers for the stranger study)
and the VALIDATION roots ("val_roots", Dec 20: strangers for validation that no training may meet
either). `check_training` refuses a run whose warm start or practice partners have met a test or a
validation root. A registry entry is matched on its seed part (`seed_part`): the "s<seed>" before
the first "/", so the listed "s52" also covers "s52/512,512", "s52/512,512/r5" and the like
(`listed_roots`). Paths in
cmd.txt are absolute on the host that wrote them; everything after "runs/who-leads/" is looked up
under the local runs folder, so lineage works on any host with the same layout. Where an ancestor
folder is not on this host: a run's own lineage.json (train_ppo writes it at launch) is used first,
then the "aliases" of strangers.json (copies made without cmd.txt), then
docs/unified-env/lineage_index.json (old runs, keyed by folder path under runs/who-leads,
built by `--index CMD_TREE`); otherwise the root is "unknown:<folder>".

Unresolved provenance fails closed: a lineage with any "unknown:" root (its own or one it met) has
"resolved": False; `check_training` refuses it (unless allow=True, which records it) and
`pair_relation` labels such a pair "unresolved", never "strangers".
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


UNKNOWN = "unknown:"


def seed_root(cfg: dict) -> str:
    """Canonical root of a fresh run: the seed, the layer sizes as train_ppo parses them
    (int per comma-separated item, so "256, 256" == "256,256"), the Reader widths and the guess
    head: each changes the initial weights. Old configs (no long Reader, no guess) keep their
    roots."""
    root = f"s{int(cfg.get('seed', 0))}"
    net = ",".join(str(int(x)) for x in str(cfg.get("net") or "256,256").split(","))
    if net != "256,256":
        root += f"/{net}"
    if int(cfg.get("reader") or 0):
        root += f"/r{int(cfg['reader'])}"
    if int(cfg.get("reader_long") or 0):
        root += f"/L{int(cfg['reader_long'])}"
    if float(cfg.get("guess_coef") or 0):
        root += "/g"
    return root


def seed_part(root: str) -> str | None:
    """The "s<seed>" part of a root ("s52/512,512/r5" -> "s52"), None for an unknown root. The
    registry lists roots by this part: every layout grown from one seed (net, Reader, guess head)
    is the same held-out stranger family."""
    if root.startswith(UNKNOWN):
        return None
    return root.split("/", 1)[0]


def listed_roots(roots, listed) -> list[str]:
    """The roots (sorted) whose seed part is the seed part of an entry in `listed` (a registry
    list such as reg["test_roots"])."""
    seeds = {seed_part(x) for x in listed} - {None}
    return sorted(r for r in set(roots) if seed_part(r) in seeds)


def resolved(t: dict) -> bool:
    return not any(r.startswith(UNKNOWN) for r in [t["root"], *t["met"]])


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
    or None. A record's validation exposure (lineage.json "val_roots_met", written by
    check_training, which includes second-hand exposure; an index entry's "val_exposure") is kept
    as "val_exposure", so a chain cut off on this host still carries it."""
    f = run / "lineage.json"
    if f.exists():
        t = json.loads(f.read_text())
        # records from before the bypass was traced ({"note": "--allow-heldout: not checked"}) hold
        # a seed root, not the real ancestry: ignore them and follow the ancestor instead
        if "root" in t and "note" not in t:
            return {"root": t["root"], "met": sorted(set(t.get("met", [])) | {t["root"]}),
                    "val_exposure": sorted(set(t.get("val_roots_met", [])))}
    key = _rel(run, cfg)
    alias = registry().get("aliases", {}).get(key)
    if alias:
        return {"root": alias, "met": [alias]}
    return _index().get(key)


@cache
def lineage(model: str) -> dict:
    """{"chain": [run names, newest first], "root": str, "met": sorted roots, "partners": paths},
    plus "val_exposure" when it is not empty: the validation roots (of strangers.json's
    val_roots seed families) this robot has been exposed to, transitively: those in its own met,
    those every practice partner of its chain met or was exposed to (that partner's met and
    val_exposure), and those recorded by any run of the chain (its lineage.json val_roots_met, or
    the record a cut-off chain is known from, see _known). The same whether the chain is traced
    live or read from a record or the index (build_index writes it), so check_training enforces
    it on any host. Test roots do not use it."""
    run, chain, partners, extra = run_dir(model), [], [], set()
    exposure: set[str] = set()
    for _ in range(100):
        cfg = _cfg(run)
        name = Path(cfg["output_dir"]).name if cfg and cfg.get("output_dir") else run.name
        chain.append(name)
        known = _known(run, cfg) if cfg is None or (
            cfg.get("init_from") and not _reachable(cfg, run)) else None
        if known is not None:
            root = known["root"]
            extra |= set(known["met"])
            exposure |= set(known.get("val_exposure", []))
            partners += [str(localize(p, run)) for p in pool_paths(cfg)] if cfg else []
            break
        if cfg is None:
            root = f"{UNKNOWN}{name}"
            break
        exposure |= _recorded_exposure(run)
        partners += [str(localize(p, run)) for p in pool_paths(cfg)]
        if not cfg.get("init_from"):
            root = seed_root(cfg)
            break
        run = run_dir(localize(cfg["init_from"], run))
    else:
        raise SystemExit(f"lineage of {model}: warm-start chain longer than 100 runs")
    met = {root} | extra
    exposure |= met
    for p in partners:  # a partner's root, or its unknown marker if it cannot be traced
        t = lineage(p)
        met |= {t["root"]} | {r for r in t["met"] if r.startswith(UNKNOWN)}
        exposure |= {t["root"], *t["met"], *t.get("val_exposure", [])}
    out = {"chain": chain, "root": root, "met": sorted(met), "partners": partners}
    out["resolved"] = resolved(out)
    exposure = listed_roots(exposure, registry().get("val_roots", []))
    if exposure:  # only then, so lineages without validation exposure are what they were
        out["val_exposure"] = exposure
    return out


def _recorded_exposure(run: Path) -> set[str]:
    """The validation roots a run's own lineage.json records as met at its launch (val_roots_met,
    second-hand included), if it is a valid record (not an old unchecked bypass note)."""
    f = run / "lineage.json"
    if not f.exists():
        return set()
    try:
        t = json.loads(f.read_text())
    except json.JSONDecodeError:
        return set()
    return set(t.get("val_roots_met", [])) if "root" in t and "note" not in t else set()


def _reachable(cfg: dict, run: Path) -> bool:
    return (run_dir(localize(cfg["init_from"], run)) / "cmd.txt").exists()


def build_index(tree: Path) -> dict:
    """{folder path under runs/who-leads: {"root", "met"}} for every cmd.txt under
    tree/runs/who-leads (a copy of all hosts' cmd.txt files, same layout)."""
    root = tree / "runs" / "who-leads"
    out = {}
    for f in sorted(root.rglob("cmd.txt")):
        t = lineage(str(f.parent / "model.zip"))
        out[str(f.parent.relative_to(root))] = {
            "root": t["root"], "met": t["met"],
            **({"val_exposure": t["val_exposure"]} if t.get("val_exposure") else {})}
    return out


def registry(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text())


def check_training(init_from: str, pool: list[str], reg: dict | None = None,
                   allow: bool = False) -> dict:
    """What a new run would meet: its warm start's lineage and its partners' lineages. Raises
    SystemExit if any of it is a test root, a validation root (reg["val_roots"], matched like the
    test roots on the seed part) or cannot be traced (unknown), unless allow=True, which returns the
    same report with "checked": False and the problems listed (test_roots_met, val_roots_met,
    val_roots_via_partners, unresolved).

    Scope, on purpose different for the two lists:
    - TEST roots: non-transitive, as before Dec 20: the own root and the root of every practice
      partner of every run in the warm-start chain, plus the roots of the new run's pool partners.
      What a partner itself practised with is not counted.
    - VALIDATION roots: that, plus exposure through partners, transitively: a practice partner
      (of the new run, or of any run in the warm-start chain) whose own lineage met or was
      exposed to a validation root counts as meeting it, and so does exposure recorded in a
      lineage.json or the index (lineage "val_exposure", the same live or from a record; the warm
      start's own path names what it carries beyond its own met). val_roots_met lists the
      roots, val_roots_via_partners {path: [validation roots]} names the partners or records."""
    reg = reg if reg is not None else registry()
    val_list = reg.get("val_roots", [])
    init = lineage(init_from) if init_from else None
    partners = {p: lineage(p) for p in pool}
    met = set(init["met"] if init else [])
    for t in partners.values():
        met |= {t["root"]} | {r for r in t["met"] if r.startswith(UNKNOWN)}
    report = {"init_from": init, "partners": {p: t["root"] for p, t in partners.items()},
              "met": sorted(met)}
    bad = listed_roots(met, reg["test_roots"])  # the non-transitive scope above
    via = {}  # second-hand: partners (direct, or of the warm-start chain) that met a val root
    # and validation exposure recorded in the lineage.json / index of a run that is known only
    # from its record (lineage "val_exposure"): enforced exactly like exposure traced live
    for p in [*pool, *(init["partners"] if init else [])]:
        t = lineage(p)
        second = listed_roots([*t["met"], *t.get("val_exposure", [])], val_list)
        if second:
            via[p] = sorted(set(via.get(p, [])) | set(second))
    if init:  # the warm start's exposure not explained by its own met or the partners above
        # (recorded in a lineage.json or the index for a part of the chain not on this host)
        second = sorted(set(listed_roots(init.get("val_exposure", []), val_list))
                        - set(listed_roots(init["met"], val_list))
                        - {r for v in via.values() for r in v})
        if second:
            via[init_from] = sorted(set(via.get(init_from, [])) | set(second))
    val = listed_roots(met | {r for v in via.values() for r in v}, val_list)
    unknown = sorted(r for r in met if r.startswith(UNKNOWN))
    report.update(checked=not allow, test_roots_met=bad, val_roots_met=val,
                  val_roots_via_partners=via, unresolved=unknown)
    if (bad or val or unknown) and not allow:
        why = "; ".join(x for x in (
            f"roots {bad} are TEST roots in {REGISTRY.name}" if bad else "",
            f"roots {val} are VALIDATION roots in {REGISTRY.name}"
            + (f" (met through partners: {via})" if via else "") if val else "",
            f"provenance cannot be traced: {unknown}" if unknown else "") if x)
        raise SystemExit(f"held-out stranger check failed: {why}; report: "
                         f"{json.dumps(report, indent=1)}")
    return report


def _family_key(reg: dict):
    """Root -> its seed part if that is the seed part of a TEST or VALIDATION root (a registered
    seed family), else the root itself."""
    families = {seed_part(x) for x in [*reg["test_roots"], *reg.get("val_roots", [])]} - {None}
    return lambda r: seed_part(r) if seed_part(r) in families else r


def related_where_known(a: dict, b: dict, reg: dict) -> str | None:
    """"same root" or "met" if the known parts of two lineages (unresolved ones too) show
    relatives, else None; roots of a registered seed family compared on their seed part, all
    other roots exactly. A validation root in one side's val_exposure (exposure through partners
    or recorded, see lineage) with the seed part of the other side's own root is "met" too."""
    key = _family_key(reg)
    if key(a["root"]) == key(b["root"]):
        return "same root"
    if key(b["root"]) in {key(r) for r in a["met"]} or key(a["root"]) in {key(r) for r in b["met"]}:
        return "met"
    vals = {seed_part(x) for x in reg.get("val_roots", [])} - {None}

    def exposed(x: dict, y: dict) -> bool:  # x was exposed to y's validation family
        own = seed_part(y["root"])
        return own in vals and own in {seed_part(r) for r in x.get("val_exposure", [])}

    if exposed(a, b) or exposed(b, a):
        return "met"
    return None


def family_relation(a: dict, b: dict, reg: dict) -> str:
    """pair_relation, with roots of a registered seed family compared on their seed part: "s53"
    and "s53/512,512" are the same root, and a robot that met "s53" has met "s53/512,512". For
    lineages that touch no registered family the result is pair_relation's."""
    rel = pair_relation(a, b)
    if rel == "unresolved":
        return rel
    return related_where_known(a, b, reg) or rel


def pair_relation(a: dict | None, b: dict | None) -> str:
    """'same root', 'met' (one practised with the other's root), 'strangers', 'scripted', or
    'unresolved' (either lineage has an unknown root: never counted as strangers)."""
    if a is None or b is None:
        return "scripted"
    if not (resolved(a) and resolved(b)):
        return "unresolved"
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
