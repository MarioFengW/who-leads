"""The arena's config, its refusals, the list of cells to play, and reading a finished cell back.

A cell is one task and one unordered pair of entries; it is one JSONL file: a header line, then one
line per trip. A pair of two policies under test is one cell, read from both sides by aggregate.py.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts/tidycarry")]

import lineage  # noqa: E402  (scripts/tidycarry: the team's list of sealed test roots)

from who_leads.envs.tidycarry.scene import TEST_SEED_BASE  # noqa: E402

TASKS = ("T1", "T4", "T8")
FORBIDDEN_KEYS = (0, 7, 8, 9)  # sealed or reserved scene sets: never played by the arena
KINDS = {  # kind -> the field that says what to load
    "lucas_model": "path", "ryan_model": "path",
    "ryan_script": "script", "ryan_role_script": "row", "lucas_script": "style",
}  # fmt: skip
MODELS = ("lucas_model", "ryan_model")
MIRROR = "mirror:"  # before a Lucas model's path: the same robot, left and right swapped
LUCAS_FILES = ("vecnormalize.pkl", "cmd.txt", "lineage.json")  # needed beside his model


def refuse(message: str) -> None:
    raise SystemExit(f"REFUSED: {message}")


# ------------------------------------------------------------------------------------- refusals
def check_key(key, config_key) -> None:
    if type(key) is not int or key < 0 or key in FORBIDDEN_KEYS:
        refuse(f"scene key {key!r} is forbidden (never {FORBIDDEN_KEYS})")
    if key != config_key:
        refuse(f"scene key {key} is not the config's key ({config_key})")


def check_not_sealed(cfg: dict, entry: dict) -> None:
    """Refuse a sealed test root (docs/unified-env/strangers.json) named anywhere in the path.
    In a name like V3_MB_keep_s2 the "s2" is the training seed, not the root. Such an entry must
    state its `root` in the config, and check_files compares that with the run's own record."""
    path = model_path(cfg, entry)
    names = set(re.findall(r"(?<![A-Za-z0-9])s\d+", f"{path} {path.resolve()}"))
    names = {entry["root"]} if "root" in entry else names
    if bad := lineage.listed_roots(names, lineage.registry()["test_roots"]):
        refuse(f"{entry['id']}: {path} names the sealed test root {bad}")


def check_files(cfg: dict, entry: dict) -> None:
    """Before a model is loaded: its files exist inside their folder, are the ones the config
    expects, and (Lucas) the run's own lineage.json shows no sealed root."""
    check_not_sealed(cfg, entry)
    files = model_files(cfg, entry)
    if outside := [str(f) for f in files if not f.resolve().is_relative_to(root_of(cfg, entry))]:
        refuse(f"{entry['id']}: outside its folder {root_of(cfg, entry)}: {outside}")
    if missing := [str(f) for f in files if not f.is_file()]:
        refuse(f"{entry['id']}: missing {missing}")
    if "sha256" in entry:  # first digits of the model's and the normaliser's sha256
        found = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
        if not all(map(str.startswith, found, entry["sha256"])):
            refuse(f"{entry['id']}: another file than the config expects (sha256 {found[:2]})")
    if entry["kind"] == "lucas_model":
        run = files[0].parent
        root = (lineage._known(run, lineage._cfg(run)) or {}).get("root", lineage.UNKNOWN)
        if root.startswith(lineage.UNKNOWN):
            refuse(f"{entry['id']}: {run} does not say its root, so it may be a sealed one")
        if lineage.listed_roots([root], lineage.registry()["test_roots"]):
            refuse(f"{entry['id']}: {run} descends from the sealed test root {root}")
        if entry.get("root", lineage.seed_part(root)) != lineage.seed_part(root):
            refuse(f"{entry['id']}: the config says root {entry['root']}, {run} says {root}")


# --------------------------------------------------------------------------------------- config
def root_of(cfg: dict, entry: dict) -> Path:
    """Lucas's models are in models_root, Ryan's in this repo."""
    root = cfg["models_root"] if entry["kind"] == "lucas_model" else REPO
    return Path(root).expanduser().resolve()


def model_path(cfg: dict, entry: dict) -> Path:
    return root_of(cfg, entry) / entry["path"].removeprefix(MIRROR)


def model_files(cfg: dict, entry: dict) -> list[Path]:
    path = model_path(cfg, entry)
    return [path] + [path.with_name(f) for f in LUCAS_FILES if entry["kind"] == "lucas_model"]


def load_config(file: str | Path, models_root: str | None = None) -> dict:
    text = Path(file).read_text()
    cfg = tomllib.loads(text)
    cfg["models_root"] = models_root or cfg["models_root"]
    cfg["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    check_key(cfg["key"], cfg["key"])
    entries = {e["id"]: e for e in cfg["entries"]}
    groups = {e["group"] for e in cfg["entries"]}
    if len(entries) != len(cfg["entries"]):
        refuse("two entries have the same id")
    if not cfg["tasks"] or not set(cfg["tasks"]) <= set(TASKS) or cfg["scenes_per_task"] < 1:
        refuse(f"tasks must be some of {TASKS}, scenes_per_task at least 1")
    loaded, runs = {}, {}
    for e in entries.values():
        if not re.fullmatch(r"[A-Za-z0-9.-]+(_[A-Za-z0-9.-]+)*", e["id"]):
            refuse(f"id {e['id']!r}: letters, digits, '.', '-' and single '_' only (a file name)")
        if e["kind"] not in KINDS or KINDS[e["kind"]] not in e:
            refuse(f"{e['id']}: kind must be one of {KINDS} and come with that field")
        if e["kind"] in MODELS:
            check_not_sealed(cfg, e)
        if e["kind"] == "lucas_model" and Path(e["path"]).name != "model.zip":
            refuse(f"{e['id']}: use the run's final model.zip")
        if e["kind"] == "ryan_model" and (e["path"].startswith(MIRROR) or "root" in e):
            refuse(f"{e['id']}: {MIRROR} and root are for Lucas's models only")
        if not set(e.get("tasks", [])) <= set(TASKS):
            refuse(f"{e['id']}: tasks must be some of {TASKS}")
        what = (e["kind"], *(str(e.get(k)) for k in ("path", "script", "row", "style")))
        what += (e.get("speed"), e.get("follow"))
        if what in loaded:
            refuse(f"{e['id']} and {loaded[what]} are the same agent: use one entry")
        loaded[what] = e["id"]
        if e["id"] in cfg["rows"] and runs.setdefault((e["group"], e["run"]), e["id"]) != e["id"]:
            refuse(f"{e['id']}: another row of group {e['group']!r} has training run {e['run']}")
    for r in cfg["rows"]:
        if entries[r]["kind"] not in MODELS:
            refuse(f"row {r}: only learned policies are under test")
    named = [*cfg["met_in_training"], *sum(cfg["met_in_training"].values(), [])]
    named = [x for x in named if x != "own copy"]
    named += [*cfg["columns"], *sum(cfg.get("priority", []), [])]
    if unknown := set(named) - set(entries) - groups:
        refuse(f"not an id or group of this config: {sorted(unknown)}")
    cfg["entries"] = entries
    return cfg


# ---------------------------------------------------------------------------------------- cells
class Cell(NamedTuple):
    task: str
    a: str
    b: str

    @property
    def name(self) -> str:
        return "__".join(self)

    @property
    def orders(self) -> list[tuple[str, str]]:
        """(end 0, end 1). With its own copy both orders are the same trips: played once."""
        return [(self.a, self.b)] if self.a == self.b else [(self.a, self.b), (self.b, self.a)]


def cell_of(cfg: dict, task: str, x: str, y: str) -> Cell:
    order = list(cfg["entries"])
    return Cell(task, *sorted((x, y), key=order.index))


def cells(cfg: dict, only: list[str] = ()) -> list[Cell]:
    """The cells to play, most important first. `only`: "X" (X on either side) or "X::Y" (X with
    Y), where X and Y are ids or groups; several filters add up. An entry with its own `tasks` list
    is played on those tasks only."""
    entries = cfg["entries"]

    def names(e: str) -> set[str]:
        return {e, entries[e]["group"]}

    def match(c: Cell, x: str, y: str | None) -> bool:
        a, b = names(c.a), names(c.b)
        return (x in a and (y is None or y in b)) or (x in b and (y is None or y in a))

    filters = [(f.split("::") + [None])[:2] for f in only]
    known = set(entries) | {e["group"] for e in entries.values()} | {None}
    if unknown := {x for f in filters for x in f} - known:
        refuse(f"--only: not an id or group of this config: {sorted(unknown)}")
    every = dict.fromkeys(
        cell_of(cfg, t, r, c)
        for t in cfg["tasks"]
        for r in cfg["rows"]
        for c in cfg["columns"]
        if all(t in entries[e].get("tasks", TASKS) for e in (r, c))
    )
    keep = [c for c in every if not filters or any(match(c, *f) for f in filters)]
    first = cfg.get("priority", [])
    return sorted(
        keep, key=lambda c: next((k for k, f in enumerate(first) if match(c, *f)), len(first))
    )


# -------------------------------------------------------------------------------- finished files
class Partial(Exception):
    """The file is missing trips."""


def read_cell(cfg: dict, cell: Cell, out: Path) -> tuple[dict, list[dict]]:
    """Header and trips of a finished cell. Partial if trips are missing; refused if the file was
    made with another key, other scenes or other entries than this config says."""
    path = out / f"{cell.name}.jsonl"
    if not path.exists():
        partial = path.with_suffix(".part").exists()
        raise Partial(f"{cell.name}: {'partial' if partial else 'missing'}")
    try:
        header, *trips = map(json.loads, path.read_text().splitlines())
    except ValueError as e:
        raise Partial(f"{cell.name}: broken file") from e
    want = dict(
        task=cell.task,
        entries=[cfg["entries"][cell.a], cfg["entries"][cell.b]],
        key=cfg["key"],
        scenes_per_task=cfg["scenes_per_task"],
    )
    if differ := [k for k, v in want.items() if header.get(k) != v]:
        refuse(f"{path} was made with a different {differ}; use another --out or delete it")
    base = TEST_SEED_BASE + cfg["key"] * 100_000
    n = cfg["scenes_per_task"]
    expected = [(*ends, i, base + i) for ends in cell.orders for i in range(n)]
    if [(*t["ends"], t["i"], t["seed"]) for t in trips] != expected:
        raise Partial(f"{cell.name}: {len(trips)} trips, not the expected {len(expected)}")
    return header, trips
