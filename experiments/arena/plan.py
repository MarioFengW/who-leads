"""The arena's config, its refusals, the list of cells to play, and reading a finished cell back.

A cell is one task and one unordered pair of entries; it is one JSONL file: a header line, then one
line per trip. A pair of two policies under test is one cell, read from both sides by aggregate.py.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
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
RYAN_MODELS = REPO / "docs/poster_context/rolecarry/models"  # his published models
MAX_SCENES = 100_000  # scene i of a key has seed base + i: more would run into the next key
FIELDS = {"id", "group", "run", "kind", "tasks", "root", "speed", "follow", *KINDS.values()}
LUCAS_FILES = ("vecnormalize.pkl", "cmd.txt", "lineage.json")  # needed beside his model


def refuse(message: str) -> None:
    raise SystemExit(f"REFUSED: {message}")


# ------------------------------------------------------------------------------------- refusals
def check_key(key, config_key) -> None:
    if type(key) is not int or key < 0 or key in FORBIDDEN_KEYS:
        refuse(f"scene key {key!r} is forbidden (never {FORBIDDEN_KEYS})")
    if key != config_key:
        refuse(f"scene key {key} is not the config's key ({config_key})")


def check_scenes(n) -> None:
    if type(n) is not int or not 1 <= n <= MAX_SCENES:
        refuse(f"scenes_per_task must be a whole number from 1 to {MAX_SCENES}, not {n!r}")


def check_not_sealed(cfg: dict, entry: dict) -> None:
    """Refuse a sealed test root (docs/unified-env/strangers.json) named anywhere in the path.
    In a name like V3_MB_keep_s2 the "s2" is the training seed, not the root. Such an entry states
    its `root` in the config: allowed only with hashes, so that check_files compares it with the
    lineage.json that belongs to these weights."""
    path = model_path(cfg, entry)
    names = set(re.findall(r"(?<![A-Za-z0-9])s\d+", f"{path} {path.resolve()}"))
    names = {entry["root"]} if "root" in entry else names
    if bad := lineage.listed_roots(names, lineage.registry()["test_roots"]):
        refuse(f"{entry['id']}: {path} names the sealed test root {bad}")


def check_hashes_given(cfg: dict, entry: dict) -> None:
    """All files of a model have a full sha256 in the config, or none has. With `pinned`, or for an
    entry with a `root`, none is not enough, and Ryan's models are his published ones."""
    given = [cfg["sha256"].get(name) for name in hash_names(entry)]
    if any(given) or cfg["pinned"] or "root" in entry:
        if not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in given):
            refuse(f"{entry['id']}: needs the full sha256 of each of {hash_names(entry)}")
    if cfg["pinned"] and entry["kind"] == "ryan_model":
        if model_path(cfg, entry).resolve().parent != RYAN_MODELS:
            refuse(f"{entry['id']}: a pinned Ryan model must be in {RYAN_MODELS}")


def check_files(cfg: dict, entry: dict) -> dict[str, str]:
    """Before a model is loaded: its files exist inside their folder, are the ones the config
    expects, and (Lucas) the run's own lineage.json shows no sealed root. Returns their sha256."""
    check_not_sealed(cfg, entry)
    files = model_files(cfg, entry)
    if outside := [str(f) for f in files if not f.resolve().is_relative_to(root_of(cfg, entry))]:
        refuse(f"{entry['id']}: outside its folder {root_of(cfg, entry)}: {outside}")
    if missing := [str(f) for f in files if not f.is_file()]:
        refuse(f"{entry['id']}: missing {missing}")
    found = {
        name: hashlib.sha256(f.read_bytes()).hexdigest()
        for name, f in zip(hash_names(entry), files, strict=True)
    }
    if other := [name for name, h in found.items() if cfg["sha256"].get(name, h) != h]:
        refuse(f"{entry['id']}: not the file the config expects (sha256): {other}")
    if entry["kind"] == "lucas_model":
        run = files[0].parent
        root = (lineage._known(run, lineage._cfg(run)) or {}).get("root", lineage.UNKNOWN)
        if root.startswith(lineage.UNKNOWN):
            refuse(f"{entry['id']}: {run} does not say its root, so it may be a sealed one")
        if lineage.listed_roots([root], lineage.registry()["test_roots"]):
            refuse(f"{entry['id']}: {run} descends from the sealed test root {root}")
        if entry.get("root", lineage.seed_part(root)) != lineage.seed_part(root):
            refuse(f"{entry['id']}: the config says root {entry['root']}, {run} says {root}")
    return found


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


def hash_names(entry: dict) -> list[str]:
    """The names of a model's files in the config's [sha256] table: as in `path`."""
    path = Path(entry["path"].removeprefix(MIRROR))
    more = LUCAS_FILES if entry["kind"] == "lucas_model" else ()
    return [str(path), *(str(path.with_name(f)) for f in more)]


def load_config(file: str | Path, models_root: str | None = None) -> dict:
    text = Path(file).read_text()
    cfg = tomllib.loads(text)
    cfg["models_root"] = models_root or cfg["models_root"]
    cfg["config_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    check_key(cfg["key"], cfg["key"])
    check_scenes(cfg["scenes_per_task"])
    if type(cfg.get("pinned")) is not bool:
        refuse("the config must say pinned = true or pinned = false")
    cfg.setdefault("sha256", {})
    cfg.setdefault("same_root", {})
    entries = {e["id"]: e for e in cfg["entries"]}
    groups = {e["group"] for e in cfg["entries"]}
    if len(entries) != len(cfg["entries"]):
        refuse("two entries have the same id")
    if not cfg["tasks"] or not set(cfg["tasks"]) <= set(TASKS):
        refuse(f"tasks must be some of {TASKS}")
    loaded, runs = {}, {}
    for e in entries.values():
        if not re.fullmatch(r"[A-Za-z0-9.-]+(_[A-Za-z0-9.-]+)*", e["id"]):
            refuse(f"id {e['id']!r}: letters, digits, '.', '-' and single '_' only (a file name)")
        if e["kind"] not in KINDS or KINDS[e["kind"]] not in e:
            refuse(f"{e['id']}: kind must be one of {KINDS} and come with that field")
        if unknown := set(e) - FIELDS:
            refuse(f"{e['id']}: unknown fields {sorted(unknown)}")
        if e["kind"] in MODELS:
            check_not_sealed(cfg, e)
            check_hashes_given(cfg, e)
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
    named += sum(cfg["same_root"].values(), [])
    if unknown := set(named) - set(entries) - groups:
        refuse(f"not an id or group of this config: {sorted(unknown)}")
    models = [e for e in entries.values() if e["kind"] in MODELS]
    if unused := set(cfg["sha256"]) - {name for e in models for name in hash_names(e)}:
        refuse(f"[sha256] names files of no entry: {sorted(unused)}")
    cfg["entries"] = entries
    for e in entries:
        if len(roots := roots_named(cfg, e)) > 1:
            refuse(f"{e}: named under more than one root in [same_root]: {roots}")
    return cfg


def roots_named(cfg: dict, e: str) -> list[str]:
    """The roots in [same_root] that name this entry, by its id or its group."""
    return [r for r, who in cfg["same_root"].items() if {e, cfg["entries"][e]["group"]} & set(who)]


def same_root(cfg: dict, x: str, y: str) -> str:
    """The root that both entries continue, else empty."""
    return next((r for r in roots_named(cfg, x) if r in roots_named(cfg, y)), "")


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


# --------------------------------------------------------------------- manifest and finished files
def commit() -> str:
    """The code's git commit, with a hash of any uncommitted change to tracked files."""

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(REPO), *args])

    changes = git("diff", "HEAD")
    more = f"+uncommitted {hashlib.sha256(changes).hexdigest()}" if changes else ""
    return git("rev-parse", "HEAD").decode().strip() + more


def identity(cfg: dict) -> dict:
    """What code and config a result belongs to; the part of the manifest aggregate.py can redo."""
    return {
        "commit": commit(),
        "config_sha256": cfg["config_sha256"],
        "key": cfg["key"],
        "scenes_per_task": cfg["scenes_per_task"],
        "cells": [c.name for c in cells(cfg)],
    }


def read_manifest(out: Path, expected: dict) -> dict | None:
    """The folder's manifest (None in a new folder). Refused if it differs from `expected`."""
    path = out / "manifest.json"
    if not path.exists():
        if any(out.glob("*.jsonl")):
            refuse(f"{out} has results but no manifest.json; use another --out")
        return None
    manifest = json.loads(path.read_text())
    if differ := [k for k, v in expected.items() if manifest.get(k) != v]:
        refuse(f"{path} was written with a different {differ}; use another --out")
    return manifest


def header_of(cfg: dict, cell: Cell, manifest: dict) -> dict:
    """First line of a cell file (run.py adds the date)."""
    text = json.dumps(manifest, sort_keys=True)
    return {
        "task": cell.task,
        "entries": [cfg["entries"][cell.a], cfg["entries"][cell.b]],
        **{k: manifest[k] for k in ("key", "scenes_per_task", "commit", "config_sha256")},
        "versions": manifest["versions"],
        "manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),  # covers the model files
    }


class Partial(Exception):
    """The cell is missing trips."""


def read_cell(cfg: dict, cell: Cell, out: Path, manifest: dict) -> list[dict]:
    """The trips of a finished cell. Partial if trips are missing; refused if the file does not
    belong to this manifest."""
    path = out / f"{cell.name}.jsonl"
    if not path.exists():
        partial = path.with_suffix(".part").exists()
        raise Partial(f"{cell.name}: {'partial' if partial else 'missing'}")
    first, *rest = path.read_text().splitlines() or [""]
    try:
        header = json.loads(first)
    except ValueError:
        refuse(f"{path} has no readable header; delete it to play it again")
    want = header_of(cfg, cell, manifest)
    if differ := [k for k, v in want.items() if header.get(k) != v]:
        refuse(f"{path} does not belong to this arena's manifest: different {differ}")
    base = TEST_SEED_BASE + cfg["key"] * 100_000
    n = cfg["scenes_per_task"]
    expected = [(*ends, i, base + i) for ends in cell.orders for i in range(n)]
    try:
        trips = [json.loads(line) for line in rest]
    except ValueError as e:
        raise Partial(f"{cell.name}: broken file") from e
    if [(*t["ends"], t["i"], t["seed"]) for t in trips] != expected:
        raise Partial(f"{cell.name}: {len(trips)} trips, not the expected {len(expected)}")
    return trips


def read_arena(cfg: dict, out: Path, only: list[str] = ()) -> tuple[dict, dict[Cell, list[dict]]]:
    """The manifest and the trips of every cell, for the scripts that count. Stops with a list if a
    cell is missing or partial, and if anything does not belong to the manifest or this code."""
    manifest, found, bad = read_manifest(out, identity(cfg)), {}, []
    if manifest is None:
        refuse(f"{out} has no manifest.json: nothing was played there")
    pinned = {name: h for files in manifest["files"].values() for name, h in files.items()}
    if cfg["pinned"] and pinned != cfg["sha256"]:
        refuse("the manifest's model files are not the ones the config expects")
    for cell in cells(cfg, only):
        try:
            found[cell] = read_cell(cfg, cell, out, manifest)
        except Partial as e:
            bad.append(str(e))
    if bad or not found:
        raise SystemExit("\n".join([f"NOT WRITTEN: {len(bad)} cells missing or partial", *bad]))
    return manifest, found
