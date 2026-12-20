"""The parts of val_eval.sh that are Python (AUDIT-SPEC E2): the pinned validation set, the
ceilings and RUN/val_<hash>.json. val_eval.sh calls it with one of these commands:

    val_eval.py args VAL_SET RUNS                 # val_suite.py's options for the set, one a line
    val_eval.py hash VAL_SET RUNS                 # the validation-set hash
    val_eval.py ceilings VAL_SET RUNS --expect-hash H --jobs J [--force] [--allow-unresolved]
                                                  # RUNS/_val/ceilings_<hash>.json, measured
                                                  # unless fresh
    val_eval.py fresh VAL_SET RUNS [--allow-unresolved] MODEL OUT
                                                  # exit 0 if OUT is a fresh result of MODEL
    val_eval.py identity VAL_SET RUNS MODEL       # the identity, before MODEL is played
    val_eval.py stamp VAL_SET RUNS --expect-hash H MODEL OUT ID
                                                  # write ID into OUT if nothing changed
    val_eval.py build VAL_SET RUNS --expect-hash H [--allow-unresolved] RUN_ID TAG...
                                                  # RUNS/RUN_ID/val_<hash>.json from the TAGs
                                                  # selected (their files RUN/val/<hash>/TAG.json)
    val_eval.py skipped VAL_SET RUNS --expect-hash H RUN_ID REASON
                                                  # RUNS/RUN_ID/val_<hash>.json: skipped, best null

RUNS is the runs/who-leads folder of the host; the validation set's paths are relative to it.
Every file of a run is named by the validation-set hash, so a call reads and writes only its own
set's files; build and skipped refuse a run folder, RUN/val, RUN/val/<hash> or result file that is
a symlink.

val_eval.sh copies VAL_SET once at its start and gives every command that copy, so one call works
with one set to the end even if the file is edited meanwhile. Every command that writes (ceilings,
stamp, build, skipped) also takes --expect-hash, the hash the wrapper computed from that copy, and
refuses (SystemExit) before any write if the set it reads has another hash.

The validation set (docs/unified-env/val_set.json): "pool" and "stranger" ({NAME: path}), "n",
"kind". Its hash (set_hash) covers pool, stranger, n, kind and the scene key (always SELECT_KEY),
not "about".

Identity of a result (identity): the validation-set hash, the evaluator hash (sha256 over every
.py under scripts/tidycarry/ and src/who_leads/envs/tidycarry/, sorted by path, and
docs/unified-env/strangers.json and lineage_index.json) and the sha256 of every model file played,
of its normalizer and of its run's cmd.txt (the runtime configuration cross_eval builds the seat
from: Reader windows, net; X as "x", every pool robot and stranger). Each tag file and the ceilings
file carry it; a result is fresh only if its identity equals what is on disk now, so a retrained,
replaced or deleted model, a changed partner or changed code makes it stale, and it is played
again. The lineage is not in the hashes (it is read from cmd.txt files across runs), so a result is
also fresh only if val_suite's lineage check, run again, passes and finds the lineage the result
recorded (roots, relations, unresolved, test_roots_met; for the ceilings each robot's root and
unresolved). A result made with --allow-unresolved is not fresh for a call without it. A val_suite
result played with a diagnostic (--knockout or --time-limit: "knockout" or "time_limit" in it or
in its cross_eval meta; a sight= seat: "sight" there) is never fresh (matches); val_eval has no
such option.

Ceilings (AUDIT-SPEC section 3), measured once per validation set and host on the validation
scenes (the picking key, SELECT_KEY) with the same n and kind: every pool robot and the stranger
with itself, and script:firm with script:easy (both seat orders together, cross_eval
--scripted-pairs, independent personalities: seat 0 draws from the standard stream, seat 1 from a
separate one), which is the ceiling of easy, firm, mild and changer; wrong has none. The robots
are played by cross_eval.py through val_suite's guarded path (its path, layout and TEST-root
checks, the picking key SELECT_KEY and the end-of-options boundary).

RUN/val_<hash>.json (val_record), from the tags selected in this call that are fresh: per tag
(checkpoint model_<N>_steps in step order, the final model last) the steps, the summary and group
rates exactly as val_suite.py computed them, and per partner its rate, successes, trips, phase
counts, ceiling and share = rate / ceiling. The mirror partner's ceiling is X's own self rate in
the same file; self and wrong have none; a share is null where there is no ceiling or it is 0. A
partner whose ceiling is below 0.5 is flagged weak_ceiling but still counted. "best" is the
verified tag (allowed_unresolved false) with the highest summary (ties: the later one, the final
model counting as the latest); a tag played with --allow-unresolved is listed but never best, and
if there is no verified tag, best is null and "best_missing" says why. When val_eval.sh skips a
run (no selected model, val_suite refused or failed, build failed, ceilings failed) it replaces the
file with a record whose best is null, tags empty and "skipped" the reason (skip_record), so no
earlier result survives a call that could not confirm it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lineage as lin  # noqa: E402
import val_suite as vs  # noqa: E402

DEFAULT_SET = HERE.parents[1] / "docs" / "unified-env" / "val_set.json"
ROBOT = "x"  # the name of the robot under test in every val_suite call
SCRIPTED_PAIR = ("firm", "easy")  # the scripted ceiling: a firm leader with a perfect follower
WEAK = 0.5
TAG = re.compile(r"model_(\d+)_steps|model")
REPO = HERE.parents[1]
EVALUATOR = (REPO / "scripts" / "tidycarry", REPO / "src" / "who_leads" / "envs" / "tidycarry")


# --- the validation set -----------------------------------------------------------------------


def load_set(path: str | Path) -> dict:
    """The validation set file, checked: names that val_suite accepts and that do not clash, paths
    relative to runs/who-leads in one of val_suite's two layouts, without "..", "," or "=",
    n >= 1 and a kind."""
    d = json.loads(Path(path).read_text())
    for k in ("pool", "stranger", "n", "kind"):
        if k not in d:
            raise SystemExit(f"{path}: no {k!r}")
    if not d["pool"] or not d["stranger"]:
        raise SystemExit(f"{path}: pool and stranger need at least one robot each")
    if not isinstance(d["n"], int) or d["n"] < 1 or not isinstance(d["kind"], str):
        raise SystemExit(f"{path}: n must be an integer >= 1 and kind a string")
    names = [*d["pool"], *d["stranger"]]
    reserved = {ROBOT, vs.mirror_name(ROBOT), *vs.SCRIPTED, "wrong"}
    for name in names:
        if not vs.NAME.fullmatch(name) or name in reserved or names.count(name) > 1:
            raise SystemExit(f"{path}: name {name!r} is not allowed (val_suite's name rule, "
                             f"unique, not one of {sorted(reserved)})")
    for name, rel in {**d["pool"], **d["stranger"]}.items():
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts or "," in rel or "=" in rel \
                or vs.model_run(p) is None:
            raise SystemExit(f"{path}: {name}: {rel!r} must be a relative path under "
                             f"runs/who-leads in the form {vs.LAYOUTS}, without '..', ',' or '='")
    return d


def set_hash(d: dict, key: int = vs.SELECT_KEY) -> str:
    """Short hash of what makes validation numbers comparable: pool, stranger, n, kind and scene
    key."""
    core = {"pool": d["pool"], "stranger": d["stranger"], "n": d["n"], "kind": d["kind"],
            "key": key}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def absolute(d: dict, runs: Path) -> tuple[dict, dict]:
    return ({k: str(runs / v) for k, v in d["pool"].items()},
            {k: str(runs / v) for k, v in d["stranger"].items()})


def suite_args(d: dict, runs: Path) -> list[str]:
    """val_suite.py's options for the validation set (one argv item each)."""
    pool, stranger = absolute(d, runs)
    return [f"--pool={','.join(f'{k}={v}' for k, v in pool.items())}",
            f"--stranger={','.join(f'{k}={v}' for k, v in stranger.items())}",
            f"--n={d['n']}", f"--kind={d['kind']}"]


def ceilings_path(d: dict, runs: Path) -> Path:
    return runs / "_val" / f"ceilings_{set_hash(d)}.json"


# --- ceilings ---------------------------------------------------------------------------------


def _rate(rows: list[dict]) -> dict:
    trips = sum(p["n"] for p in rows)
    ok = sum(p["success"] for p in rows)
    return {"success": ok, "trips": trips, "rate": ok / trips}


def _picking(result: dict, n: int, what: str) -> None:
    if result.get("scene_set") != "picking" or result.get("key") != vs.SELECT_KEY:
        raise ValueError(f"{what}: not on the validation scenes (key {result.get('key')})")
    if result["meta"]["n"] != n:
        raise ValueError(f"{what}: n {result['meta']['n']}, the validation set has {n}")


def _pair(result: dict, a: str, b: str, n: int) -> dict:
    p = next((p for p in result["pairs"] if (p["a"], p["b"]) == (a, b)), None)
    if p is None:
        raise ValueError(f"pair {a} + {b} missing")
    if p["n"] != n:
        raise ValueError(f"pair {a} + {b}: {p['n']} trips, not {n}")
    return p


def ceilings(self_results: dict, scripted_result: dict, n: int) -> dict:
    """{"robots": {name: {success, trips, rate}}, "scripted": {...}} from cross_eval results: one
    per robot holding the pair NAME + NAME, and one holding firm + easy in both seat orders."""
    robots = {}
    for name, r in self_results.items():
        _picking(r, n, name)
        robots[name] = _rate([_pair(r, name, name, n)])
    _picking(scripted_result, n, "scripted")
    a, b = SCRIPTED_PAIR
    return {"robots": robots,
            "scripted": {"pair": list(SCRIPTED_PAIR),
                         **_rate([_pair(scripted_result, a, b, n),
                                  _pair(scripted_result, b, a, n)])}}


def _cross_eval(specs: dict, focus: str, n: int, kind: str, jobs: int, tmp: Path,
                extra: list[str] | None = None) -> dict:
    out = tmp / f"{focus}.json"
    cmd = vs.cross_eval_cmd(str(out), specs, focus, n, kind, jobs)
    end = cmd.index("--")  # options go before the end-of-options boundary
    subprocess.run([*cmd[:end], *(extra or []), *cmd[end:]], check=True)
    return json.loads(out.read_text())


def measure_scripted(n: int, kind: str, jobs: int, tmp: Path) -> dict:
    """script:firm with script:easy on the validation scenes, both seat orders, through cross_eval
    --scripted-pairs (it also plays firm with itself, which is not used). The two personalities
    are independent: seat 0 draws from the standard stream (what firm or easy meets with a model
    in that seat), seat 1 from a separate one."""
    a, b = SCRIPTED_PAIR
    return _cross_eval({a: f"script:{a}", b: f"script:{b}"}, a, n, kind, jobs, tmp,
                       ["--scripted-pairs"])


def ceiling_lineage(d: dict, runs: Path, allow_unresolved: bool) -> tuple[dict, dict]:
    """val_suite's path and lineage checks of every pool robot and stranger, each on its own (it
    plays itself): ({name: absolute path}, {name: check_lineage record}). Raises SystemExit as
    val_suite does (a TEST root, a path or layout it refuses, an unresolved lineage without
    allow_unresolved)."""
    pool, stranger = absolute(d, runs)
    reg = lin.registry()
    checked, trace = {}, {}
    for name, path in {**pool, **stranger}.items():
        role = "pool robot" if name in pool else "stranger"
        _, _, p, real = vs.split_robot(f"{name}={path}", f"validation set {role} {name}")
        trace[name] = vs.check_lineage(name, p, {}, {}, reg, allow_unresolved, {name: real},
                                       robot_role=role)
        checked[name] = p
    return checked, trace


def ceiling_lineage_record(trace: dict) -> dict:
    return {k: {"root": t["roots"][k], "unresolved": t["unresolved"]} for k, t in trace.items()}


def measure_ceilings(d: dict, runs: Path, jobs: int, allow_unresolved: bool) -> dict:
    """Play the ceilings through val_suite's checks and cross_eval; the record for the file."""
    checked, trace = ceiling_lineage(d, runs, allow_unresolved)
    before = identity(d, runs)
    with tempfile.TemporaryDirectory(dir=runs / "_val", prefix=".ceilings_") as tmp:
        results = {name: _cross_eval({name: p}, name, d["n"], d["kind"], jobs, Path(tmp))
                   for name, p in checked.items()}
        scripted = measure_scripted(d["n"], d["kind"], jobs, Path(tmp))
    if identity(d, runs) != before:
        raise SystemExit("a model or the evaluator changed while the ceilings were measured; "
                         "run again")
    c = ceilings(results, scripted, d["n"])
    return {"hash": set_hash(d), "identity": before,
            "scripted_personalities": "independent (seat 0 the standard stream, seat 1 a "
                                      "separate one)",
            "n": d["n"], "kind": d["kind"], "key": vs.SELECT_KEY,
            "scene_set": "picking", "pool": d["pool"], "stranger": d["stranger"], **c,
            "lineage": ceiling_lineage_record(trace),
            "allowed_unresolved": any(t["allowed_unresolved"] for t in trace.values()),
            "cross_eval": {**results, "scripted": scripted}}


# --- identity: what a result was made from ---------------------------------------------------


def _sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def evaluator_hash() -> str:
    """sha256 over every .py under scripts/tidycarry/ and src/who_leads/envs/tidycarry/ (sorted
    by path relative to the repo, each path and its bytes), docs/unified-env/strangers.json and
    docs/unified-env/lineage_index.json (the lineage of old runs comes from it)."""
    files = sorted({p for d in EVALUATOR for p in d.rglob("*.py")} | {lin.REGISTRY, lin.INDEX},
                   key=lambda p: p.relative_to(REPO).as_posix())
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(REPO).as_posix().encode() + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def normalizer(model: Path) -> Path:
    """The normalizer cross_eval.load reads for a model (the same expression as there)."""
    return model.with_name(model.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if model.name.startswith("model_") else model.with_name("vecnormalize.pkl")


def run_config(model: Path) -> Path:
    """The cmd.txt cross_eval.load reads for a model (the same expression as there): the runtime
    configuration its seat is built from (Reader windows, net, ...)."""
    return (model.parent if model.name == "model.zip" else model.parent.parent) / "cmd.txt"


def model_identity(model: str | Path) -> dict:
    m = Path(model)
    return {"model": _sha(m), "normalizer": _sha(normalizer(m)), "config": _sha(run_config(m))}


def identity(d: dict, runs: Path, model: str | None = None) -> dict:
    """What a result is made from: the validation-set hash, the evaluator hash and the sha256 of
    every model file played, its normalizer and its run's cmd.txt (X as "x" if given, every pool
    robot and stranger).
    A result is fresh only if its identity equals this, computed now."""
    pool, stranger = absolute(d, runs)
    models = {**({ROBOT: model} if model else {}), **pool, **stranger}
    return {"set": set_hash(d), "evaluator": evaluator_hash(),
            "models": {k: model_identity(v) for k, v in models.items()}}


# --- RUN/val_<hash>.json --------------------------------------------------------------------------


def tag_order(tag: str) -> tuple[int, int]:
    m = TAG.fullmatch(tag)
    if not m:
        raise ValueError(f"tag {tag!r} is not model_<N>_steps or model")
    return (1, 0) if m.group(1) is None else (0, int(m.group(1)))


def expected_models(d: dict, runs: Path) -> dict:
    pool, stranger = absolute(d, runs)
    return {"pool": pool, "stranger": stranger}


def ceilings_fresh(ceil: dict, d: dict, runs: Path, allow_unresolved: bool) -> bool:
    """A ceilings file is reused only if its identity is what is on disk now, unless the caller
    allows unresolved lineages it was measured without that override, and the lineage check of
    its robots, run again now, passes and gives the roots it recorded."""
    if not (ceil.get("hash") == set_hash(d) and ceil.get("identity") == identity(d, runs)
            and (allow_unresolved or not ceil.get("allowed_unresolved", True))):
        return False
    try:
        _, trace = ceiling_lineage(d, runs, allow_unresolved)
    except SystemExit:
        return False
    return ceil.get("lineage") == ceiling_lineage_record(trace)


LINEAGE = ("roots", "relations", "unresolved", "test_roots_met")  # what a tag's check found


def lineage_now(d: dict, runs: Path, model: str, allow_unresolved: bool) -> dict | None:
    """val_suite's lineage check of MODEL as X with the validation set, run now as val_suite runs
    it (the same paths, resolved paths and registry): its record restricted to LINEAGE, or None if
    val_suite would refuse."""
    pool, stranger = absolute(d, runs)
    try:
        _, _, spec, real = vs.split_robot(f"{ROBOT}={model}", "robot under test")
        reals = {ROBOT: real}
        for name, p in {**pool, **stranger}.items():
            reals[name] = vs.split_robot(f"{name}={p}", f"validation set {name}")[3]
        rec = vs.check_lineage(ROBOT, spec, pool, stranger, lin.registry(), allow_unresolved,
                               reals)
    except (SystemExit, OSError, ValueError):
        return None
    return {k: rec[k] for k in LINEAGE}


def tag_fresh(doc: dict, d: dict, runs: Path, model: str, allow_unresolved: bool,
              ident: dict | None = None) -> bool:
    """A tag file counts only if it is for MODEL with this validation set, n, kind and key, its
    identity is what is on disk now (ident, if already computed), unless the caller allows
    unresolved lineages it was played without that override, and val_suite's lineage check, run
    again now, passes and finds what the file recorded (roots, relations, unresolved,
    test_roots_met): a cmd.txt edited since, or a changed lineage index, makes it stale."""
    lineage = doc.get("lineage", {})
    if not (Path(model).is_file() and matches(doc, d, runs, model)
            and doc.get("identity") == (ident or identity(d, runs, model))
            and (allow_unresolved or not lineage.get("allowed_unresolved", True))):
        return False
    now = lineage_now(d, runs, model, allow_unresolved)
    return now is not None and now == {k: lineage.get(k) for k in LINEAGE}


# val_suite / cross_eval diagnostics: never matched ("sight": cross_eval's meta.sight, a sight=
# seat; val_suite refuses one, so it can only come from a result made some other way)
DIAGNOSTICS = ("knockout", "time_limit", "sight")


def matches(doc: dict, d: dict, runs: Path, model: str) -> bool:
    """Whether a val_suite result is for MODEL with this validation set, n, kind and key, played
    without the diagnostics (--knockout, --time-limit, a sight= seat): a result that carries any
    of them, at top level or in its cross_eval meta, never matches."""
    m = doc.get("models", {})
    meta = (doc.get("cross_eval") or {}).get("meta") or {}
    if any(k in doc or k in meta for k in DIAGNOSTICS):
        return False
    return (doc.get("key") == vs.SELECT_KEY and doc.get("scene_set") == "picking"
            and doc.get("n") == d["n"] and doc.get("kind") == d["kind"]
            and doc.get("robot") == ROBOT and m.get("robot") == model
            and {"pool": m.get("pool"), "stranger": m.get("stranger")}
            == expected_models(d, runs))


def _ceiling(p: dict, doc: dict, ceil: dict) -> float | None:
    if p["group"] in ("pool", "stranger"):
        return ceil["robots"][p["name"]]["rate"]
    if p["group"] == "scripted":
        return ceil["scripted"]["rate"]
    if p["group"] == "mirror":
        return next(q["rate"] for q in doc["partners"] if q["group"] == "self")
    return None  # self (it is X's own ceiling) and wrong


def tag_row(tag: str, doc: dict, ceil: dict) -> dict:
    """One tag of val_<hash>.json from its val_suite result and the ceilings."""
    order = tag_order(tag)
    partners = []
    for p in doc["partners"]:
        c = _ceiling(p, doc, ceil)
        partners.append({"name": p["name"], "group": p["group"], "rate": p["rate"],
                         "success": p["success"], "trips": p["trips"], "phases": p["phases"],
                         "ceiling": c, "share": p["rate"] / c if c else None,
                         "weak_ceiling": c is not None and c < WEAK})
    return {"tag": tag, "steps": None if order[0] else order[1], "final": bool(order[0]),
            "summary": doc["summary"],
            "groups": {g: v["rate"] for g, v in doc["groups"].items()},
            "partners": partners,
            "allowed_unresolved": doc["lineage"]["allowed_unresolved"],
            "identity": doc.get("identity")}


def val_record(run_id: str, d: dict, ceil: dict, docs: dict) -> dict:
    """RUN/val_<hash>.json from {tag: val_suite result} (already checked to match the validation
    set) and the ceilings record. Pure."""
    if ceil["hash"] != set_hash(d):
        raise ValueError(f"ceilings are for validation set {ceil['hash']}, not {set_hash(d)}")
    tags = [tag_row(t, docs[t], ceil) for t in sorted(docs, key=tag_order)]
    verified = [r for r in tags if not r["allowed_unresolved"]]
    best = max(verified, key=lambda r: (r["summary"], tag_order(r["tag"])))["tag"] \
        if verified else None
    why = None if verified else (
        "no tags" if not tags else "no verified tag: every tag was played with "
        "--allow-unresolved, whose roots were not verified")
    return {"about": [
                "Validation suite results of one run (val_suite.py via val_eval.sh), on the "
                "validation scenes; summary = the raw mean of section 3, shares of the ceiling "
                "are reported next to it, not folded in.",
                "best is the tag with the highest summary; the best of several noisy checkpoints "
                "is biased upward on these scenes, so confirm it elsewhere before trusting it.",
                "A tag with allowed_unresolved true has roots that were not verified and is not "
                "for decisions: it is listed but never best."],
            "run": run_id, "val_set": {"pool": d["pool"], "stranger": d["stranger"],
                                       "n": d["n"], "kind": d["kind"]},
            "hash": set_hash(d), "key": vs.SELECT_KEY, "scene_set": "picking",
            "ceilings": {"robots": ceil["robots"], "scripted": ceil["scripted"],
                         "allowed_unresolved": ceil.get("allowed_unresolved", False)},
            "tags": tags, "best": best, "best_missing": why}


RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def run_paths(d: dict, runs: Path, run_id: str) -> tuple[Path, Path]:
    """(RUN/val/<hash>, RUN/val_<hash>.json) of this validation set, refused (SystemExit) unless
    RUN_ID is a plain folder name of a run folder and none of these, nor RUN, RUN/val or the lock
    in RUN/val/<hash>, is a symlink: a call writes only its own set's files, and only in the run
    folder itself."""
    if not RUN_ID.fullmatch(run_id) or ".." in run_id:
        raise SystemExit(f"{run_id!r} is not a run folder name")
    run, h = runs / run_id, set_hash(d)
    folder, result = run / "val" / h, run / f"val_{h}.json"
    for p in (run, run / "val", folder, folder / ".lock", result):
        if p.is_symlink():
            raise SystemExit(f"{p} is a symlink; nothing is written through it")
    if not run.is_dir():
        raise SystemExit(f"{run} is not a run folder")
    return folder, result


def skip_record(run_id: str, d: dict, reason: str) -> dict:
    """RUN/val_<hash>.json for a run this call skipped: no tags, best null and why."""
    return {"about": ["This call of val_eval.sh skipped the run; nothing here is a result, and "
                      "an earlier result of the run is no longer valid."],
            "run": run_id, "val_set": {"pool": d["pool"], "stranger": d["stranger"],
                                       "n": d["n"], "kind": d["kind"]},
            "hash": set_hash(d), "key": vs.SELECT_KEY, "scene_set": "picking",
            "tags": [], "best": None, "best_missing": f"skipped: {reason}", "skipped": reason}


def tag_model(runs: Path, run_id: str, tag: str) -> Path:
    run = runs / run_id
    return run / ("model.zip" if tag == "model" else f"checkpoints/{tag}.zip")


def build(d: dict, runs: Path, run_id: str, tags: list[str], allow_unresolved: bool) -> dict:
    """RUN/val_<hash>.json from the tags selected in this call only (their files in
    RUN/val/<hash>/). Fails closed (SystemExit naming the tags) if any selected tag's file or model
    is missing or the tag is stale, for example a checkpoint rewritten after the wrapper verified
    it: a best over an incomplete selection is never written. The ceilings must be fresh too."""
    folder, _ = run_paths(d, runs, run_id)
    f = ceilings_path(d, runs)
    ceil = json.loads(f.read_text()) if f.exists() else {}
    if not ceilings_fresh(ceil, d, runs, allow_unresolved):
        raise SystemExit(f"{f.name}: missing or stale (models, evaluator or the unresolved "
                         "override changed); run the ceilings again")
    docs, bad = {}, []
    for tag in tags:
        if not TAG.fullmatch(tag):
            raise SystemExit(f"tag {tag!r} is not model_<N>_steps or model")
        out = folder / f"{tag}.json"
        model = str(tag_model(runs, run_id, tag))
        if out.is_file():
            doc = json.loads(out.read_text())
            if tag_fresh(doc, d, runs, model, allow_unresolved):
                docs[tag] = doc
                continue
        bad.append(tag)
    if bad:
        raise SystemExit(f"{run_id}: selected tags missing or stale since they were verified: "
                         + ", ".join(bad))
    return val_record(run_id, d, ceil, docs)


def stamp(d: dict, runs: Path, out: Path, model: str, before: dict) -> None:
    """Write the identity into a fresh val_suite result, if nothing changed while it was played."""
    now = identity(d, runs, model)
    if now != before:
        out.unlink(missing_ok=True)
        raise SystemExit(f"{model}: a model or the evaluator changed while it was played; "
                         "the result is dropped")
    doc = json.loads(out.read_text())
    vs.write_atomic(out, json.dumps({**doc, "identity": now}))


WRITERS = ("ceilings", "stamp", "build", "skipped")  # the commands that write a file


def check_hash(d: dict, path: str, expected: str) -> None:
    """Refuse (SystemExit) a validation set whose hash is not the one the caller computed: a
    command that writes never writes another set's files."""
    if set_hash(d) != expected:
        raise SystemExit(f"{path}: the validation set has hash {set_hash(d)}, not the expected "
                         f"{expected}; nothing is written")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("args", "hash", "ceilings", "identity", "fresh", "stamp", "build", "skipped"):
        s = sub.add_parser(name)
        s.add_argument("val_set")
        s.add_argument("runs")
        if name in WRITERS:
            s.add_argument("--expect-hash", required=True,
                           help="the validation-set hash the caller computed; refused if the "
                                "set read now has another")
        if name in ("ceilings", "fresh", "build"):
            s.add_argument("--allow-unresolved", action="store_true")
        if name == "ceilings":
            s.add_argument("--jobs", type=int, default=1)
            s.add_argument("--force", action="store_true", help="measure even if fresh")
        if name in ("identity", "fresh", "stamp"):
            s.add_argument("model")
        if name in ("fresh", "stamp"):
            s.add_argument("out")
        if name == "stamp":
            s.add_argument("before", help="the identity printed by 'identity' before playing")
        if name in ("build", "skipped"):
            s.add_argument("run_id")
        if name == "build":
            s.add_argument("tags", nargs="*")
        if name == "skipped":
            s.add_argument("reason")
    a = ap.parse_args(argv)
    d, runs = load_set(a.val_set), Path(a.runs).absolute()
    if a.cmd in WRITERS:
        check_hash(d, a.val_set, a.expect_hash)
    if a.cmd == "args":
        print("\n".join(suite_args(d, runs)))
    elif a.cmd == "hash":
        print(set_hash(d))
    elif a.cmd == "ceilings":
        f = ceilings_path(d, runs)
        if not a.force and f.exists() \
                and ceilings_fresh(json.loads(f.read_text()), d, runs, a.allow_unresolved):
            print(f"ceilings: {f.name} (reused)")
            return 0
        f.parent.mkdir(parents=True, exist_ok=True)
        rec = measure_ceilings(d, runs, a.jobs, a.allow_unresolved)
        vs.write_atomic(f, json.dumps(rec))
        print(f"ceilings: {f.name} (measured)")
    elif a.cmd == "identity":
        print(json.dumps(identity(d, runs, a.model)))
    elif a.cmd == "fresh":
        try:
            doc = json.loads(Path(a.out).read_text())
        except (OSError, ValueError):
            return 1
        return 0 if tag_fresh(doc, d, runs, a.model, a.allow_unresolved) else 1
    elif a.cmd == "stamp":
        stamp(d, runs, Path(a.out), a.model, json.loads(a.before))
    elif a.cmd == "skipped":
        _, result = run_paths(d, runs, a.run_id)
        vs.write_atomic(result, json.dumps(skip_record(a.run_id, d, a.reason), indent=1))
        print(f"{a.run_id}: skipped ({a.reason}); {result}")
    else:
        rec = build(d, runs, a.run_id, a.tags, a.allow_unresolved)
        _, result = run_paths(d, runs, a.run_id)
        vs.write_atomic(result, json.dumps(rec, indent=1))
        b = next((t for t in rec["tags"] if t["tag"] == rec["best"]), None)
        print(f"{a.run_id}: {len(rec['tags'])} tags, best {rec['best']}"
              + (f" (summary {b['summary']:.3f})" if b else f" ({rec['best_missing']})")
              + f"; {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
