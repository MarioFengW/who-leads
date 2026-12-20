"""The validation suite (AUDIT-SPEC section 3, work item E2): one robot under test against a fixed
set of partners on the validation scenes (the picking key, SELECT_KEY), and the one summary number
every decision before the final test is made on.

    python scripts/tidycarry/val_suite.py OUT.json X=MODEL.zip --pool NAME=MODEL.zip,... \
        --stranger NAME=MODEL.zip [--n 32] [--jobs J] [--kind T1]

X is the only robot under test (cross_eval --focus X). It is paired, deterministic, both seat
orders, n trips per ordered pair, on the validation scenes (the picking key, SELECT_KEY; there is
no option for the test scenes) with these partners, each in a group:

    self      X with itself (one ordered pair: X in both seats)
    mirror    X with X run through the left-right mirror (named "<X>-mirror")
    scripted  script:easy, script:firm, script:mild, script:changer
    wrong     script:wrong
    pool      every --pool robot
    stranger  every --stranger robot (a validation stranger: a train root X never met)

The trips are played by cross_eval.py itself, run as a subprocess with --key SELECT_KEY and
--focus X, so trips, seats, scenes and phases are exactly cross_eval's (cross_eval.py has no entry
point other than its command line, and a subprocess leaves its code and global state untouched).

The numbers (summarize, a pure function of the cross_eval result):
- a partner's trips are both seat orders together (X in seat 0 and X in seat 1; for self the one
  pair X + X), its success rate = successes / trips;
- a group's rate is the plain mean of its partners' success rates (not pooled trips, so a group
  with more partners does not weigh more and every partner counts the same within its group);
- summary = the plain mean of four group rates: mirror, scripted (easy, firm, mild, changer),
  pool and stranger. self and wrong are reported but left out of the summary.
So with pool robots p1..pk and strangers s1..sm:
    summary = (rate(mirror) + mean(rate(easy), rate(firm), rate(mild), rate(changer))
               + mean(rate(p1)..rate(pk)) + mean(rate(s1)..rate(sm))) / 4
A missing ordered pair, or a pair with fewer trips than n, is refused rather than averaged over.

Refused at start, before anything is played:
- a name of X, a pool robot or a stranger that is not letters, digits, "_", "." and "-" starting
  with a letter or digit (names reach cross_eval's command line and its --focus list); a pool or
  stranger name equal to X, to the mirror's name or a scripted style, or repeated; no pool; no
  stranger;
- X named like a scripted partner (easy, firm, mild, changer, wrong);
- a model given as script: or mirror: (the suite makes its own mirror of X and its own scripted
  partners), or as sight= (cross_eval's obstacle-range diagnostic, never a validation result), or
  whose absolute path (as given, symlinks not resolved) is not an existing
  RUN/model.zip (RUN not named "checkpoints") or RUN/checkpoints/model_<N>_steps.zip, or whose RUN
  has no cmd.txt (also with --allow-unresolved). Only in these two layouts does cross_eval load the
  config from the folder lineage.py traces;
- a symlink at or below RUN (the model file, the checkpoints folder, RUN itself, RUN/cmd.txt), a
  ".." in the path, or a model file with more than one hard link. Symlinks above RUN (the lab's runs
  folder) are allowed. So the file loaded is RUN's own file, and the absolute path is used for the
  lineage check (lineage.py maps other hosts' paths through the "runs/who-leads" in it) and the
  cross_eval command line. The fully resolved path is traced as well, and a TEST root found there
  is refused too (a resolved trace that is only unresolved is not);
- any model the suite loads (X, every pool robot, every stranger) whose root is a TEST root of
  docs/unified-env/strangers.json (test roots are opened only once, at the end), always; a root
  is matched on its seed part (lineage.listed_roots), so the listed "s52" also refuses
  "s52/512,512" and its Reader descendants;
- any of them whose lineage cannot be traced, unless --allow-unresolved, which is then written into
  OUT.json with the names it covered;
- a stranger that is not "strangers" to X by lineage.py (same root, or one has met the other's
  root; lineage.family_relation: roots of a seed family listed in strangers.json as test or
  validation roots are compared on their seed part, so s53 and s53/512,512 are the same root).
  Pool robots may be relatives of X.
A result with "allowed_unresolved" true has roots that were not verified and is not to be used for
a decision.
The checks follow paths and cmd.txt; a byte-for-byte copy of a model into another run folder
cannot be told apart, so models are evaluated in the run folder that made them or in a copy of the
whole folder.
If X met a TEST root in training (its lineage's "met"), it is not refused, since the suite does not
play that robot, but OUT.json records it under lineage.test_roots_met and a line is printed.

The suite reports no ceilings (AUDIT-SPEC section 3); they are measured once per scene set by the
wrapper that calls it.

Diagnostics: --knockout touch and --time-limit SECONDS are passed to cross_eval as they are (see
there: X's touch input at its normalizer's mean in every seat X holds, the mirror and the other
partners unchanged; an evaluation-only trip limit). OUT.json then has "knockout" (cross_eval's
meta.knockout) and/or "time_limit" at top level, and cross_eval's meta records them too. Such a
result is never a normal validation result: val_eval.py has no such option and refuses any result
that carries either (val_eval.matches), so it is never fresh, built into val_<hash>.json or best.

OUT.json: "robot", "key", "scene_set" ("picking"), "n", "kind", "models" (paths as given, and
under "resolved" the same with every symlink resolved),
"partners" (per partner: name, group, relation, trips, success, rate, phases, and "orders": the
same per seat order), "groups" (rate per group), "summary", "lineage" (roots of every model, the
strangers' relations to X, the unresolved ones allowed, test_roots_met and stranger_val_root:
per stranger, whether its root is a VALIDATION root of strangers.json; not a refusal),
"cross_eval_cmd" and
"cross_eval" (the full cross_eval result the numbers come from, trips included).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lineage as lin  # noqa: E402
from cross_eval import PHASES, SELECT_KEY, scene_label  # noqa: E402

SCRIPTED = ("easy", "firm", "mild", "changer")  # the scripted group of the summary
GROUPS = ("self", "mirror", "scripted", "wrong", "pool", "stranger")
SUMMARY_GROUPS = ("mirror", "scripted", "pool", "stranger")  # self and wrong are left out
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # no option look-alikes, commas or "="
CROSS_EVAL = HERE / "cross_eval.py"
CHECKPOINT = re.compile(r"model_\d+_steps\.zip")
LAYOUTS = "RUN/model.zip or RUN/checkpoints/model_<N>_steps.zip"


def mirror_name(robot: str) -> str:
    return f"{robot}-mirror"


def partner_specs(robot: str, spec: str, pool: dict, strangers: dict) -> tuple[dict, dict]:
    """({name: cross_eval spec} for every robot cross_eval plays, X first; {partner: group})."""
    rows = [(robot, spec, "self"), (mirror_name(robot), f"mirror:{spec}", "mirror"),
            *((s, f"script:{s}", "scripted") for s in SCRIPTED), ("wrong", "script:wrong", "wrong"),
            *((p, x, "pool") for p, x in pool.items()),
            *((s, x, "stranger") for s, x in strangers.items())]
    names = [r[0] for r in rows]
    clash = sorted({x for x in names if names.count(x) > 1})
    if clash:  # a dict would keep only the last one, silently
        raise ValueError(f"names used by more than one partner: {clash}")
    return {n: x for n, x, _ in rows}, {n: g for n, _, g in rows}


def parse_robots(arg: str | None, what: str) -> tuple[dict, dict, dict]:
    """"NAME=MODEL,NAME2=MODEL2" -> ({NAME: MODEL as given}, {NAME: absolute MODEL},
    {NAME: resolved MODEL}); refuses an empty list and repeated names."""
    items = [x for x in (arg or "").split(",") if x]
    if not items:
        raise SystemExit(f"--{what}: at least one NAME=MODEL.zip is needed")
    given, path, real = {}, {}, {}
    for x in items:
        name, *m = split_robot(x, f"--{what}")
        if name in given:
            raise SystemExit(f"--{what}: the name {name!r} is given twice")
        given[name], path[name], real[name] = m
    return given, path, real


def split_robot(arg: str, what: str) -> tuple[str, str, str, str]:
    """"NAME=MODEL.zip" -> (NAME, MODEL.zip as given, absolute, resolved), refusing a name
    cross_eval's command line could misread and a model cross_eval and lineage.py would not read
    from the same run (model_run), or that is not RUN's own file."""
    name, sep, spec = arg.partition("=")
    if not sep or not NAME.fullmatch(name):
        raise SystemExit(f"{what} {arg!r}: expected NAME=MODEL.zip with NAME made of letters, "
                         "digits, '_', '.' and '-', starting with a letter or digit")
    if spec.startswith(("script:", "mirror:")):
        raise SystemExit(f"{what} {name}: {spec.split(':')[0]}: is not allowed; the suite adds "
                         "its own scripted partners and its own mirror of X")
    if spec.startswith("sight="):
        raise SystemExit(f"{what} {name}: sight= is not allowed; a robot with another obstacle "
                         "range is a cross_eval diagnostic, never a validation result")
    p = Path(spec).absolute()
    if ".." in p.parts:
        raise SystemExit(f"{what} {name}: {spec!r} contains '..'; give the path without it")
    if not p.exists():
        raise SystemExit(f"{what} {name}: {spec!r} does not exist")
    if not p.is_file():
        raise SystemExit(f"{what} {name}: {spec!r} is not a .zip model file (a run folder is not "
                         f"enough: name its model.zip or a checkpoint, {LAYOUTS})")
    run = model_run(p)
    if run is None:
        raise SystemExit(f"{what} {name}: {spec!r} is not {LAYOUTS}, the two layouts in which "
                         "cross_eval and lineage.py read the same run")
    # nothing at or below RUN may point elsewhere: the file loaded must be RUN's own
    below = [(p, "the model file"), (run, "the run folder"), (run / "cmd.txt", "cmd.txt")]
    if p.parent != run:
        below.insert(1, (p.parent, "the checkpoints folder"))
    for q, label in below:
        if q.is_symlink():
            raise SystemExit(f"{what} {name}: {label} {q} is a symlink; evaluate the model in "
                             "the run folder that made it, or make a real copy of the whole "
                             "folder")
    if not (run / "cmd.txt").is_file():
        raise SystemExit(f"{what} {name}: {run / 'cmd.txt'} is missing; cross_eval cannot load "
                         "a model without it (--allow-unresolved does not cover this)")
    if p.stat().st_nlink > 1:
        raise SystemExit(f"{what} {name}: {p} has {p.stat().st_nlink} hard links, so it may "
                         "belong to another run; make a real copy of the run folder")
    return name, spec, str(p), str(p.resolve(strict=True))


def model_run(real: Path) -> Path | None:
    """The run folder of a model path in one of the two accepted layouts, else None.
    cross_eval.load reads cmd.txt from p.parent for a file named model.zip and from p.parent.parent
    otherwise; lineage.run_dir takes p.parent.parent when the parent is named checkpoints and
    p.parent otherwise. They agree only in these two layouts (tested; keep them the same)."""
    if real.name == "model.zip" and real.parent.name != "checkpoints":
        return real.parent
    if CHECKPOINT.fullmatch(real.name) and real.parent.name == "checkpoints":
        return real.parent.parent
    return None


def check_names(robot: str, pool: dict, strangers: dict) -> None:
    """Every partner needs its own name: cross_eval keys pairs by name."""
    if robot in (*SCRIPTED, "wrong"):
        raise SystemExit(f"robot under test {robot!r} is named like a scripted partner; "
                         "pick another name")
    fixed = {robot: "the robot under test", mirror_name(robot): "the mirror partner",
             **{s: "a scripted partner" for s in (*SCRIPTED, "wrong")}}
    both = sorted(set(pool) & set(strangers))
    if both:
        raise SystemExit(f"names given both as pool and as stranger: {both}")
    for name in [*pool, *strangers]:
        if name in fixed:
            raise SystemExit(f"partner name {name!r} is already {fixed[name]}; pick another name")


def check_lineage(robot: str, spec: str, pool: dict, strangers: dict, reg: dict,
                  allow_unresolved: bool, real: dict | None = None,
                  robot_role: str = "the robot under test") -> dict:
    """Lineage check of every model the suite loads (lineage.py, as cross_eval uses it). Returns
    the record for OUT.json; raises SystemExit if any model's root is a TEST root (always), if a
    lineage cannot be traced (unless allow_unresolved), or if a stranger is a relative of X (same
    root, or met). The paths are traced as given (absolute); real = {name: resolved path} is traced
    as well, and a TEST root there is refused too (only that: a resolved path may lose the
    runs/who-leads marker lineage.py maps other hosts' paths with, and then be unresolved)."""
    test = reg["test_roots"]  # matched on the seed part (lin.listed_roots): "s52" covers
    # "s52/512,512" and "s52/512,512/r5"
    trace = {name: lin.lineage(s) for name, s in {robot: spec, **pool, **strangers}.items()}
    physical = {name: lin.lineage(r)["root"] for name, r in (real or {}).items()}
    for name, t in trace.items():
        what = (robot_role if name == robot
                else "pool robot" if name in pool else "stranger")
        resolved_at = f" (traced on the resolved path {(real or {}).get(name)})"
        for root, where in ((t["root"], ""), (physical.get(name), resolved_at)):
            if root is not None and lin.listed_roots([root], test):
                raise SystemExit(f"{what} {name}: root {root} is a TEST root "
                                 f"({lin.REGISTRY.name}){where}; test roots are opened only at "
                                 "the final test")
    tx = trace[robot]
    rec = {"roots": {name: t["root"] for name, t in trace.items()}, "relations": {},
           "unresolved": [name for name, t in trace.items() if not t["resolved"]],
           "test_roots_met": lin.listed_roots(tx["met"], test)}
    for name in strangers:
        ts = trace[name]
        # roots of a registered seed family (test or validation roots) are compared on their
        # seed part: X s53 and a stranger s53/512,512 are the same root
        rel = lin.family_relation(tx, ts, reg)
        rec["relations"][name] = rel
        # an unresolved pair is still refused if the parts that are known show a relative
        if rel not in ("strangers", "unresolved") or lin.related_where_known(tx, ts, reg):
            rel = rel if rel != "unresolved" else "unresolved, and related where known"
            raise SystemExit(f"stranger {name} is not a stranger to {robot}: {rel} "
                             f"(roots {tx['root']} and {ts['root']})")
    if rec["unresolved"] and not allow_unresolved:
        raise SystemExit(f"lineage cannot be traced for {rec['unresolved']}, so their roots "
                         "cannot be checked; pass --allow-unresolved to run anyway (OUT.json "
                         "then records it)")
    rec["allowed_unresolved"] = bool(rec["unresolved"])
    # whether each stranger's root is a VALIDATION root (reg["val_roots"], seed part); recorded,
    # never refused (the strangers before Dec 20 are train roots)
    val = reg.get("val_roots", [])
    rec["stranger_val_root"] = {name: bool(lin.listed_roots([trace[name]["root"]], val))
                                for name in strangers}
    return rec


def write_atomic(path: Path, text: str) -> None:
    """Write text to path through a temporary file next to it and os.replace, so an interruption
    leaves either the old file or the new one, never a cut-off file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _count(rows: list[dict]) -> dict:
    trips = sum(p["n"] for p in rows)
    ok = sum(p["success"] for p in rows)
    return {"trips": trips, "success": ok, "rate": ok / trips,
            "phases": {ph: sum(p["phases"][ph] for p in rows) for ph in PHASES}}


def summarize(result: dict, robot: str, groups: dict) -> dict:
    """The validation-suite numbers from a cross_eval result (its OUT.json as a dict) and
    {partner: group}
    (the robot itself is the "self" partner). Pure: reads nothing else. Refuses (ValueError) a
    result that is not on the validation scenes, a missing ordered pair, a pair with fewer than n
    trips, an unknown group or an empty summary group."""
    if result.get("scene_set") != "picking" or result.get("key") != SELECT_KEY:
        raise ValueError("the validation suite is played on the validation scenes (the picking "
                         f"key, SELECT_KEY = {SELECT_KEY}); "
                         f"this result is on {result.get('scene_set')} (key {result.get('key')})")
    n = result["meta"]["n"]
    cell = {(p["a"], p["b"]): p for p in result["pairs"]}
    partners = []
    for name, group in groups.items():
        if group not in GROUPS:
            raise ValueError(f"{name}: unknown group {group!r}")
        orders = [(robot, robot)] if name == robot else [(robot, name), (name, robot)]
        missing = [o for o in orders if o not in cell]
        if missing:
            raise ValueError(f"{name}: pair(s) {missing} missing from the cross_eval result")
        short = [(o, cell[o]["n"]) for o in orders if cell[o]["n"] != n]
        if short:
            raise ValueError(f"{name}: pair(s) with other than n={n} trips: {short}")
        rows = [cell[o] for o in orders]
        rels = {p["relation"] for p in rows}
        partners.append({"name": name, "group": group,
                         "relation": rels.pop() if len(rels) == 1 else sorted(rels),
                         **_count(rows),
                         "orders": [{"a": p["a"], "b": p["b"], **_count([p])} for p in rows]})
    rates = {g: [p["rate"] for p in partners if p["group"] == g] for g in GROUPS}
    empty = [g for g in SUMMARY_GROUPS if not rates[g]]
    if empty:
        raise ValueError(f"summary groups without partners: {empty}")
    group_rate = {g: sum(r) / len(r) for g, r in rates.items() if r}
    return {"partners": partners,
            "groups": {g: {"rate": group_rate[g], "partners": len(rates[g])} for g in group_rate},
            "summary": sum(group_rate[g] for g in SUMMARY_GROUPS) / len(SUMMARY_GROUPS)}


def cross_eval_cmd(out: str, specs: dict, robot: str, n: int, kind: str, jobs: int,
                   knockout: str = "none", time_limit: float | None = None) -> list[str]:
    """The child's argv. Options are written as --opt=value and OUT and every NAME=MODEL come
    after an end-of-options "--", so no name, path or value can be read as another option.
    --knockout and --time-limit are passed only when set (the argv is otherwise unchanged)."""
    extra = ([f"--knockout={knockout}"] if knockout != "none" else []) \
        + ([f"--time-limit={time_limit!r}"] if time_limit is not None else [])
    return [sys.executable, str(CROSS_EVAL), f"--kind={kind}", f"--n={n}", f"--jobs={jobs}",
            f"--key={SELECT_KEY}", f"--focus={robot}", *extra, "--", out,
            *(f"{k}={v}" for k, v in specs.items())]


def table(robot: str, s: dict) -> str:
    lines = [f"{'partner':>16s} {'group':>9s} {'relation':>10s}  success         "
             + "  ".join(PHASES)]
    for p in s["partners"]:
        rel = p["relation"] if isinstance(p["relation"], str) else "/".join(p["relation"])
        lines.append(f"{p['name']:>16s} {p['group']:>9s} {rel:>10s}  "
                     f"{p['success']:>3d}/{p['trips']:<3d} {p['rate']:6.1%}  "
                     + "  ".join(f"{p['phases'][ph]:>{len(ph)}d}" for ph in PHASES))
    for g, v in s["groups"].items():
        used = "" if g in SUMMARY_GROUPS else "  (not in summary)"
        lines.append(f"group {g:>9s}: {v['rate']:6.1%} over {v['partners']} partner(s){used}")
    lines.append(f"validation summary of {robot}: {s['summary']:.1%} "
                 f"(mean of {', '.join(SUMMARY_GROUPS)}; validation scenes)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("out")
    ap.add_argument("robot", help="NAME=MODEL.zip, the robot under test")
    ap.add_argument("--pool", required=True, help="NAME=MODEL.zip,... X's pool robots")
    ap.add_argument("--stranger", required=True, help="NAME=MODEL.zip,... validation strangers")
    ap.add_argument("--n", type=int, default=32, help="trips per ordered pair")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--kind", default="T1")
    ap.add_argument("--allow-unresolved", action="store_true",
                    help="run even if a lineage cannot be traced (recorded in OUT.json)")
    ap.add_argument("--knockout", default="none", choices=("none", "touch"),
                    help="cross_eval --knockout for X (diagnostic; recorded, never a normal "
                         "result: val_eval.py does not accept it)")
    ap.add_argument("--time-limit", type=float, default=None,
                    help="cross_eval --time-limit SECONDS (diagnostic; recorded, never a normal "
                         "result: val_eval.py does not accept it)")
    a = ap.parse_args(argv)
    if a.time_limit is not None and not (a.time_limit > 0 and a.time_limit != float("inf")):
        raise SystemExit(f"--time-limit {a.time_limit}: a positive number of seconds")
    robot, given, spec, real = split_robot(a.robot, "robot under test")
    if a.n < 1:
        raise SystemExit(f"--n {a.n}: at least one trip per pair")
    pool_given, pool, pool_real = parse_robots(a.pool, "pool")
    strangers_given, strangers, strangers_real = parse_robots(a.stranger, "stranger")
    check_names(robot, pool, strangers)
    trace = check_lineage(robot, spec, pool, strangers, lin.registry(), a.allow_unresolved,
                          {robot: real, **pool_real, **strangers_real})
    if trace["test_roots_met"]:
        print(f"note: {robot} met TEST root(s) {trace['test_roots_met']} in training; recorded "
              "in OUT.json (the suite does not play them)")
    specs, groups = partner_specs(robot, spec, pool, strangers)
    out = Path(a.out).absolute()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".val_suite_") as tmp:
        ce_out = str(Path(tmp) / "cross_eval.json")
        cmd = cross_eval_cmd(ce_out, specs, robot, a.n, a.kind, a.jobs, a.knockout,
                             a.time_limit)
        subprocess.run(cmd, check=True)
        result = json.loads(Path(ce_out).read_text())
    try:
        s = summarize(result, robot, groups)
    except ValueError as e:
        raise SystemExit(f"cross_eval result refused: {e}") from None
    for p in s["partners"]:  # cross_eval must agree with the check at start
        if p["group"] == "stranger" and p["relation"] != trace["relations"][p["name"]]:
            raise SystemExit(f"{p['name']}: cross_eval says {p['relation']}, the lineage check "
                             f"said {trace['relations'][p['name']]}")
    doc = {"robot": robot, "key": result["key"], "scene_set": scene_label(result["key"]),
           "n": a.n, "kind": a.kind,
           "models": {"robot": given, "pool": pool_given, "stranger": strangers_given,
                      "resolved": {"robot": real, "pool": pool_real,
                                   "stranger": strangers_real}},
           **s, "lineage": trace,
           # diagnostics, only when set: such a result is never a normal validation result
           **({"knockout": result["meta"]["knockout"]} if a.knockout != "none" else {}),
           **({"time_limit": a.time_limit} if a.time_limit is not None else {}),
           "cross_eval_cmd": [Path(cmd[1]).name, *cmd[2:-len(specs) - 1], "OUT",
                              *cmd[-len(specs):]],
           "cross_eval": result}
    write_atomic(out, json.dumps(doc))
    print(table(robot, s))
    if a.knockout != "none" or a.time_limit is not None:
        print(f"diagnostic run (knockout {a.knockout}, time limit {a.time_limit}): not a normal "
              "validation result")


if __name__ == "__main__":
    main()
