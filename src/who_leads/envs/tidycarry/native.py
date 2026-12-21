"""The env's inner physics loop in C (tidystep.c): built on first use, checked against Python,
optional. `TidyCarryEnv.use_native()` turns it on for one env; without it, or when it cannot be
built or fails a check here, the env runs its Python loop, which is the definition.

Same numbers as the Python loop to the last bit (tidystep.c says how; tests/
test_tidycarry_native.py compares whole trips). What is checked before the library is used:
- it was built against this MuJoCo's headers (mjVERSION_HEADER == mujoco.mj_version());
- its copy of math.hypot and its squares equal Python's on 50,000 number pairs and triples spread
  over 600 binary orders of magnitude (so a different CPython or C library is noticed).

Build: `cc -O2 -ffp-contract=off -fno-fast-math -fno-builtin-pow -shared -fPIC` with the headers
of the installed mujoco package; the library calls mj_step through a pointer taken from the
loaded libmujoco, so nothing is linked. The .so is kept in $WHO_LEADS_NATIVE_DIR, else
$XDG_CACHE_HOME/who-leads/native, else ~/.cache/who-leads/native, under a name made from the
source, the MuJoCo and Python versions and the machine, so hosts that share a home folder do not
share a build. $CC picks the compiler (default cc, then gcc, then clang).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

SOURCE = Path(__file__).with_name("tidystep.c")
ABI = 2
MJ_ERROR, OVERFLOW = -1, -2  # tidy_run: what the Python loop would have raised
FLAGS = ("-O2", "-ffp-contract=off", "-fno-fast-math", "-fno-builtin-pow", "-shared", "-fPIC")
N_STATE, N_INT = 20, 6  # doubles (commands, targets, norms, peak), longs (above, reason)
REASONS = (None, "force", "moment", "arm_limit")


class NativeUnavailable(RuntimeError):
    """The C loop cannot be used here; str() says why."""


class Const(ctypes.Structure):
    """TidyConst of tidystep.c."""

    _fields_ = [(n, ctypes.c_double) for n in (
        "lin_step", "yaw_step", "gain", "cap", "ygain", "ycap", "limit_f", "limit_m",
        "yaw_limit")] + [(n, ctypes.c_long) for n in ("rigid", "need", "has_yaw_limit")] + [
        ("base_v", ctypes.c_long * 6), ("sensor", ctypes.c_long * 4), ("rz", ctypes.c_long * 2)]


def cache_dir() -> Path:
    root = os.environ.get("WHO_LEADS_NATIVE_DIR")
    if root:
        return Path(root)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "who-leads" / "native"


def _compiler() -> str:
    for name in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if name and shutil.which(name):
            return shutil.which(name)
    raise NativeUnavailable("no C compiler found (cc, gcc, clang; or set $CC)")


def _library_path(cc: str) -> Path:
    version = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout
    key = hashlib.sha256("\n".join((
        SOURCE.read_text(), " ".join(FLAGS), mujoco.__version__, sys.version, platform.machine(),
        platform.node(), version)).encode()).hexdigest()[:16]
    return cache_dir() / f"tidystep-{key}.so"


def build() -> Path:
    """The path of the built library (built now if it is not there yet)."""
    cc = _compiler()
    out = _library_path(cc)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    include = Path(mujoco.__file__).parent / "include"
    if not (include / "mujoco" / "mujoco.h").exists():
        raise NativeUnavailable(f"MuJoCo headers not found in {include}")
    # build under a private name, then rename: two processes may build at once
    fd, tmp = tempfile.mkstemp(suffix=".so", prefix=out.stem + ".", dir=out.parent)
    os.close(fd)
    try:
        done = subprocess.run([cc, *FLAGS, f"-I{include}", str(SOURCE), "-o", tmp, "-lm"],
                              capture_output=True, text=True)
        if done.returncode:
            raise NativeUnavailable(f"{cc} failed:\n{done.stderr[-2000:]}")
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return out


def _check_arithmetic(lib) -> None:
    """The library's hypot and squares against Python's, bit for bit."""
    rng = random.Random(20261221)
    hyp, norm = lib.py_hypot2, lib.py_norm3
    cases = [(0.0, 0.0), (3.0, 4.0), (-3.0, 4.0), (1e-320, 1e-320), (5e-324, 0.0),
             (1e308, 1e308), (1.0, 1e-17), (0.0, -2.5)]
    for _ in range(50_000):
        scale = 2.0 ** rng.randint(-300, 300)
        cases.append((rng.uniform(-1, 1) * scale, rng.uniform(-1, 1) * scale
                      * 2.0 ** rng.choice((0, 0, 0, -1, 1, -30, 30, -60))))
    for x, y in cases:
        if hyp(x, y).hex() != math.hypot(x, y).hex():
            raise NativeUnavailable(f"hypot({x!r}, {y!r}) differs from Python's")
    for x, y in cases[8:20_008]:
        z = rng.uniform(-1, 1) * abs(x)
        if x * x + y * y + z * z > 1e300:
            continue  # Python raises OverflowError on x ** 2 there; wrist loads are far below
        if norm(x, y, z).hex() != math.sqrt(x ** 2 + y ** 2 + z ** 2).hex():
            raise NativeUnavailable(f"norm({x!r}, {y!r}, {z!r}) differs from Python's")


_LIB = None  # None: not tried; False: tried and unavailable; else the Library
_WHY = ""


class Library:
    """The loaded library and the pointers every env shares."""

    def __init__(self, path: Path):
        lib = ctypes.CDLL(str(path))
        lib.tidy_abi.restype = lib.tidy_mj_header.restype = lib.tidy_sizes.restype = ctypes.c_int
        if lib.tidy_abi() != ABI:
            raise NativeUnavailable(f"{path} has ABI {lib.tidy_abi()}, expected {ABI}")
        if lib.tidy_mj_header() != mujoco.mj_version():
            raise NativeUnavailable(f"{path} was built for MuJoCo {lib.tidy_mj_header()}, this is "
                                    f"{mujoco.mj_version()}")
        if lib.tidy_sizes() != ctypes.sizeof(Const) * 1000 + ctypes.sizeof(ctypes.c_long):
            raise NativeUnavailable("TidyConst has another layout in C")
        lib.py_hypot2.restype = lib.py_norm3.restype = ctypes.c_double
        lib.py_hypot2.argtypes = [ctypes.c_double] * 2
        lib.py_norm3.argtypes = [ctypes.c_double] * 3
        _check_arithmetic(lib)
        lib.tidy_run.restype = ctypes.c_int
        lib.tidy_run.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_int,
                                                         ctypes.c_void_p]
        lib.tidy_error.restype = ctypes.c_char_p
        self.path, self.lib, self.run = path, lib, lib.tidy_run
        # mj_step of the MuJoCo library Python has loaded (the same handle, not a second copy)
        home = Path(mujoco.__file__).parent
        found = sorted(home.glob("libmujoco.so*")) + sorted(home.glob("libmujoco*.dylib"))
        if not found:
            raise NativeUnavailable(f"libmujoco not found in {home}")
        self.mujoco = ctypes.CDLL(str(found[0]))
        self.step = ctypes.cast(self.mujoco.mj_step, ctypes.c_void_p).value
        # where MuJoCo keeps its error handler: the loop puts its own there while it runs, so a
        # MuJoCo error comes back as a return value instead of ending the process
        try:
            slot = ctypes.c_void_p.in_dll(self.mujoco, "mju_user_error")
        except ValueError:
            raise NativeUnavailable("this MuJoCo has no mju_user_error") from None
        self.error_slot = ctypes.addressof(slot)

    def raise_for(self, code: int):
        """Raise what the Python loop raises where `tidy_run` returned this error code."""
        if code == MJ_ERROR:
            raise mujoco.FatalError(self.lib.tidy_error().decode(errors="replace"))
        raise OverflowError(34, "Numerical result out of range")


def load() -> Library:
    """The library, built and checked (once per process; forked workers inherit it). Raises
    NativeUnavailable with the reason when it cannot be used."""
    global _LIB, _WHY
    if _LIB is None:
        try:
            _LIB = Library(build())
        except NativeUnavailable as err:
            _LIB, _WHY = False, str(err)
        except OSError as err:
            _LIB, _WHY = False, f"{type(err).__name__}: {err}"
    if _LIB is False:
        raise NativeUnavailable(_WHY)
    return _LIB


class Stepper:
    """One env's handle on the C loop: the model's addresses and the shared state arrays."""

    def __init__(self, lib: Library, env):
        m, d = env.model, env.data
        self.lib, self.run, self.step = lib, lib.run, lib.step
        self.model, self.data = m._address, d._address
        self.const = Const()
        self.const_ref = ctypes.addressof(self.const)
        self.const.base_v[:] = [v for robot in env._base_v for v in robot]
        self.const.sensor[:] = [a for robot in env._sensor for a in robot]
        self.const.rz[:] = env._wrist_rz
        self.params = None
        self.state = np.zeros(N_STATE)
        self.ints = np.zeros(N_INT, dtype=ctypes.c_long)
        self.state_ref, self.ints_ref = self.state.ctypes.data, self.ints.ctypes.data
        self.qvel_pre_ref = env._qvel_pre.ctypes.data
        self.set_params(env.params)

    def set_params(self, p) -> None:
        c = self.const
        dt = p.substep
        c.lin_step, c.yaw_step = p.max_accel * dt, p.yaw_accel_cap * dt
        c.gain, c.cap, c.ygain, c.ycap = p.servo_gain, p.push_cap, p.yaw_gain, p.yaw_torque_cap
        c.limit_f, c.limit_m, c.need = p.detach_force, p.detach_moment, p.detach_substeps
        c.rigid = int(p.rigid_servo)
        c.has_yaw_limit = int(p.yaw_limit is not None)
        c.yaw_limit = p.yaw_limit if p.yaw_limit is not None else 0.0
        self.params = p
