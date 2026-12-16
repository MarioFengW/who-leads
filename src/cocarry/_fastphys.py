"""Compiled physics sub-steps for `CarryingEnv.step` (speed only: bitwise-identical results).

`CarryingEnv.step` runs 10 MuJoCo sub-steps per 20 ms Step; between them it computes the wrist springs,
the motor servo and the load checks with small numpy operations, which cost several times more than
MuJoCo itself. `kernel` does the same work for all sub-steps of a Step in one numba call, calling
MuJoCo's own C functions (`mj_step`, `mj_step1`, `mju_cross`, `mju_subQuat`) by address. Whenever MuJoCo
reports a contact it stops and hands the rest of that sub-step back to the numpy code in `env.py`
(contacts are rare and need the per-contact bookkeeping there).

Bitwise identity: numpy evaluates the 3x3 matrix-vector products through OpenBLAS (with fused multiply-adds
in a kernel-specific order that depends on the CPU) and the wrench norms through einsum's own SIMD loop.
`_probe()` finds, on this machine and for the array layouts used in env.py, which of 24 summation orders
numpy uses for every output, and the kernel uses those (all other arithmetic is written in numpy's order;
numba compiles without fastmath, so it neither fuses nor reorders). If any output matches no order, if
numba or the MuJoCo library cannot be loaded, or if the environment variable `COCARRY_FAST=0` is set,
`ENGINE` is None and env.py keeps its numpy loop. tests/carry3d/test_bitwise_reference.py checks whole
episodes against a reference recorded with the numpy-only code.
"""

from __future__ import annotations

import ctypes
import glob
import itertools
import os

import numpy as np

ENGINE = None  # set by _init(): an _Engine, or None (numpy path)
DISABLED_REASON = ""

# Status codes returned by the kernel (with k = the sub-step it stopped in).
DONE, DETACH, CONTACT_AT_START, CONTACT_AFTER_STEP, CONTACT_AFTER_STEP1 = 0, 1, 2, 3, 4

# The 24 summation orders of a 3-term dot product a.b: products p_i = a_i * b_i, fma(x, y, z) = x * y + z
# rounded once. Shapes for a permutation (i, j, k): 0: (p_i + p_j) + p_k; 1: fma(a_k, b_k, fma(a_j, b_j,
# p_i)); 2: fma(a_k, b_k, p_i + p_j); 3: fma(a_j, b_j, p_i) + p_k. form = shape * 6 + permutation index.
_PERMS = np.array(list(itertools.permutations(range(3))), np.int64)
N_FORMS = 24
# Rows of the forms table: matrix @ vector, vector @ matrix (3x3 float64), einsum sum of squares.
MV, VM, SQ = 0, 1, 2
# Slots of the int64 address table passed to the kernel.
A_STEP, A_STEP1, A_CROSS, A_SUBQUAT, A_MODEL, A_DATA, A_XFRC, A_XQUAT, A_SCRATCH = range(9)

try:
    from llvmlite import ir
    from numba import njit, types
    from numba.extending import intrinsic

    _NUMBA_ERROR = ""
except ImportError as _error:  # numpy path
    _NUMBA_ERROR = f"numba not importable: {_error}"

if not _NUMBA_ERROR:

    @intrinsic
    def _fma(typingctx, a, b, c):
        """x * y + z with one rounding (LLVM's llvm.fma: the FMA instruction, or exact libm fma)."""
        sig = types.float64(types.float64, types.float64, types.float64)

        def codegen(context, builder, signature, args):
            dbl = ir.DoubleType()
            fn = builder.module.declare_intrinsic("llvm.fma", [dbl], ir.FunctionType(dbl, [dbl, dbl, dbl]))
            return builder.call(fn, args)

        return sig, codegen

    def _call_codegen(nargs):
        def codegen(context, builder, signature, cargs):
            i64 = ir.IntType(64)
            fnty = ir.FunctionType(ir.VoidType(), [i64] * nargs)
            ptr = builder.inttoptr(cargs[0], fnty.as_pointer())
            builder.call(ptr, list(cargs[1:]))
            return context.get_dummy_value()

        return codegen

    @intrinsic
    def _call2(typingctx, fn, a, b):
        """Call the C function `void f(void *, void *)` at address fn (arguments: int64 addresses)."""
        return types.void(types.int64, types.int64, types.int64), _call_codegen(2)

    @intrinsic
    def _call3(typingctx, fn, a, b, c):
        """Call the C function `void f(void *, void *, void *)` at address fn."""
        return types.void(types.int64, types.int64, types.int64, types.int64), _call_codegen(3)


    @njit(cache=True, inline="always")
    def _dot3(a0, a1, a2, b0, b1, b2, form):
        shape, p = form // 6, form % 6
        a = (a0, a1, a2)
        b = (b0, b1, b2)
        i, j, k = _PERMS[p, 0], _PERMS[p, 1], _PERMS[p, 2]
        ai, aj, ak, bi, bj, bk = a[i], a[j], a[k], b[i], b[j], b[k]
        if shape == 0:
            return (ai * bi + aj * bj) + ak * bk
        if shape == 1:
            return _fma(ak, bk, _fma(aj, bj, ai * bi))
        if shape == 2:
            return _fma(ak, bk, ai * bi + aj * bj)
        return _fma(aj, bj, ai * bi) + ak * bk

    @njit(cache=True)
    def _all_forms(a, b):
        """(n, 3) x (n, 3) -> (n, N_FORMS): every summation order of each row's dot product."""
        out = np.empty((a.shape[0], 24))
        for r in range(a.shape[0]):
            for f in range(24):
                out[r, f] = _dot3(a[r, 0], a[r, 1], a[r, 2], b[r, 0], b[r, 1], b[r, 2], f)
        return out

    @njit(cache=True, inline="always")
    def _mv(M, v0, v1, v2, out, forms):
        """out = M @ (v0, v1, v2) in numpy's summation order."""
        for j in range(3):
            out[j] = _dot3(M[j, 0], M[j, 1], M[j, 2], v0, v1, v2, forms[0, j])

    @njit(cache=True, inline="always")
    def _vm(v0, v1, v2, M, out, forms):
        """out = (v0, v1, v2) @ M in numpy's summation order."""
        for j in range(3):
            out[j] = _dot3(v0, v1, v2, M[0, j], M[1, j], M[2, j], forms[1, j])

    @njit(cache=True, inline="always")
    def _maximum(a, b):
        """np.maximum for one pair (NaN propagates)."""
        if np.isnan(a):
            return a
        if np.isnan(b):
            return b
        return a if a >= b else b

    @njit(cache=True, inline="always")
    def _clip(x, lo, hi):
        """np.clip for one value (min(max(x, lo), hi), NaN propagates)."""
        if np.isnan(x):
            return x
        x = x if x >= lo else lo
        return x if x <= hi else hi

    @njit(cache=True, inline="always")
    def _limit_norm_row(x0, x1, limit):
        """One row of env._limit_norm: vector * (limit / np.maximum(norm, limit))."""
        scale = limit / _maximum(np.sqrt(x0 * x0 + x1 * x1), limit)
        return x0 * scale, x1 * scale

    @njit(cache=True)
    def kernel(k, n, ncon, qvel, xpos, xmat, xipos, site_xpos, xfrc, qfrc, idx, commands, effort,
               stiffness, wrench, midpoint, midmoment, load_substeps, load_norms, peak, target, scratch,
               consts, addr, pulse_mover, pulse_force, detach_substeps, forms):
        """Run sub-steps k..n-1 of CarryingEnv.step. Returns (sub-step reached, status, contacts cleared)."""
        bar = idx[2]
        detach_force, detach_moment, slew_lin, slew_yaw = consts[0], consts[1], consts[2], consts[3]
        kx, ky, kz, dx, dy, dz = consts[4], consts[5], consts[6], consts[7], consts[8], consts[9]
        rkx, rky, rkz, rdx, rdy, rdz = consts[10], consts[11], consts[12], consts[13], consts[14], consts[15]
        f_step, f_step1, f_cross, f_subquat = addr[A_STEP], addr[A_STEP1], addr[A_CROSS], addr[A_SUBQUAT]
        m_ptr, d_ptr, xfrc_addr, xquat_addr, s = addr[A_MODEL], addr[A_DATA], addr[A_XFRC], addr[A_XQUAT], \
            addr[A_SCRATCH]
        # scratch slots (3 doubles each, byte offsets s + 24 * slot): 0 t1, 1 t2, 2 t3, 3 t4, 4 omega, 5 a,
        # 6 b, 7 force, 8 rotation error in world axes, 9 moment
        t1, t2, t3, t4 = scratch[0:3], scratch[3:6], scratch[6:9], scratch[9:12]
        omega, a, bb, force = scratch[12:15], scratch[15:18], scratch[18:21], scratch[21:24]
        rew, mm = scratch[24:27], scratch[27:30]
        cleared = False
        while k < n:
            if ncon[0] != 0:
                return k, 2, cleared
            # load debounce: (load_substeps + 1) * (load_norms > (DETACH_FORCE, DETACH_MOMENT))
            for i in range(2):
                load_substeps[i, 0] = (load_substeps[i, 0] + 1) * (load_norms[i, 0] > detach_force)
                load_substeps[i, 1] = (load_substeps[i, 1] + 1) * (load_norms[i, 1] > detach_moment)
            # _apply_wrists
            for c in range(6):
                xfrc[bar, c] = 0.0
            for i in range(2):
                body = idx[i]
                for c in range(3):
                    xfrc[body, c] = wrench[i, c]
                    t1[c] = midpoint[i, c] - xipos[body, c]
                    t2[c] = wrench[i, c]
                _call3(f_cross, xfrc_addr + 8 * (6 * body + 3), s, s + 24)
                for c in range(3):
                    xfrc[body, 3 + c] += midmoment[i, c]
                for c in range(3):
                    xfrc[bar, c] -= wrench[i, c]
                    t1[c] = midpoint[i, c] - xipos[bar, c]
                _call3(f_cross, s + 48, s, s + 24)  # moment arm -> t3
                for c in range(3):
                    xfrc[bar, 3 + c] -= midmoment[i, c] + t3[c]
            if pulse_mover >= 0:
                xfrc[idx[pulse_mover], 1] += pulse_force
            # _apply_servo
            for i in range(2):
                d0 = target[i, 0] - commands[i, 0]
                d1 = target[i, 1] - commands[i, 1]
                d2 = target[i, 2] - commands[i, 2]
                l0, l1 = _limit_norm_row(d0, d1, slew_lin)
                commands[i, 0] += l0
                commands[i, 1] += l1
                commands[i, 2] += _clip(d2, -slew_yaw, slew_yaw)
            for i in range(2):
                e0 = commands[i, 0] - qvel[3 * i]
                e1 = commands[i, 1] - qvel[3 * i + 1]
                e2 = commands[i, 2] - qvel[3 * i + 2]
                st = stiffness[i]
                gain = 200.0 * st
                f0, f1 = _limit_norm_row(e0 * gain, e1 * gain, 65.0 * st)
                effort[i, 0] = f0
                effort[i, 1] = f1
                cap = 6.0 * st
                effort[i, 2] = _clip(e2 * cap, -cap, cap)
            for i in range(2):
                for c in range(3):
                    qfrc[3 * i + c] = effort[i, c]
            _call2(f_step, m_ptr, d_ptr)
            if ncon[0] != 0:
                return k, 3, cleared
            cleared = True  # env._collision() without contacts clears its contact table
            _call2(f_step1, m_ptr, d_ptr)
            if ncon[0] != 0:
                return k, 4, cleared  # _measure_wrists not done yet
            # _measure_wrists
            B = xmat[bar].reshape(3, 3)
            _mv(B, qvel[9], qvel[10], qvel[11], omega, forms)
            for i in range(2):
                body, g, w = idx[i], idx[3 + i], idx[5 + i]
                for c in range(3):
                    midpoint[i, c] = (site_xpos[g, c] + site_xpos[w, c]) * 0.5
                    t1[c] = omega[c]
                    t2[c] = midpoint[i, c] - xpos[bar, c]
                _call3(f_cross, s + 48, s, s + 24)  # site velocity -> t3
                for c in range(3):
                    t3[c] += qvel[6 + c]
                mvx, mvy, mw = qvel[3 * i], qvel[3 * i + 1], qvel[3 * i + 2]
                lev0 = midpoint[i, 0] - site_xpos[g, 0]
                lev1 = midpoint[i, 1] - site_xpos[g, 1]
                t3[0] -= mvx - mw * lev1
                t3[1] -= mvy + mw * lev0
                _vm(site_xpos[w, 0] - site_xpos[g, 0], site_xpos[w, 1] - site_xpos[g, 1],
                    site_xpos[w, 2] - site_xpos[g, 2], B, a, forms)
                _vm(t3[0], t3[1], t3[2], B, bb, forms)
                fl0 = kx * a[0] + dx * bb[0]
                fl1 = ky * a[1] + dy * bb[1]
                fl2 = kz * a[2] + dz * bb[2]
                _mv(B, fl0, fl1, fl2, force, forms)
                for c in range(3):
                    wrench[i, c] = force[c]
                _call3(f_subquat, s + 72, xquat_addr + 32 * bar, xquat_addr + 32 * body)  # -> t4
                _mv(xmat[body].reshape(3, 3), t4[0], t4[1], t4[2], rew, forms)
                _vm(rew[0], rew[1], rew[2], B, a, forms)
                _vm(omega[0], omega[1], omega[2] - mw, B, bb, forms)
                ml0 = rkx * a[0] + rdx * bb[0]
                ml1 = rky * a[1] + rdy * bb[1]
                ml2 = rkz * a[2] + rdz * bb[2]
                _mv(B, ml0, ml1, ml2, mm, forms)
                for c in range(3):
                    midmoment[i, c] = mm[c]
                    t1[c] = midpoint[i, c] - site_xpos[w, c]
                    t2[c] = force[c]
                _call3(f_cross, s + 48, s, s + 24)  # shifted moment -> t3
                for c in range(3):
                    wrench[i, 3 + c] = midmoment[i, c] + t3[c]
            for i in range(2):
                for j in range(2):
                    x0, x1, x2 = wrench[i, 3 * j], wrench[i, 3 * j + 1], wrench[i, 3 * j + 2]
                    load_norms[i, j] = np.sqrt(_dot3(x0, x1, x2, x0, x1, x2, forms[2, 2 * i + j]))
            for i in range(2):
                for j in range(2):
                    peak[i, j] = _maximum(peak[i, j], load_norms[i, j])
            # outcome checks without contacts: no drop and no collision; detach?
            for i in range(2):
                for j in range(2):
                    if load_substeps[i, j] >= detach_substeps:
                        return k, 1, cleared
            k += 1
        return k, 0, cleared


def _mujoco_addresses() -> tuple[int, int, int, int]:
    """Addresses of mj_step, mj_step1, mju_cross, mju_subQuat in the MuJoCo library the bindings use."""
    import mujoco

    paths = sorted(glob.glob(os.path.join(os.path.dirname(mujoco.__file__), "libmujoco.so*")))
    if not paths:
        raise OSError("libmujoco.so not found next to the mujoco package (Linux wheels only)")
    lib = ctypes.CDLL(paths[0])  # already loaded by the bindings: dlopen returns the same instance
    return tuple(ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
                 for name in ("mj_step", "mj_step1", "mju_cross", "mju_subQuat"))


def _ncon_offset() -> int:
    """Byte offset of mjData.ncon, found empirically: the int32 that tracks d.ncon over scenes with 3, 1, 4,
    0, 2 contacts (separate islands) and 5 (one island), searched only inside the struct (before its own qpos pointer field)."""
    import mujoco

    n = 8
    bodies = "".join(f'<body><freejoint/><geom type="sphere" size="0.1"/></body>' for _ in range(n))
    m = mujoco.MjModel.from_xml_string(f'<mujoco><option gravity="0 0 0"/><worldbody>{bodies}</worldbody>'
                                       f"</mujoco>")
    d = mujoco.MjData(m)
    qpos_ptr, base = d.qpos.ctypes.data, d._address
    bound, chunk = None, 256
    for off in range(0, 1 << 22, chunk):
        words = np.frombuffer(ctypes.string_at(base + off, chunk), np.uint64)
        hit = np.flatnonzero(words == qpos_ptr)
        if hit.size:
            bound = off + 8 * int(hit[0])
            break
    if bound is None:
        raise RuntimeError("mjData qpos pointer not found")
    candidates, seen = None, []
    for pairs in (3, 1, 4, 0, 2, -5):
        for i in range(n):  # sphere i at x = 2 i; pair p = spheres (2p, 2p + 1) overlap if p < pairs
            x = 2.0 * i - (1.85 if i % 2 and i // 2 < pairs else 0.0)
            if pairs < 0:  # one chain of 6 touching spheres: 5 contacts in a single island
                x = 0.15 * i if i < 6 else 2.0 * i
            d.qpos[7 * i: 7 * i + 7] = (x, 0, 0, 1, 0, 0, 0)
        mujoco.mj_forward(m, d)
        seen.append(d.ncon)
        ints = np.frombuffer(ctypes.string_at(base, bound), np.int32)
        match = set(np.flatnonzero(ints == d.ncon).tolist())
        candidates = match if candidates is None else candidates & match
    if seen != [3, 1, 4, 0, 2, 5] or len(candidates) != 1:
        raise RuntimeError(f"mjData.ncon offset not found (contacts {seen}, candidates {candidates})")
    return 4 * candidates.pop()


class _Engine:
    def __init__(self):
        self.ncon_offset = _ncon_offset()
        self.functions = _mujoco_addresses()
        self.forms = _probe()

    def ncon_view(self, data) -> np.ndarray:
        view = np.ctypeslib.as_array((ctypes.c_int32 * 1).from_address(data._address + self.ncon_offset))
        if int(view[0]) != data.ncon:
            raise RuntimeError("mjData.ncon view mismatch")
        return view


def _match(a, b, out) -> int:
    cand = _all_forms(np.ascontiguousarray(a), np.ascontiguousarray(b))
    ok = np.flatnonzero((cand == out[:, None]).all(axis=0))
    return int(ok[0]) if ok.size else -1


def _probe(samples: int = 4000) -> np.ndarray:
    """numpy's summation order for every output of every call-site type (see the module docstring)."""
    rng = np.random.default_rng(20261217)
    forms = np.zeros((3, 4), np.int64)

    def scaled(size):
        return rng.normal(size=size) * 10.0 ** rng.integers(-3, 4, size)

    # layouts as in env.py: matrices are rows of an (nbody, 9) xmat array; vectors are fresh arrays or
    # MjData slices (qvel[9:12]); einsum runs on a fresh (2, 6) wrench array reshaped to (2, 2, 3).
    xmat, vbuf = scaled((samples, 9)), scaled((samples, 7))
    mv_a, mv_b, mv_out, vm_a, vm_b, vm_out = [], [], [], [], [], []
    for s in range(samples):
        M = xmat[s].reshape(3, 3)
        off = s % 5
        v = vbuf[s, off:off + 3] if s % 2 else vbuf[s, off:off + 3].copy()
        mv_out.append(M @ v)
        mv_a.append(M)
        mv_b.append(np.broadcast_to(v, (3, 3)))
        vm_out.append(v @ M)
        vm_a.append(np.broadcast_to(v, (3, 3)))
        vm_b.append(M.T)
    for site, a, b, out in ((MV, mv_a, mv_b, mv_out), (VM, vm_a, vm_b, vm_out)):
        a, b, out = np.asarray(a), np.asarray(b), np.asarray(out)  # (sample, output, term)
        for j in range(3):
            forms[site, j] = _match(a[:, j], b[:, j], out[:, j])
    w = scaled((samples, 2, 6))
    sq = np.stack([np.einsum("ijk,ijk->ij", x.reshape(2, 2, 3), x.reshape(2, 2, 3)) for x in w])
    terms = w.reshape(samples, 2, 2, 3)
    for j in range(4):
        i0, i1 = divmod(j, 2)
        forms[SQ, j] = _match(terms[:, i0, i1], terms[:, i0, i1], sq[:, i0, i1])
    if (forms[:2, :3] < 0).any() or (forms[SQ] < 0).any():
        raise RuntimeError(f"numpy summation order not recognized: {forms.tolist()}")
    return forms


def _init():
    global ENGINE, DISABLED_REASON
    if os.environ.get("COCARRY_FAST", "1") == "0":
        DISABLED_REASON = "COCARRY_FAST=0"
        return
    if _NUMBA_ERROR:
        DISABLED_REASON = _NUMBA_ERROR
        return
    try:
        ENGINE = _Engine()
    except Exception as error:  # unknown BLAS order, no MuJoCo library, ...: numpy path
        ENGINE, DISABLED_REASON = None, f"{type(error).__name__}: {error}"


_init()
