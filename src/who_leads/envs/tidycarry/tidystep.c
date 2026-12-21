/* The inner loop of TidyCarryEnv._physics_step in C (native.py builds and loads it).

   Same arithmetic as the Python loop, operation by operation and in the same order, in IEEE
   doubles, so every number is the same to the last bit:
   - x ** 2 in Python is the C library's pow(x, 2.0) (not always x * x): pow() is called here too;
   - math.hypot(x, y) is CPython's own algorithm (Modules/mathmodule.c, vector_norm; the same in
     3.12 and 3.13), not the C library's hypot(): it is copied below (py_hypot2);
   - max(a, min(b, v)) keeps Python's tie rule (the first argument wins a tie).
   Build without -ffast-math, with -ffp-contract=off (no fused multiply-add where Python has a
   multiply and an add) and -fno-builtin-pow (a real pow() call). native.py checks py_hypot2 and
   the squares against Python at load and refuses the library if one bit differs.

   The loop runs substeps until one needs Python: a grip that lets go, a contact (d->ncon > 0), or
   `stop_each` (a contact is open, so Python tracks contacts after every substep). */

#include <float.h>
#include <math.h>
#include <string.h>

#include <mujoco/mujoco.h>

#define TIDY_ABI 1

typedef void (*tidy_step_fn)(const mjModel *, mjData *);

typedef struct {
    double lin_step, yaw_step, gain, cap, ygain, ycap, limit_f, limit_m, yaw_limit;
    long rigid, need, has_yaw_limit;
    long base_v[6]; /* per robot: dof of vx, vy, yaw rate */
    long sensor[4]; /* per robot: sensordata address of the force, of the torque */
    long rz[2];     /* per robot: qpos address of the wrist's vertical hinge */
} TidyConst;

int tidy_abi(void) { return TIDY_ABI; }
int tidy_mj_header(void) { return mjVERSION_HEADER; }
int tidy_sizes(void) { return (int)(sizeof(TidyConst) * 1000 + sizeof(long)); }

/* CPython's math.hypot for two finite arguments (vector_norm with n = 2, dl_mul with fma). */
double py_hypot2(double a, double b)
{
    double vec[2], max, x, h, scale, csum = 1.0, frac1 = 0.0, frac2 = 0.0, z, zz, s, t;
    int max_e, i;

    vec[0] = fabs(a);
    vec[1] = fabs(b);
    max = 0.0;
    if (vec[0] > max) max = vec[0];
    if (vec[1] > max) max = vec[1];
    if (isinf(vec[0]) || isinf(vec[1])) return INFINITY;
    if (isnan(vec[0]) || isnan(vec[1])) return NAN;
    if (max == 0.0) return max;
    frexp(max, &max_e);
    if (max_e < -1023) { /* subnormals: scale up first, as CPython does */
        return DBL_MIN * py_hypot2(vec[0] / DBL_MIN, vec[1] / DBL_MIN);
    }
    scale = ldexp(1.0, -max_e);
    for (i = 0; i < 2; i++) {
        x = vec[i];
        x *= scale;
        z = x * x; /* dl_mul(x, x) */
        zz = fma(x, x, -z);
        s = csum + z; /* dl_fast_sum(csum, z) */
        t = (csum - s) + z;
        csum = s;
        frac1 += zz;
        frac2 += t;
    }
    h = sqrt(csum - 1.0 + (frac1 + frac2));
    z = -h * h; /* dl_mul(-h, h) */
    zz = fma(-h, h, -z);
    s = csum + z;
    t = (csum - s) + z;
    csum = s;
    frac1 += zz;
    frac2 += t;
    x = csum - 1.0 + (frac1 + frac2);
    h += x / (2.0 * h);
    return h / scale;
}

/* Python's math.sqrt(x ** 2 + y ** 2 + z ** 2) */
double py_norm3(double x, double y, double z)
{
    return sqrt(pow(x, 2.0) + pow(y, 2.0) + pow(z, 2.0));
}

static inline double py_clamp(double lo, double hi, double v)
{
    /* max(lo, min(hi, v)) with Python's tie rule */
    double t = v < hi ? v : hi;
    return t > lo ? t : lo;
}

/* st: commands[2][3], targets[2][3], norms[2][2], peak[2][2] (20 doubles).
   ist: above[2][2], reason[2] (6 longs); reason: 0 none, 1 force, 2 moment, 3 arm limit, of the
   last substep run. qvel_pre: m->nv doubles, the velocity before the last substep.
   Returns the number of substeps run (1..n). */
int tidy_run(tidy_step_fn step, const mjModel *m, mjData *d, const TidyConst *k, double *st,
             long *ist, double *qvel_pre, int n, int stop_each)
{
    double *commands = st, *targets = st + 6, *norms = st + 12, *peak = st + 16;
    long *above = ist, *reason = ist + 4;
    double *qvel = d->qvel, *qfrc = d->qfrc_applied, *sd = d->sensordata, *qpos = d->qpos;
    size_t nv_bytes = (size_t)m->nv * sizeof(double);
    int done = 0, i, stop;

    while (done < n) {
        for (i = 0; i < 2; i++) {
            double *cmd = commands + 3 * i, *tgt = targets + 3 * i;
            const long *bv = k->base_v + 3 * i;
            double dx = tgt[0] - cmd[0], dy = tgt[1] - cmd[1], dw = tgt[2] - cmd[2];
            double lin = py_hypot2(dx, dy), f, ex, ey, nn;
            if (k->rigid) {
                f = lin > k->lin_step ? k->lin_step / lin : 1.0;
                if (fabs(dw) * f > k->yaw_step) f = k->yaw_step / fabs(dw);
                cmd[0] += f * dx;
                cmd[1] += f * dy;
                cmd[2] += f * dw;
            } else {
                f = lin > k->lin_step ? k->lin_step / lin : 1.0;
                cmd[0] += f * dx;
                cmd[1] += f * dy;
                cmd[2] += py_clamp(-k->yaw_step, k->yaw_step, dw);
            }
            ex = k->gain * (cmd[0] - qvel[bv[0]]);
            ey = k->gain * (cmd[1] - qvel[bv[1]]);
            nn = py_hypot2(ex, ey);
            if (nn > k->cap) {
                ex = ex * k->cap / nn;
                ey = ey * k->cap / nn;
            }
            qfrc[bv[0]] = ex;
            qfrc[bv[1]] = ey;
            qfrc[bv[2]] = py_clamp(-k->ycap, k->ycap, k->ygain * (cmd[2] - qvel[bv[2]]));
        }
        memcpy(qvel_pre, qvel, nv_bytes);
        step(m, d);
        done++;
        stop = stop_each || d->ncon > 0;
        for (i = 0; i < 2; i++) {
            long af = k->sensor[2 * i], am = k->sensor[2 * i + 1];
            double nf = py_norm3(sd[af], sd[af + 1], sd[af + 2]);
            double nm = py_norm3(sd[am], sd[am + 1], sd[am + 2]);
            norms[2 * i] = nf;
            norms[2 * i + 1] = nm;
            above[2 * i] = nf > k->limit_f ? above[2 * i] + 1 : 0;
            above[2 * i + 1] = nm > k->limit_m ? above[2 * i + 1] + 1 : 0;
            if (nf > peak[2 * i]) peak[2 * i] = nf;
            if (nm > peak[2 * i + 1]) peak[2 * i + 1] = nm;
            reason[i] = above[2 * i] >= k->need ? 1
                        : above[2 * i + 1] >= k->need ? 2
                        : (k->has_yaw_limit && fabs(qpos[k->rz[i]]) > k->yaw_limit) ? 3 : 0;
            if (reason[i]) stop = 1;
        }
        if (stop) break;
    }
    return done;
}
