"""
fastgeom.py : one interface, four engines, for the two slow geometry tests.

    contact_faces(...)  which target face does each moved point land on?
    penetration(...)    is each moved point deeper than `depth` inside a mesh?

WHY FOUR ENGINES
    cuda   cpp/fastgeom_cuda-*.dll through ctypes: the CUDA kernels compiled ahead of time.
           Fastest; needs an NVIDIA card and its driver, nothing else installed.
    gpu    CuPy compiles the same kernels on the spot.  For systems with no ready-made
           CUDA library (Linux), where CuPy and the CUDA toolkit are installed instead.
    cpp    cpp/fastgeom-*.dll/.so/.dylib through ctypes.  Fast on any machine, no GPU needed.
    numpy  Always available.  Slow, but it is the readable reference.
The first that works is used.  Force one with  PIPELINE_ENGINE=cuda|gpu|cpp|numpy.
All four implement the same definition; `self_test()` compares them.
The libraries are shipped ready built; `python cpp/build.py` remakes them.

Long jobs are cut into short launches with a guard check between them, so the
thermal guard gets a look in even during a heavy test.
"""
import ctypes
import os
import platform
import sys

import numpy as np

import guard

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = float(os.environ.get("PIPELINE_BUDGET", 5e7))       # point-triangle tests per launch
WANT = os.environ.get("PIPELINE_ENGINE", "")                 # "" = the fastest that works


def _library(stem):
    """Path of the ready-built library for THIS system and processor (it may not exist)."""
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    cpu = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    ext = {"windows": ".dll", "linux": ".so", "macos": ".dylib"}[system]
    return os.path.join(HERE, "cpp", f"{stem}-{system}-{cpu}{ext}")


_F, _D, _I = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
_B = ctypes.POINTER(ctypes.c_ubyte)

# ---------------------------------------------------------------- engine: cuda
_cuda = None
if WANT in ("", "cuda") and os.path.exists(_library("fastgeom_cuda")):
    try:
        _cuda = ctypes.CDLL(_library("fastgeom_cuda"))       # fails cleanly when there is no NVIDIA driver
        _cuda.contact_faces_cuda.argtypes = [_F, _I, ctypes.c_int, _F, _I, _I, ctypes.c_int, _F, _F, ctypes.c_int,
                                             ctypes.c_float, _I]
        _cuda.penetration_cuda.argtypes = [_F, ctypes.c_int, _F, ctypes.c_int, _F, _F, ctypes.c_int, ctypes.c_float, _B]
        if _cuda.cuda_available() < 1:                       # driver present, but no usable card
            _cuda = None
    except (OSError, AttributeError):
        _cuda = None

# ----------------------------------------------------------------- engine: gpu
cp = None
try:
    if WANT != "gpu" and (WANT or _cuda is not None):         # not asked for, or the ready-made library already works
        raise ImportError("CuPy not needed")
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()                         # raises when there is no usable card
except Exception:
    cp = None

_CUDA_COMMON = r'''
struct V { float x, y, z; };
__device__ inline V sub(V a, V b) { V r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
__device__ inline V add(V a, V b) { V r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
__device__ inline V mul(V a, float s) { V r = {a.x * s, a.y * s, a.z * s}; return r; }
__device__ inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline V cross(V a, V b) { V r = {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}; return r; }
__device__ inline V closest(V p, V a, V b, V c) {             // Ericson 5.1.5
    V ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return a;
    V bp = sub(p, b); float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return add(a, mul(ab, d1 / (d1 - d3)));
    V cq = sub(p, c); float d5 = dot(ab, cq), d6 = dot(ac, cq);
    if (d6 >= 0.f && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return add(a, mul(ac, d2 / (d2 - d6)));
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f)
        return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    float den = 1.f / (va + vb + vc);
    return add(a, add(mul(ab, vb * den), mul(ac, vc * den)));
}
__device__ inline V moved(const float* R, const float* t, int k, V p) {
    const float* r = R + 9 * k; const float* s = t + 3 * k;
    V q = {r[0]*p.x + r[1]*p.y + r[2]*p.z + s[0], r[3]*p.x + r[4]*p.y + r[5]*p.z + s[1],
           r[6]*p.x + r[7]*p.y + r[8]*p.z + s[2]};
    return q;
}
'''
_CUDA_CONTACT = _CUDA_COMMON + r'''
extern "C" __global__ void contact(const float* P, const int* pgroup, int N, const float* T, const int* tface,
        const int* tgroup, int M, const float* R, const float* t, int K, float band, int* out) {
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)K * N) return;
    int k = (int)(id / N), i = (int)(id % N);
    V p0 = {P[3*i], P[3*i+1], P[3*i+2]}; V p = moved(R, t, k, p0);
    float best = band * band; int face = -1; int g = pgroup[i];
    for (int m = 0; m < M; ++m) {
        if (tgroup[m] != g) continue;
        const float* q = T + 9 * m;
        V a = {q[0], q[1], q[2]}, b = {q[3], q[4], q[5]}, c = {q[6], q[7], q[8]};
        V d = sub(p, closest(p, a, b, c)); float d2 = dot(d, d);
        if (d2 <= best) { best = d2; face = tface[m]; }
    }
    out[id] = face;
}'''
_CUDA_PEN = _CUDA_COMMON + r'''
extern "C" __global__ void penetration(const float* P, int N, const float* T, int M, const float* R,
        const float* t, int K, float depth, unsigned char* out) {
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)K * N) return;
    int k = (int)(id / N), i = (int)(id % N);
    V p0 = {P[3*i], P[3*i+1], P[3*i+2]}; V p = moved(R, t, k, p0);
    float best = 3.0e38f, facing = -1.f, side = 1.f;
    for (int m = 0; m < M; ++m) {
        const float* q = T + 9 * m;
        V a = {q[0], q[1], q[2]}, b = {q[3], q[4], q[5]}, c = {q[6], q[7], q[8]};
        V d = sub(p, closest(p, a, b, c)); float d2 = dot(d, d);
        if (d2 > best * 1.0001f + 1e-9f) continue;
        V n = cross(sub(b, a), sub(c, a)); float nn = dot(n, n);
        if (nn <= 0.f) continue;
        float s = dot(d, n) / sqrtf(nn);
        float f = fabsf(s) / sqrtf(d2 + 1e-20f);
        if (d2 < best * 0.9999f - 1e-9f || f > facing) { side = s; facing = f; }
        if (d2 < best) best = d2;
    }
    out[id] = (side < 0.f && best > depth * depth) ? 1 : 0;
}'''
_kernels = {}


def _kernel(name, src):
    if name not in _kernels:
        _kernels[name] = cp.RawKernel(src, name)             # compiled once, cached by CuPy on disk
    return _kernels[name]


# ----------------------------------------------------------------- engine: cpp
_lib = None
if os.path.exists(_library("fastgeom")) and WANT != "numpy":
    try:
        _lib = ctypes.CDLL(_library("fastgeom"))
        _lib.contact_faces.argtypes = [_D, _I, ctypes.c_int, _D, _I, _I, ctypes.c_int, _D, _D, ctypes.c_int,
                                       ctypes.c_double, _I, ctypes.c_int]
        _lib.penetration.argtypes = [_D, ctypes.c_int, _D, ctypes.c_int, _D, _D, ctypes.c_int, ctypes.c_double,
                                     _B, ctypes.c_int]
    except OSError:
        _lib = None

_have = dict(cuda=_cuda is not None, gpu=cp is not None, cpp=_lib is not None, numpy=True)
ENGINE = WANT if _have.get(WANT) else next(e for e in ("cuda", "gpu", "cpp", "numpy") if _have[e])


def _d(a):                                                   # contiguous double array + its C pointer
    a = np.ascontiguousarray(a, dtype=np.float64)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i(a):
    a = np.ascontiguousarray(a, dtype=np.int32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _f(a):                                                   # the GPU works in single precision
    a = np.ascontiguousarray(a, dtype=np.float32)
    return a, a.ctypes.data_as(_F)


def _cuda_ok(code):
    if code:
        raise RuntimeError(f"CUDA error {code} in the GPU library; rerun with PIPELINE_ENGINE=cpp")


# --------------------------------------------------------------- engine: numpy
def closest_np(p, tri):
    """Closest point of each triangle (M,3,3) to each point (N,3) -> (N,M,3).  The reference."""
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    p = p[:, None, :]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cq = p - c
    d5, d6 = (ab * cq).sum(-1), (ac * cq).sum(-1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        den = 1.0 / (va + vb + vc)
        out = a + ab * (vb * den)[..., None] + ac * (vc * den)[..., None]      # inside the face
        e_bc = b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[..., None]
        e_ac = a + ac * (d2 / (d2 - d6))[..., None]
        e_ab = a + ab * (d1 / (d1 - d3))[..., None]
    done = np.zeros(d1.shape, dtype=bool)
    for mask, val in (((d1 <= 0) & (d2 <= 0), a), ((d3 >= 0) & (d4 <= d3), b),            # same order as the C code:
                      ((vc <= 0) & (d1 >= 0) & (d3 <= 0), e_ab), ((d6 >= 0) & (d5 <= d6), c),   # the first region that
                      ((vb <= 0) & (d2 >= 0) & (d6 <= 0), e_ac),                                # applies wins
                      ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), e_bc)):
        m = mask & ~done
        out = np.where(m[..., None], np.broadcast_to(val, out.shape), out)
        done |= m
    return out


def _contact_np(P, pg, T, tf, tg, R, t, band):
    out = np.full((len(R), len(P)), -1, dtype=np.int32)
    for k in range(len(R)):
        p = P @ R[k].T + t[k]
        d = p[:, None, :] - closest_np(p, T)
        d2 = (d * d).sum(-1)
        d2 = np.where(np.isfinite(d2) & (tg[None, :] == pg[:, None]), d2, np.inf)   # own group only
        j = d2.argmin(1)
        out[k] = np.where(d2[np.arange(len(P)), j] <= band * band, tf[j], -1)
    return out


def _pen_np(P, T, R, t, depth, chunk=300):
    out = np.zeros((len(R), len(P)), dtype=bool)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nn = np.linalg.norm(n, axis=1)
    T, n = T[nn > 0], n[nn > 0] / nn[nn > 0][:, None]        # zero-area triangles carry no side
    for k in range(len(R)):
        pk = P @ R[k].T + t[k]
        for s in range(0, len(P), chunk):
            p = pk[s:s + chunk]
            d = p[:, None, :] - closest_np(p, T)
            d2 = (d * d).sum(-1)
            d2 = np.where(np.isfinite(d2), d2, np.inf)
            best = d2.min(1)
            near = d2 <= best[:, None] * 1.0001 + 1e-9       # all the triangles tied for nearest
            h = (d * n[None]).sum(-1)
            facing = np.where(near, np.abs(h) / np.sqrt(d2 + 1e-20), -1.0)
            j = facing.argmax(1)                             # of those, the one facing the point most squarely
            out[k, s:s + chunk] = (h[np.arange(len(p)), j] < 0) & (best > depth * depth)
    return out


# ------------------------------------------------------------------ public API
def _blocks(K, N, M):
    """Cut a K x N x M job into launches of at most BUDGET point-triangle tests."""
    per = max(1, M)
    n_step = N if N * per <= BUDGET else max(1, int(BUDGET // per))
    k_step = max(1, int(BUDGET // (min(N, n_step) * per)))
    return [(k0, min(K, k0 + k_step), n0, min(N, n0 + n_step))
            for n0 in range(0, N, n_step) for k0 in range(0, K, k_step)]


def contact_faces(P, pgroup, T, tface, tgroup, R, t, band, engine=None):
    """(K, N) face id each point lands on, or -1.
    P (N,3) points, pgroup (N,) their group; T (M,3,3) triangles with face id and group; R (K,3,3), t (K,3)."""
    engine = engine or ENGINE
    K, N, M = len(R), len(P), len(T)
    out = np.full((K, N), -1, dtype=np.int32)
    if K == 0 or N == 0 or M == 0:
        return out
    if engine == "numpy":
        return _contact_np(np.asarray(P, float), np.asarray(pgroup), np.asarray(T, float), np.asarray(tface),
                           np.asarray(tgroup), np.asarray(R, float), np.asarray(t, float), band)
    if engine == "gpu":
        f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
        i32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.int32))
        Pg, Gg, Tg, Fg, Cg, Rg, tg_ = f32(P), i32(pgroup), f32(T), i32(tface), i32(tgroup), f32(R), f32(t)
        kern = _kernel("contact", _CUDA_CONTACT)
    for b, (k0, k1, n0, n1) in enumerate(_blocks(K, N, M)):
        if b:
            guard.check("contact test")                      # a breath between launches
        kk, nn = k1 - k0, n1 - n0
        if engine == "gpu":
            part = cp.empty(kk * nn, dtype=cp.int32)
            kern(((kk * nn + 255) // 256,), (256,),
                 (cp.ascontiguousarray(Pg[n0:n1]), cp.ascontiguousarray(Gg[n0:n1]), np.int32(nn), Tg, Fg, Cg,
                  np.int32(M), cp.ascontiguousarray(Rg[k0:k1]), cp.ascontiguousarray(tg_[k0:k1]), np.int32(kk),
                  np.float32(band), part))
            out[k0:k1, n0:n1] = cp.asnumpy(part).reshape(kk, nn)
        elif engine == "cuda":
            (Pa, Pp), (Ga, Gp) = _f(P[n0:n1]), _i(pgroup[n0:n1])
            (Ta, Tp), (Fa, Fp), (Ca, Cp) = _f(T), _i(tface), _i(tgroup)
            (Ra, Rp), (ta, tp) = _f(R[k0:k1]), _f(t[k0:k1])
            res = np.empty(kk * nn, dtype=np.int32)
            _cuda_ok(_cuda.contact_faces_cuda(Pp, Gp, nn, Tp, Fp, Cp, M, Rp, tp, kk, float(band), res.ctypes.data_as(_I)))
            out[k0:k1, n0:n1] = res.reshape(kk, nn)
        else:                                                # cpp
            (Pa, Pp), (Ga, Gp) = _d(P[n0:n1]), _i(pgroup[n0:n1])
            (Ta, Tp), (Fa, Fp), (Ca, Cp) = _d(T), _i(tface), _i(tgroup)
            (Ra, Rp), (ta, tp) = _d(R[k0:k1]), _d(t[k0:k1])
            res = np.empty(kk * nn, dtype=np.int32)
            _lib.contact_faces(Pp, Gp, nn, Tp, Fp, Cp, M, Rp, tp, kk, float(band),
                               res.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), guard.THREADS)
            out[k0:k1, n0:n1] = res.reshape(kk, nn)
    return out


def penetration(P, T, R, t, depth, engine=None):
    """(K, N) bool: point i moved by pose k is deeper than `depth` inside the closed mesh T
    (triangles wound counter-clockwise seen from outside)."""
    engine = engine or ENGINE
    K, N, M = len(R), len(P), len(T)
    out = np.zeros((K, N), dtype=bool)
    if K == 0 or N == 0 or M == 0:
        return out
    if engine == "numpy":
        return _pen_np(np.asarray(P, float), np.asarray(T, float), np.asarray(R, float), np.asarray(t, float), depth)
    if engine == "gpu":
        f32 = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
        Pg, Tg, Rg, tg_ = f32(P), f32(T), f32(R), f32(t)
        kern = _kernel("penetration", _CUDA_PEN)
    for b, (k0, k1, n0, n1) in enumerate(_blocks(K, N, M)):
        if b:
            guard.check("collision test")
        kk, nn = k1 - k0, n1 - n0
        if engine == "gpu":
            part = cp.empty(kk * nn, dtype=cp.uint8)
            kern(((kk * nn + 255) // 256,), (256,),
                 (cp.ascontiguousarray(Pg[n0:n1]), np.int32(nn), Tg, np.int32(M), cp.ascontiguousarray(Rg[k0:k1]),
                  cp.ascontiguousarray(tg_[k0:k1]), np.int32(kk), np.float32(depth), part))
            out[k0:k1, n0:n1] = cp.asnumpy(part).reshape(kk, nn).astype(bool)
        elif engine == "cuda":
            (Pa, Pp), (Ta, Tp) = _f(P[n0:n1]), _f(T)
            (Ra, Rp), (ta, tp) = _f(R[k0:k1]), _f(t[k0:k1])
            res = np.empty(kk * nn, dtype=np.uint8)
            _cuda_ok(_cuda.penetration_cuda(Pp, nn, Tp, M, Rp, tp, kk, float(depth), res.ctypes.data_as(_B)))
            out[k0:k1, n0:n1] = res.reshape(kk, nn).astype(bool)
        else:
            (Pa, Pp), (Ta, Tp) = _d(P[n0:n1]), _d(T)
            (Ra, Rp), (ta, tp) = _d(R[k0:k1]), _d(t[k0:k1])
            res = np.empty(kk * nn, dtype=np.uint8)
            _lib.penetration(Pp, nn, Tp, M, Rp, tp, kk, float(depth),
                             res.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), guard.THREADS)
            out[k0:k1, n0:n1] = res.reshape(kk, nn).astype(bool)
    return out


def self_test():
    """Run every available engine on the same small job and report how they agree and how fast they are."""
    import time
    rng = np.random.default_rng(0)
    # a closed mesh: a box of side 10
    q = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10]], float)
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    T = np.array([[q[i] for i in tri] for tri in f])
    T = np.tile(T, (40, 1, 1))                               # repeat the 12 triangles to make it a real workload
    P = rng.uniform(-3, 13, size=(1500, 3))
    R = np.repeat(np.eye(3)[None], 4, 0)
    t = rng.uniform(-1, 1, size=(4, 3))
    engines = [e for e in ("cuda", "gpu", "cpp", "numpy") if _have[e]]
    ref, rows = None, []
    for e in engines:
        penetration(P[:10], T[:12], R[:1], t[:1], 0.3, engine=e)                      # warm up (kernel compile)
        t0 = time.perf_counter()
        got = penetration(P, T, R, t, 0.3, engine=e)
        dt = time.perf_counter() - t0
        ref = got if ref is None else ref
        rows.append(dict(engine=e, seconds=round(dt, 4), inside=int(got.sum()),
                         disagree_with_first=float((got != ref).mean())))
    x, y, z = (P + t[0]).T
    truth = (np.minimum.reduce([x, y, z, 10 - x, 10 - y, 10 - z]) > 0.3)              # the exact answer for a box
    rows.append(dict(engine="exact box", seconds=0.0, inside=int(truth.sum()),
                     disagree_with_first=float((truth != ref[0]).mean())))
    return rows


if __name__ == "__main__":
    print("engine in use:", ENGINE)
    for row in self_test():
        print(row)
