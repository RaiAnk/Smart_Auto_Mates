// fastgeom_cuda.cu : the two slow geometry tests on an NVIDIA GPU, as a ready-made library.
//
// WHY    The CuPy engine compiles its kernels on the user's machine, which needs CuPy and the
//        CUDA toolkit installed.  This file is the same two kernels compiled ahead of time, so
//        a machine with only an NVIDIA driver can use its GPU: nothing to install, nothing to compile.
// WHAT   cuda_available      : is there a usable card?
//        contact_faces_cuda  : which target face does each moved point land on?
//        penetration_cuda    : is each moved point deeper than `depth` inside a mesh?
// HOW    Plain host arrays in, plain host arrays out.  The library uploads, launches, downloads.
//        Same definitions as fastgeom.cpp and the kernels in fastgeom.py.
// BUILD  python cpp/build.py --cuda     (needs the CUDA toolkit; the result needs only the driver)

#include <cuda_runtime.h>
#include <initializer_list>
#include <math.h>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct V { float x, y, z; };
__device__ inline V sub(V a, V b) { V r = {a.x - b.x, a.y - b.y, a.z - b.z}; return r; }
__device__ inline V add(V a, V b) { V r = {a.x + b.x, a.y + b.y, a.z + b.z}; return r; }
__device__ inline V mul(V a, float s) { V r = {a.x * s, a.y * s, a.z * s}; return r; }
__device__ inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline V cross(V a, V b) { V r = {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}; return r; }

// Closest point of triangle (a, b, c) to p.  Ericson, Real-Time Collision Detection, 5.1.5.
__device__ inline V closest(V p, V a, V b, V c) {
    V ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) return a;                                    // vertex a
    V bp = sub(p, b); float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) return b;                                     // vertex b
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return add(a, mul(ab, d1 / (d1 - d3)));   // edge ab
    V cq = sub(p, c); float d5 = dot(ab, cq), d6 = dot(ac, cq);
    if (d6 >= 0.f && d5 <= d6) return c;                                     // vertex c
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return add(a, mul(ac, d2 / (d2 - d6)));   // edge ac
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f)
        return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));  // edge bc
    float den = 1.f / (va + vb + vc);
    return add(a, add(mul(ab, vb * den), mul(ac, vc * den)));                // inside the face
}

__device__ inline V moved(const float* R, const float* t, int k, V p) {     // x -> R_k x + t_k
    const float* r = R + 9 * k; const float* s = t + 3 * k;
    V q = {r[0]*p.x + r[1]*p.y + r[2]*p.z + s[0], r[3]*p.x + r[4]*p.y + r[5]*p.z + s[1],
           r[6]*p.x + r[7]*p.y + r[8]*p.z + s[2]};
    return q;
}

// one GPU thread per (pose k, point i)
__global__ void k_contact(const float* P, const int* pgroup, int N, const float* T, const int* tface,
                          const int* tgroup, int M, const float* R, const float* t, int K, float band, int* out) {
    long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)K * N) return;
    int k = (int)(id / N), i = (int)(id % N);
    V p0 = {P[3*i], P[3*i+1], P[3*i+2]}; V p = moved(R, t, k, p0);
    float best = band * band; int face = -1; int g = pgroup[i];
    for (int m = 0; m < M; ++m) {
        if (tgroup[m] != g) continue;                                        // own group only
        const float* q = T + 9 * m;
        V a = {q[0], q[1], q[2]}, b = {q[3], q[4], q[5]}, c = {q[6], q[7], q[8]};
        V d = sub(p, closest(p, a, b, c)); float d2 = dot(d, d);
        if (d2 <= best) { best = d2; face = tface[m]; }                      // NaN never passes
    }
    out[id] = face;
}

__global__ void k_penetration(const float* P, int N, const float* T, int M, const float* R,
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
        if (d2 > best * 1.0001f + 1e-9f) continue;                           // farther than the best so far
        V n = cross(sub(b, a), sub(c, a)); float nn = dot(n, n);
        if (nn <= 0.f) continue;                                             // zero-area triangle
        float s = dot(d, n) / sqrtf(nn);                                     // signed height above the triangle
        float f = fabsf(s) / sqrtf(d2 + 1e-20f);                             // 1 = straight above or below it
        if (d2 < best * 0.9999f - 1e-9f || f > facing) { side = s; facing = f; }   // ties: the squarest wins
        if (d2 < best) best = d2;
    }
    out[id] = (side < 0.f && best > depth * depth) ? 1 : 0;
}

namespace {

// Device memory that frees itself, so an error half-way leaks nothing.
struct Buf {
    void* p = nullptr;
    cudaError_t err = cudaSuccess;
    Buf(const void* host, size_t bytes) {                                    // allocate, and upload when host is given
        err = cudaMalloc(&p, bytes ? bytes : 1);
        if (err == cudaSuccess && host && bytes) err = cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice);
    }
    ~Buf() { if (p) cudaFree(p); }
};

inline int first_error(std::initializer_list<cudaError_t> errs) {
    for (cudaError_t e : errs) if (e != cudaSuccess) return (int)e;
    return 0;
}

}  // namespace

// Number of usable cards (0 = none, or no driver).
API int cuda_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

// out[k*N + i] = face id the point lands on, or -1.  Returns 0, or the CUDA error code.
API int contact_faces_cuda(const float* P, const int* pgroup, int N,
                           const float* T, const int* tface, const int* tgroup, int M,
                           const float* R, const float* t, int K, float band, int* out) {
    size_t total = (size_t)K * N;
    Buf dP(P, 12ull * N), dG(pgroup, 4ull * N), dT(T, 36ull * M), dF(tface, 4ull * M), dC(tgroup, 4ull * M),
        dR(R, 36ull * K), dt(t, 12ull * K), dO(nullptr, 4 * total);
    if (int e = first_error({dP.err, dG.err, dT.err, dF.err, dC.err, dR.err, dt.err, dO.err})) return e;
    k_contact<<<(unsigned)((total + 255) / 256), 256>>>((float*)dP.p, (int*)dG.p, N, (float*)dT.p, (int*)dF.p,
                                                        (int*)dC.p, M, (float*)dR.p, (float*)dt.p, K, band, (int*)dO.p);
    if (int e = first_error({cudaGetLastError(), cudaDeviceSynchronize()})) return e;
    return (int)cudaMemcpy(out, dO.p, 4 * total, cudaMemcpyDeviceToHost);
}

// out[k*N + i] = 1 when the point is deeper than `depth` inside the mesh.  Returns 0, or the CUDA error code.
API int penetration_cuda(const float* P, int N, const float* T, int M,
                         const float* R, const float* t, int K, float depth, unsigned char* out) {
    size_t total = (size_t)K * N;
    Buf dP(P, 12ull * N), dT(T, 36ull * M), dR(R, 36ull * K), dt(t, 12ull * K), dO(nullptr, total);
    if (int e = first_error({dP.err, dT.err, dR.err, dt.err, dO.err})) return e;
    k_penetration<<<(unsigned)((total + 255) / 256), 256>>>((float*)dP.p, N, (float*)dT.p, M, (float*)dR.p,
                                                            (float*)dt.p, K, depth, (unsigned char*)dO.p);
    if (int e = first_error({cudaGetLastError(), cudaDeviceSynchronize()})) return e;
    return (int)cudaMemcpy(out, dO.p, total, cudaMemcpyDeviceToHost);
}
