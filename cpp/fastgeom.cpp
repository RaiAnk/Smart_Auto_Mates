// fastgeom.cpp : the two slow geometry tests of the pipeline, in plain C++.
//
// WHY    Without an NVIDIA GPU these tests would run in NumPy, thousands of
//        times slower.  This small library gives every machine a fast path.
// WHAT   contact_faces : which target face does each moved point land on?
//        penetration   : is each moved point deeper than `depth` inside a mesh?
// HOW    Same definitions as the CUDA kernels in fastgeom.py, so the three
//        back ends (GPU, C++, NumPy) can be checked against each other.
// BUILD  python cpp/build.py      (zig c++, MSVC, g++ or clang++, whichever is there)
//
// No dependencies beyond the C++ standard library.  Threads are capped by the
// caller (the thread guard), never taken from the machine's core count.

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct V { double x, y, z; };
inline V sub(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V add(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V mul(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// Closest point of triangle (a, b, c) to p.  Ericson, Real-Time Collision Detection, 5.1.5.
inline V closest(V p, V a, V b, V c) {
    V ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return a;                                   // nearest to vertex a
    V bp = sub(p, b);
    double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return b;                                  // vertex b
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return add(a, mul(ab, d1 / (d1 - d3)));   // edge ab
    V cp = sub(p, c);
    double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return c;                                  // vertex c
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return add(a, mul(ac, d2 / (d2 - d6)));   // edge ac
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
        return add(b, mul(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));       // edge bc
    double den = 1.0 / (va + vb + vc);
    return add(a, add(mul(ab, vb * den), mul(ac, vc * den)));           // inside the face
}

inline V moved(const double* R, const double* t, int k, V p) {         // x -> R_k x + t_k
    const double* r = R + 9 * k; const double* s = t + 3 * k;
    return {r[0] * p.x + r[1] * p.y + r[2] * p.z + s[0],
            r[3] * p.x + r[4] * p.y + r[5] * p.z + s[1],
            r[6] * p.x + r[7] * p.y + r[8] * p.z + s[2]};
}

inline V tri(const double* T, int m, int corner) { const double* q = T + 9 * m + 3 * corner; return {q[0], q[1], q[2]}; }

template <class F> void run(long long total, int threads, F body) {    // split [0, total) over a few threads
    threads = std::max(1, std::min<int>(threads, 16));
    if (threads == 1 || total < 4096) { body(0, total); return; }
    std::vector<std::thread> pool;
    long long step = (total + threads - 1) / threads;
    for (int w = 0; w < threads; ++w) {
        long long a = w * step, b = std::min(total, a + step);
        if (a < b) pool.emplace_back(body, a, b);
    }
    for (auto& th : pool) th.join();
}

}  // namespace

// out[k*N + i] = face id the point lands on, or -1.  A point only matches triangles of its own group.
API int contact_faces(const double* P, const int* pgroup, int N,
                      const double* T, const int* tface, const int* tgroup, int M,
                      const double* R, const double* t, int K, double band, int* out, int threads) {
    run((long long)K * N, threads, [&](long long lo, long long hi) {
        for (long long id = lo; id < hi; ++id) {
            int k = (int)(id / N), i = (int)(id % N);
            V p = moved(R, t, k, {P[3 * i], P[3 * i + 1], P[3 * i + 2]});
            double best = band * band; int face = -1, g = pgroup[i];
            for (int m = 0; m < M; ++m) {
                if (tgroup[m] != g) continue;
                V d = sub(p, closest(p, tri(T, m, 0), tri(T, m, 1), tri(T, m, 2)));
                double d2 = dot(d, d);
                if (d2 <= best) { best = d2; face = tface[m]; }       // NaN (zero-area triangle) never passes
            }
            out[id] = face;
        }
    });
    return 0;
}

// out[k*N + i] = 1 when the point is behind its nearest triangle AND farther than `depth` from the surface.
API int penetration(const double* P, int N, const double* T, int M,
                    const double* R, const double* t, int K, double depth, unsigned char* out, int threads) {
    run((long long)K * N, threads, [&](long long lo, long long hi) {
        for (long long id = lo; id < hi; ++id) {
            int k = (int)(id / N), i = (int)(id % N);
            V p = moved(R, t, k, {P[3 * i], P[3 * i + 1], P[3 * i + 2]});
            double best = 1e300, facing = -1, side = 1;
            for (int m = 0; m < M; ++m) {
                V a = tri(T, m, 0), b = tri(T, m, 1), c = tri(T, m, 2);
                V d = sub(p, closest(p, a, b, c));
                double d2 = dot(d, d);
                if (!(d2 <= best * 1.0001 + 1e-12)) continue;         // farther than the best so far (or NaN)
                V n = cross(sub(b, a), sub(c, a));
                double nn = dot(n, n);
                if (nn <= 0) continue;                                // zero-area triangle
                double s = dot(d, n) / std::sqrt(nn);                 // signed height above the triangle
                double f = std::fabs(s) / std::sqrt(d2 + 1e-30);      // 1 = straight above or below it
                if (d2 < best * 0.9999 - 1e-12 || f > facing) { side = s; facing = f; }  // ties: the squarest triangle wins
                if (d2 < best) best = d2;
            }
            out[id] = (side < 0 && best > depth * depth) ? 1 : 0;
        }
    });
    return 0;
}

API int fastgeom_version() { return 1; }
