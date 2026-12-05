#pragma once
#include <cmath>

// CS_HD: compiles as a plain inline function under MSVC/GCC, and as a
// __host__ __device__ function under nvcc, so this header is shared
// byte-for-byte between the CPU/OpenMP backends and the CUDA kernels.
#ifdef __CUDACC__
#define CS_HD __host__ __device__ __forceinline__
#else
#define CS_HD inline
#endif

namespace crowdsafe {

CS_HD float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Closest point on segment (x1,y1)-(x2,y2) to point (px,py); returns via out params.
CS_HD void closestPointOnSegment(float x1, float y1, float x2, float y2,
                                  float px, float py, float& outX, float& outY) {
    float dx = x2 - x1, dy = y2 - y1;
    float len2 = dx * dx + dy * dy;
    float t = 0.f;
    if (len2 > 1e-8f) {
        t = ((px - x1) * dx + (py - y1) * dy) / len2;
        t = clampf(t, 0.f, 1.f);
    }
    outX = x1 + t * dx;
    outY = y1 + t * dy;
}

CS_HD float distPointToSegment(float x1, float y1, float x2, float y2, float px, float py) {
    float cx, cy;
    closestPointOnSegment(x1, y1, x2, y2, px, py, cx, cy);
    float ddx = px - cx, ddy = py - cy;
    return std::sqrt(ddx * ddx + ddy * ddy);
}

// Returns true if segment (p1-p2) crosses segment (p3-p4).
CS_HD bool segmentsIntersect(float x1, float y1, float x2, float y2,
                             float x3, float y3, float x4, float y4) {
    auto cross = [](float ax, float ay, float bx, float by) { return ax * by - ay * bx; };
    float d1x = x2 - x1, d1y = y2 - y1;
    float d2x = x4 - x3, d2y = y4 - y3;
    float denom = cross(d1x, d1y, d2x, d2y);
    if (std::fabs(denom) < 1e-10f) return false;
    float t = cross(x3 - x1, y3 - y1, d2x, d2y) / denom;
    float u = cross(x3 - x1, y3 - y1, d1x, d1y) / denom;
    return t >= 0.f && t <= 1.f && u >= 0.f && u <= 1.f;
}

// xorshift32: fast, deterministic, per-agent PRNG usable identically on host and device.
CS_HD uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

CS_HD float randUnit(uint32_t& state) {
    return (xorshift32(state) & 0x00FFFFFF) / 16777216.0f; // [0,1)
}

} // namespace crowdsafe

#undef CS_HD
