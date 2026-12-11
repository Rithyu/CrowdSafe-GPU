#pragma once
#include "geometry.h"
#include "types.h"

#ifdef __CUDACC__
#define CS_HD __host__ __device__ __forceinline__
#else
#define CS_HD inline
#endif

// Helbing-style social-force model. This header is included verbatim by the CPU,
// OpenMP and CUDA backends so the three engines evaluate the *same* per-agent
// physics — the only difference between backends is how the per-agent loop is
// scheduled (serial / omp parallel for / one CUDA thread per agent). This is what
// makes the CPU-vs-OpenMP-vs-CUDA benchmark numbers a fair comparison rather than
// a comparison of different algorithms.
namespace crowdsafe {

struct ForceResult {
    float fx, fy;
    float hazard_exposure_delta;
};

CS_HD ForceResult computeSocialForce(
    int i,
    const float* pos_x, const float* pos_y,
    const float* vel_x, const float* vel_y,
    const float* radius,
    const float* desired_speed,
    const uint8_t* evacuated,
    float goal_x, float goal_y, bool has_goal,
    const int* neighbor_idx, int neighbor_count,
    const Wall* walls, int wall_count,
    const Obstacle* obstacles, int obstacle_count,
    const Hazard* hazards, int hazard_count,
    float dt, float relaxation_time,
    float agent_repulsion_strength, float agent_repulsion_range,
    float wall_repulsion_strength, float wall_repulsion_range,
    float hazard_repulsion_strength, float hazard_falloff_range) {

    float px = pos_x[i], py = pos_y[i];
    float vx = vel_x[i], vy = vel_y[i];
    float ri = radius[i];

    float fx = 0.f, fy = 0.f;

    // 1. Driving force toward goal (desired exit), relaxation toward desired velocity.
    if (has_goal) {
        float dx = goal_x - px, dy = goal_y - py;
        float dist = std::sqrt(dx * dx + dy * dy) + 1e-6f;
        float desiredVx = (dx / dist) * desired_speed[i];
        float desiredVy = (dy / dist) * desired_speed[i];
        fx += (desiredVx - vx) / relaxation_time;
        fy += (desiredVy - vy) / relaxation_time;
    } else {
        fx += (0.f - vx) / relaxation_time;
        fy += (0.f - vy) / relaxation_time;
    }

    // 2. Agent-agent repulsion (exponential decay with combined radii), neighbors only.
    // An evacuated agent has left the venue and must not act as a solid body here:
    // without this check it stays frozen exactly where it last stood — typically
    // right in the exit gap it just passed through, since that is where the
    // evacuation check below triggers — and repels everyone still approaching that
    // same door forever, permanently clogging the one exit everyone needs. This is
    // what caused exit-search results to plateau with most of the crowd stuck a few
    // meters from a door that was never actually blocked by anything real.
    for (int n = 0; n < neighbor_count; ++n) {
        int j = neighbor_idx[n];
        if (j == i || (evacuated && evacuated[j])) continue;
        float dx = px - pos_x[j], dy = py - pos_y[j];
        float dist = std::sqrt(dx * dx + dy * dy);
        float overlap = ri + radius[j] - dist;
        if (dist < 1e-4f) { dx = 0.01f; dy = 0.0f; dist = 0.01f; }
        float mag = agent_repulsion_strength * std::exp(overlap / agent_repulsion_range) / dist;
        // Hard body contact push if physically overlapping.
        if (overlap > 0.f) mag += agent_repulsion_strength * 4.0f * overlap;
        fx += mag * dx / dist;
        fy += mag * dy / dist;
    }

    // 3. Wall repulsion.
    for (int w = 0; w < wall_count; ++w) {
        const Wall& wl = walls[w];
        float cx, cy;
        closestPointOnSegment(wl.x1, wl.y1, wl.x2, wl.y2, px, py, cx, cy);
        float dx = px - cx, dy = py - cy;
        float dist = std::sqrt(dx * dx + dy * dy);
        float overlap = ri - dist;
        if (dist < 1e-4f) { dx = 0.01f; dy = 0.0f; dist = 0.01f; }
        if (dist < wall_repulsion_range * 4.0f) {
            float mag = wall_repulsion_strength * std::exp(overlap / wall_repulsion_range) / dist;
            if (overlap > 0.f) mag += wall_repulsion_strength * 4.0f * overlap;
            fx += mag * dx / dist;
            fy += mag * dy / dist;
        }
    }

    // 4. Obstacle repulsion (treated as circular walls).
    for (int o = 0; o < obstacle_count; ++o) {
        const Obstacle& ob = obstacles[o];
        float dx = px - ob.x, dy = py - ob.y;
        float dist = std::sqrt(dx * dx + dy * dy);
        float overlap = (ri + ob.radius) - dist;
        if (dist < 1e-4f) { dx = 0.01f; dy = 0.0f; dist = 0.01f; }
        if (overlap > -wall_repulsion_range * 4.0f) {
            float mag = wall_repulsion_strength * std::exp(overlap / wall_repulsion_range) / dist;
            if (overlap > 0.f) mag += wall_repulsion_strength * 4.0f * overlap;
            fx += mag * dx / dist;
            fy += mag * dy / dist;
        }
    }

    // 5. Hazard avoidance force + exposure accumulation.
    float exposureDelta = 0.f;
    for (int h = 0; h < hazard_count; ++h) {
        const Hazard& hz = hazards[h];
        if (!hz.active) continue;
        float dx = px - hz.x, dy = py - hz.y;
        float dist = std::sqrt(dx * dx + dy * dy);
        if (dist < 1e-4f) { dx = 0.01f; dy = 0.0f; dist = 0.01f; }
        float effectiveRange = hz.radius + hazard_falloff_range;
        if (dist < effectiveRange) {
            float falloff = 1.0f - clampf((dist - hz.radius) / hazard_falloff_range, 0.f, 1.f);
            float mag = hazard_repulsion_strength * hz.intensity * falloff / dist;
            fx += mag * dx / dist;
            fy += mag * dy / dist;
        }
        if (dist < hz.radius) {
            exposureDelta += hz.intensity * dt;
        }
    }

    ForceResult r{fx, fy, exposureDelta};
    return r;
}

} // namespace crowdsafe

#undef CS_HD
