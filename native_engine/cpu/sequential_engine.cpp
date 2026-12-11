#include "sequential_engine.h"
#include "../common/force_model.h"
#include "../common/exit_assignment.h"
#include "../common/collision.h"
#include <chrono>
#include <cmath>
#include <vector>

namespace crowdsafe {

static constexpr int MAX_NEIGHBORS = 128;

void SequentialEngine::setVenue(const Venue& v) {
    venue_ = v;
    exitCapacityAcc_.assign(v.exits.size(), 0.f);
}

void SequentialEngine::spawnAgents(int n, uint64_t seed) {
    agents_.resize(n);
    nextPosX_.resize(n); nextPosY_.resize(n);
    nextVelX_.resize(n); nextVelY_.resize(n);
    uint32_t state = (uint32_t)(seed ? seed : 1);
    for (int i = 0; i < n; ++i) {
        float x, y;
        int tries = 0;
        do {
            x = randUnit(state) * venue_.width;
            y = randUnit(state) * venue_.height;
            tries++;
            bool blocked = false;
            for (const auto& ob : venue_.obstacles) {
                float dx = x - ob.x, dy = y - ob.y;
                if (dx * dx + dy * dy < (ob.radius + 0.3f) * (ob.radius + 0.3f)) { blocked = true; break; }
            }
            if (!blocked)
                for (const auto& w : venue_.walls) {
                    if (distPointToSegment(w.x1, w.y1, w.x2, w.y2, x, y) < 0.35f) { blocked = true; break; }
                }
            if (!blocked) break;
        } while (tries < 50);
        agents_.pos_x[i] = x;
        agents_.pos_y[i] = y;
        agents_.desired_speed[i] = clampf(1.34f + (randUnit(state) - 0.5f) * 0.6f, 0.6f, 2.2f);
        agents_.reaction_delay[i] = randUnit(state) * 2.0f;
        agents_.radius[i] = DEFAULT_AGENT_RADIUS * (0.9f + randUnit(state) * 0.2f);
        agents_.rng_state[i] = state + (uint32_t)i * 2654435761u;
    }
    reassignExits();
}

void SequentialEngine::loadAgentState(const AgentSoA& initial) {
    agents_ = initial;
    int n = agents_.count;
    nextPosX_.resize(n); nextPosY_.resize(n);
    nextVelX_.resize(n); nextVelY_.resize(n);
    exitCapacityAcc_.assign(venue_.exits.size(), 0.f);
    stepCount_ = 0;
}

void SequentialEngine::reassignExits() {
    assignNearestExit(agents_, venue_);
}

void SequentialEngine::step(const SimConfig& cfg) {
    auto t0 = std::chrono::high_resolution_clock::now();

    grid_.build(agents_.pos_x.data(), agents_.pos_y.data(), agents_.count,
                venue_.width, venue_.height, GRID_CELL_SIZE);

    int neighborBuf[MAX_NEIGHBORS];

    // Jacobi-style pass: every agent reads only the previous step's frozen state and
    // writes into next*_ buffers (never agents_.pos_x/vel_x in place). This must match
    // OpenMP's and CUDA's update order exactly, or the three backends are silently
    // running different algorithms rather than different schedules of the same one.
    for (int i = 0; i < agents_.count; ++i) {
        if (agents_.evacuated[i]) {
            nextPosX_[i] = agents_.pos_x[i]; nextPosY_[i] = agents_.pos_y[i];
            nextVelX_[i] = 0.f; nextVelY_[i] = 0.f;
            continue;
        }
        agents_.elapsed_time[i] += cfg.dt;

        bool hasGoal = false;
        float gx = 0.f, gy = 0.f;
        int ex = agents_.assigned_exit[i];
        if (ex >= 0 && ex < (int)venue_.exits.size() && !venue_.exits[ex].blocked &&
            agents_.elapsed_time[i] >= agents_.reaction_delay[i]) {
            const ExitGate& eg = venue_.exits[ex];
            gx = (eg.x1 + eg.x2) * 0.5f;
            gy = (eg.y1 + eg.y2) * 0.5f;
            hasGoal = true;
        }

        int ncount = grid_.queryNeighbors(agents_.pos_x[i], agents_.pos_y[i], neighborBuf, MAX_NEIGHBORS);

        ForceResult f = computeSocialForce(
            i, agents_.pos_x.data(), agents_.pos_y.data(),
            agents_.vel_x.data(), agents_.vel_y.data(), agents_.radius.data(),
            agents_.desired_speed.data(), agents_.evacuated.data(), gx, gy, hasGoal,
            neighborBuf, ncount,
            venue_.walls.data(), (int)venue_.walls.size(),
            venue_.obstacles.data(), (int)venue_.obstacles.size(),
            venue_.hazards.data(), (int)venue_.hazards.size(),
            cfg.dt, cfg.relaxation_time,
            cfg.agent_repulsion_strength, cfg.agent_repulsion_range,
            cfg.wall_repulsion_strength, cfg.wall_repulsion_range,
            cfg.hazard_repulsion_strength, cfg.hazard_falloff_range);

        float vx = agents_.vel_x[i] + f.fx * cfg.dt;
        float vy = agents_.vel_y[i] + f.fy * cfg.dt;
        float speed = std::sqrt(vx * vx + vy * vy);
        float maxSpeed = agents_.desired_speed[i] * cfg.max_speed_factor;
        if (speed > maxSpeed && speed > 1e-6f) {
            vx *= maxSpeed / speed;
            vy *= maxSpeed / speed;
        }
        agents_.hazard_exposure[i] += f.hazard_exposure_delta;

        float nx = agents_.pos_x[i] + vx * cfg.dt;
        float ny = agents_.pos_y[i] + vy * cfg.dt;

        // No venue-bounds clamp here: the wall segments *are* the real boundary, and
        // they legitimately have gaps at exits. Clamping x/y to [0,width]x[0,height]
        // unconditionally would re-penetrate an agent who just validly stepped past
        // the nominal boundary while walking out through an exit gap.
        resolveWallObstacleCollisions(nx, ny, agents_.radius[i],
            venue_.walls.data(), (int)venue_.walls.size(),
            venue_.obstacles.data(), (int)venue_.obstacles.size());

        nextPosX_[i] = nx; nextPosY_[i] = ny;
        nextVelX_[i] = vx; nextVelY_[i] = vy;
    }

    for (int i = 0; i < agents_.count; ++i) {
        if (agents_.evacuated[i]) continue;
        agents_.pos_x[i] = nextPosX_[i];
        agents_.pos_y[i] = nextPosY_[i];
        agents_.vel_x[i] = nextVelX_[i];
        agents_.vel_y[i] = nextVelY_[i];
    }

    // Exit crossing + capacity-limited evacuation (queueing emerges naturally when
    // more agents reach a gate than its per-step capacity allows).
    for (size_t e = 0; e < venue_.exits.size(); ++e) {
        const ExitGate& eg = venue_.exits[e];
        if (eg.blocked) continue;
        exitCapacityAcc_[e] += eg.capacity * cfg.dt;
    }
    for (int i = 0; i < agents_.count; ++i) {
        if (agents_.evacuated[i]) continue;
        int ex = agents_.assigned_exit[i];
        if (ex < 0 || ex >= (int)venue_.exits.size()) continue;
        const ExitGate& eg = venue_.exits[ex];
        if (eg.blocked) continue;
        float d = distPointToSegment(eg.x1, eg.y1, eg.x2, eg.y2, agents_.pos_x[i], agents_.pos_y[i]);
        if (d < agents_.radius[i] + 0.15f && exitCapacityAcc_[ex] >= 1.0f) {
            agents_.evacuated[i] = 1;
            agents_.vel_x[i] = 0.f; agents_.vel_y[i] = 0.f;
            exitCapacityAcc_[ex] -= 1.0f;
        }
    }

    stepCount_++;
    if (stepCount_ % 25 == 0) reassignExits();

    computeMetrics(cfg);

    auto t1 = std::chrono::high_resolution_clock::now();
    lastStepMillis_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void SequentialEngine::computeMetrics(const SimConfig& cfg) {
    // Density counts only agents still in the venue — an evacuated agent has left
    // and must not keep inflating the crowd-density reading from wherever it froze
    // (typically right at the exit it just passed through).
    std::vector<float> activeX, activeY;
    activeX.reserve(agents_.count); activeY.reserve(agents_.count);
    for (int i = 0; i < agents_.count; ++i) {
        if (!agents_.evacuated[i]) { activeX.push_back(agents_.pos_x[i]); activeY.push_back(agents_.pos_y[i]); }
    }
    SpatialGrid densityGrid;
    densityGrid.build(activeX.data(), activeY.data(), (int)activeX.size(),
                       venue_.width, venue_.height, GRID_CELL_SIZE);
    int maxCount = 0;
    long sum = 0;
    int nonEmpty = 0;
    for (int c = 0; c < densityGrid.numCells(); ++c) {
        int cnt = densityGrid.cellCount(c);
        if (cnt > 0) { maxCount = std::max(maxCount, cnt); sum += cnt; nonEmpty++; }
    }
    float cellArea = GRID_CELL_SIZE * GRID_CELL_SIZE;
    metrics_.max_cell_density = maxCount / cellArea;
    metrics_.mean_cell_density = nonEmpty > 0 ? (float)sum / nonEmpty / cellArea : 0.f;
    int evac = 0;
    for (int i = 0; i < agents_.count; ++i) evac += agents_.evacuated[i];
    metrics_.evacuated_count = evac;
    metrics_.remaining_count = agents_.count - evac;
    metrics_.sim_time += cfg.dt;
}

} // namespace crowdsafe
