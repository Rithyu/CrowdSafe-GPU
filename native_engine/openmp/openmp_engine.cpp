#include "openmp_engine.h"
#include "../common/force_model.h"
#include "../common/exit_assignment.h"
#include "../common/collision.h"
#include <chrono>
#include <cmath>
#include <omp.h>

namespace crowdsafe {

static constexpr int MAX_NEIGHBORS = 128;

void OpenMPEngine::setVenue(const Venue& v) {
    venue_ = v;
    exitCapacityAcc_.assign(v.exits.size(), 0.f);
}

void OpenMPEngine::spawnAgents(int n, uint64_t seed) {
    agents_.resize(n);
    nextPosX_.resize(n); nextPosY_.resize(n);
    nextVelX_.resize(n); nextVelY_.resize(n);
    hazardDelta_.resize(n);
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

void OpenMPEngine::loadAgentState(const AgentSoA& initial) {
    agents_ = initial;
    int n = agents_.count;
    nextPosX_.resize(n); nextPosY_.resize(n);
    nextVelX_.resize(n); nextVelY_.resize(n);
    hazardDelta_.resize(n);
    exitCapacityAcc_.assign(venue_.exits.size(), 0.f);
    stepCount_ = 0;
}

void OpenMPEngine::reassignExits() {
    assignNearestExit(agents_, venue_);
}

void OpenMPEngine::step(const SimConfig& cfg) {
    auto t0 = std::chrono::high_resolution_clock::now();

    if (threadCount_ > 0) omp_set_num_threads(threadCount_);

    grid_.build(agents_.pos_x.data(), agents_.pos_y.data(), agents_.count,
                venue_.width, venue_.height, GRID_CELL_SIZE);

    const float* posX = agents_.pos_x.data();
    const float* posY = agents_.pos_y.data();
    const float* velX = agents_.vel_x.data();
    const float* velY = agents_.vel_y.data();
    const float* radius = agents_.radius.data();
    const float* desiredSpeed = agents_.desired_speed.data();
    const uint8_t* evacuatedArr = agents_.evacuated.data();
    const Wall* walls = venue_.walls.data();
    const Obstacle* obstacles = venue_.obstacles.data();
    const Hazard* hazards = venue_.hazards.data();
    int wallCount = (int)venue_.walls.size();
    int obstacleCount = (int)venue_.obstacles.size();
    int hazardCount = (int)venue_.hazards.size();

    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < agents_.count; ++i) {
        if (agents_.evacuated[i]) {
            nextPosX_[i] = posX[i]; nextPosY_[i] = posY[i];
            nextVelX_[i] = 0.f; nextVelY_[i] = 0.f; hazardDelta_[i] = 0.f;
            continue;
        }

        // Agent-local: safe to update in place even inside the parallel loop, since
        // no other thread ever reads agent i's elapsed_time. Incrementing here (not
        // in the serial write-back pass below) matches the Sequential/CUDA engines'
        // ordering exactly: the reaction-delay gate is evaluated against *this* step's
        // elapsed time, not last step's.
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

        int neighborBuf[MAX_NEIGHBORS];
        int ncount = grid_.queryNeighbors(posX[i], posY[i], neighborBuf, MAX_NEIGHBORS);

        ForceResult f = computeSocialForce(
            i, posX, posY, velX, velY, radius, desiredSpeed, evacuatedArr, gx, gy, hasGoal,
            neighborBuf, ncount, walls, wallCount, obstacles, obstacleCount,
            hazards, hazardCount, cfg.dt, cfg.relaxation_time,
            cfg.agent_repulsion_strength, cfg.agent_repulsion_range,
            cfg.wall_repulsion_strength, cfg.wall_repulsion_range,
            cfg.hazard_repulsion_strength, cfg.hazard_falloff_range);

        float vx = velX[i] + f.fx * cfg.dt;
        float vy = velY[i] + f.fy * cfg.dt;
        float speed = std::sqrt(vx * vx + vy * vy);
        float maxSpeed = desiredSpeed[i] * cfg.max_speed_factor;
        if (speed > maxSpeed && speed > 1e-6f) {
            vx *= maxSpeed / speed;
            vy *= maxSpeed / speed;
        }

        float nx = posX[i] + vx * cfg.dt;
        float ny = posY[i] + vy * cfg.dt;

        // No venue-bounds clamp here: see the matching comment in sequential_engine.cpp
        // — the wall segments are the real boundary and have gaps at exits.
        resolveWallObstacleCollisions(nx, ny, radius[i], walls, wallCount, obstacles, obstacleCount);

        nextPosX_[i] = nx; nextPosY_[i] = ny;
        nextVelX_[i] = vx; nextVelY_[i] = vy;
        hazardDelta_[i] = f.hazard_exposure_delta;
    }

    for (int i = 0; i < agents_.count; ++i) {
        if (agents_.evacuated[i]) continue;
        agents_.pos_x[i] = nextPosX_[i];
        agents_.pos_y[i] = nextPosY_[i];
        agents_.vel_x[i] = nextVelX_[i];
        agents_.vel_y[i] = nextVelY_[i];
        agents_.hazard_exposure[i] += hazardDelta_[i];
    }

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

void OpenMPEngine::computeMetrics(const SimConfig& cfg) {
    // See the matching comment in sequential_engine.cpp: evacuated agents must not
    // keep inflating density from wherever they froze (typically right at the exit).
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
