#include "kernels.cuh"
#include "../../common/force_model.h"
#include "../../common/grid_query_device.h"
#include "../../common/collision.h"

namespace crowdsafe {

// Kernels 2, 3, 5, 6, 7, 9 fused into one pass: neighbour lookup, pedestrian
// interaction (social force), collision avoidance (wall/obstacle positional
// correction), velocity update and position update, plus per-agent hazard exposure
// accumulation. One thread per agent. Writes into separate "next" buffers (double
// buffering) so every thread reads a fully-formed previous state with no race.
__global__ void forceIntegrationKernel(
    const float* posX, const float* posY, const float* velX, const float* velY,
    const float* radius, const float* desiredSpeed, const uint8_t* evacuated,
    const int* assignedExit, float* elapsedTime, const float* reactionDelay,
    const int* cellStart, const int* sortedIdx, int cols, int rows, float cellSize,
    const Wall* walls, int wallCount, const Obstacle* obstacles, int obstacleCount,
    const Hazard* hazards, int hazardCount, const ExitGate* exits, int exitCount,
    SimConfig cfg, float venueW, float venueH, int n,
    float* outPosX, float* outPosY, float* outVelX, float* outVelY, float* hazardExposure) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    if (evacuated[i]) {
        outPosX[i] = posX[i]; outPosY[i] = posY[i];
        outVelX[i] = 0.f; outVelY[i] = 0.f;
        return;
    }
    elapsedTime[i] += cfg.dt;

    bool hasGoal = false;
    float gx = 0.f, gy = 0.f;
    int ex = assignedExit[i];
    if (ex >= 0 && ex < exitCount && !exits[ex].blocked && elapsedTime[i] >= reactionDelay[i]) {
        gx = (exits[ex].x1 + exits[ex].x2) * 0.5f;
        gy = (exits[ex].y1 + exits[ex].y2) * 0.5f;
        hasGoal = true;
    }

    int neighborBuf[GPU_MAX_NEIGHBORS];
    int ncount = queryNeighborsRaw(posX[i], posY[i], cellStart, sortedIdx, cols, rows, cellSize,
                                    neighborBuf, GPU_MAX_NEIGHBORS);

    ForceResult f = computeSocialForce(
        i, posX, posY, velX, velY, radius, desiredSpeed, evacuated, gx, gy, hasGoal,
        neighborBuf, ncount, walls, wallCount, obstacles, obstacleCount,
        hazards, hazardCount, cfg.dt, cfg.relaxation_time,
        cfg.agent_repulsion_strength, cfg.agent_repulsion_range,
        cfg.wall_repulsion_strength, cfg.wall_repulsion_range,
        cfg.hazard_repulsion_strength, cfg.hazard_falloff_range);

    float vx = velX[i] + f.fx * cfg.dt;
    float vy = velY[i] + f.fy * cfg.dt;
    float speed = sqrtf(vx * vx + vy * vy);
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

    outPosX[i] = nx; outPosY[i] = ny;
    outVelX[i] = vx; outVelY[i] = vy;
    hazardExposure[i] += f.hazard_exposure_delta;
}

} // namespace crowdsafe
