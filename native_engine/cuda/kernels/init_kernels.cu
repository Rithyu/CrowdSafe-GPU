#include "kernels.cuh"
#include "../../common/geometry.h"

namespace crowdsafe {

// Kernel 1: Agent state initialization. One thread per agent; rejection-samples a
// spawn point outside walls/obstacles using a per-agent xorshift RNG seeded from the
// scenario seed, mirroring the CPU/OpenMP spawn logic exactly (same distributions).
__global__ void initAgentsKernel(
    float* posX, float* posY, float* velX, float* velY,
    float* desiredSpeed, float* radius, float* reactionDelay, float* elapsedTime,
    int* assignedExit, float* hazardExposure, uint8_t* evacuated, uint32_t* rngState,
    const Wall* walls, int wallCount, const Obstacle* obstacles, int obstacleCount,
    float venueW, float venueH, uint64_t seed, int n) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    uint32_t state = (uint32_t)(seed ? seed : 1) + (uint32_t)i * 2654435761u + 1u;
    float x = 0.f, y = 0.f;
    for (int tries = 0; tries < 50; ++tries) {
        x = randUnit(state) * venueW;
        y = randUnit(state) * venueH;
        bool blocked = false;
        for (int o = 0; o < obstacleCount; ++o) {
            float dx = x - obstacles[o].x, dy = y - obstacles[o].y;
            float minD = obstacles[o].radius + 0.3f;
            if (dx * dx + dy * dy < minD * minD) { blocked = true; break; }
        }
        if (!blocked) {
            for (int w = 0; w < wallCount; ++w) {
                if (distPointToSegment(walls[w].x1, walls[w].y1, walls[w].x2, walls[w].y2, x, y) < 0.35f) {
                    blocked = true; break;
                }
            }
        }
        if (!blocked) break;
    }

    posX[i] = x; posY[i] = y;
    velX[i] = 0.f; velY[i] = 0.f;
    desiredSpeed[i] = clampf(1.34f + (randUnit(state) - 0.5f) * 0.6f, 0.6f, 2.2f);
    reactionDelay[i] = randUnit(state) * 2.0f;
    radius[i] = DEFAULT_AGENT_RADIUS * (0.9f + randUnit(state) * 0.2f);
    elapsedTime[i] = 0.f;
    assignedExit[i] = -1;
    hazardExposure[i] = 0.f;
    evacuated[i] = 0;
    rngState[i] = state;
}

// Capacity-aware routing (strategies B-F) lives in the optimization layer and re-runs
// this engine with different goals; this kernel is the "Strategy A" nearest-feasible-
// exit baseline every agent gets by default.
__global__ void assignExitKernel(
    const float* posX, const float* posY, const uint8_t* evacuated,
    int* assignedExit, const ExitGate* exits, int exitCount, int n) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (evacuated[i]) return;

    float best = 3.0e38f;
    int bestIdx = -1;
    for (int e = 0; e < exitCount; ++e) {
        if (exits[e].blocked) continue;
        float mx = (exits[e].x1 + exits[e].x2) * 0.5f;
        float my = (exits[e].y1 + exits[e].y2) * 0.5f;
        float dx = mx - posX[i], dy = my - posY[i];
        float d = dx * dx + dy * dy;
        if (d < best) { best = d; bestIdx = e; }
    }
    assignedExit[i] = bestIdx;
}

} // namespace crowdsafe
