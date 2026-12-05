#pragma once
#include "../../common/types.h"
#include <cstdint>

// Prototypes for all native CUDA kernels. Definitions live in the .cu files next to
// this header; CUDA_SEPARABLE_COMPILATION is enabled in CMakeLists.txt so these can be
// declared here, defined in one .cu and launched from cuda_engine.cu in another.
namespace crowdsafe {

constexpr int GPU_MAX_NEIGHBORS = 128;
constexpr int GPU_BLOCK_SIZE = 256;

// --- init_kernels.cu ---
__global__ void initAgentsKernel(
    float* posX, float* posY, float* velX, float* velY,
    float* desiredSpeed, float* radius, float* reactionDelay, float* elapsedTime,
    int* assignedExit, float* hazardExposure, uint8_t* evacuated, uint32_t* rngState,
    const Wall* walls, int wallCount, const Obstacle* obstacles, int obstacleCount,
    float venueW, float venueH, uint64_t seed, int n);

__global__ void assignExitKernel(
    const float* posX, const float* posY, const uint8_t* evacuated,
    int* assignedExit, const ExitGate* exits, int exitCount, int n);

// --- grid_kernels.cu ---
__global__ void computeCellIndexAndCountKernel(
    const float* posX, const float* posY, int n,
    int cols, int rows, float cellSize, int* cellOf, int* cellCount);

__global__ void scatterAgentsKernel(
    const int* cellOf, int n, int* cellInsertPos, int* sortedIdx);

__global__ void setLastKernel(int* cellStart, int numCells, int n);

// --- force_kernels.cu ---
__global__ void forceIntegrationKernel(
    const float* posX, const float* posY, const float* velX, const float* velY,
    const float* radius, const float* desiredSpeed, const uint8_t* evacuated,
    const int* assignedExit, float* elapsedTime, const float* reactionDelay,
    const int* cellStart, const int* sortedIdx, int cols, int rows, float cellSize,
    const Wall* walls, int wallCount, const Obstacle* obstacles, int obstacleCount,
    const Hazard* hazards, int hazardCount, const ExitGate* exits, int exitCount,
    SimConfig cfg, float venueW, float venueH, int n,
    float* outPosX, float* outPosY, float* outVelX, float* outVelY, float* hazardExposure);

// --- exit_kernels.cu ---
__global__ void exitDemandKernel(
    const int* assignedExit, const uint8_t* evacuated, int n,
    int* exitDemandCounts, int exitCount);

__global__ void exitEvacuationKernel(
    float* posX, float* posY, float* velX, float* velY, uint8_t* evacuated,
    const int* assignedExit, const float* radius, const ExitGate* exits, int exitCount,
    const int* allowedThisStep, int* evacCounter, int n);

// --- density_kernels.cu ---
__global__ void reduceCellStatsKernel(
    const int* cellCount, int numCells, int* blockMax, long long* blockSum, int* blockNonEmpty);

__global__ void reduceFloatSumKernel(const float* values, const uint8_t* evacuated, int n,
                                      float* blockSum);

} // namespace crowdsafe
