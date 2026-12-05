#include "cuda_engine.h"
#include "kernels/kernels.cuh"
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <stdexcept>
#include <string>
#include <chrono>
#include <cmath>
#include <vector>
#include <algorithm>

namespace crowdsafe {

static void cudaCheck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}
#define CS_CUDA_CHECK(expr) cudaCheck((expr), #expr)

static inline int gridBlocks(int n, int blockSize) { return (n + blockSize - 1) / blockSize; }

template <typename T>
static void reallocDevice(T*& ptr, int& currentCount, int newCount) {
    if (newCount <= currentCount && ptr != nullptr) return;
    if (ptr) CS_CUDA_CHECK(cudaFree(ptr));
    CS_CUDA_CHECK(cudaMalloc(&ptr, sizeof(T) * (size_t)std::max(newCount, 1)));
    currentCount = newCount;
}

struct CudaEngine::Impl {
    int n = 0, nCapacity = 0;

    float *d_posX = nullptr, *d_posY = nullptr, *d_velX = nullptr, *d_velY = nullptr;
    float *d_desiredSpeed = nullptr, *d_radius = nullptr, *d_reactionDelay = nullptr, *d_elapsedTime = nullptr;
    int *d_assignedExit = nullptr;
    float *d_hazardExposure = nullptr;
    uint8_t *d_evacuated = nullptr;
    uint32_t *d_rngState = nullptr;
    float *d_nextPosX = nullptr, *d_nextPosY = nullptr, *d_nextVelX = nullptr, *d_nextVelY = nullptr;
    int capPosX=0,capPosY=0,capVelX=0,capVelY=0,capSpeed=0,capRadius=0,capReact=0,capElapsed=0,
        capAssign=0,capHazard=0,capEvac=0,capRng=0,capNextPosX=0,capNextPosY=0,capNextVelX=0,capNextVelY=0,
        capCellOf=0, capSortedIdx=0;

    int cols = 1, rows = 1, numCells = 1;
    float cellSize = GRID_CELL_SIZE;
    int *d_cellOf = nullptr, *d_cellCount = nullptr, *d_cellStart = nullptr, *d_cellInsertPos = nullptr, *d_sortedIdx = nullptr;
    int capCellCount = 0, capCellStart = 0, capCellInsertPos = 0;

    Wall* d_walls = nullptr; int wallCount = 0;
    Obstacle* d_obstacles = nullptr; int obstacleCount = 0;
    ExitGate* d_exits = nullptr; int exitCount = 0;
    Hazard* d_hazards = nullptr; int hazardCount = 0;

    int *d_evacCounter = nullptr, *d_allowedThisStep = nullptr, *d_exitDemand = nullptr;
    std::vector<float> exitCapacityAcc;

    float venueW = 40.f, venueH = 30.f;
    Venue venueHost;

    int *d_blockMax = nullptr; long long *d_blockSum = nullptr; int *d_blockNonEmpty = nullptr;
    int reductionBlocksAlloc = 0;

    ~Impl() { freeAll(); }

    void freeAll() {
        auto F = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        F(d_posX); F(d_posY); F(d_velX); F(d_velY);
        F(d_desiredSpeed); F(d_radius); F(d_reactionDelay); F(d_elapsedTime);
        F(d_assignedExit); F(d_hazardExposure); F(d_evacuated); F(d_rngState);
        F(d_nextPosX); F(d_nextPosY); F(d_nextVelX); F(d_nextVelY);
        F(d_cellOf); F(d_cellCount); F(d_cellStart); F(d_cellInsertPos); F(d_sortedIdx);
        F(d_walls); F(d_obstacles); F(d_exits); F(d_hazards);
        F(d_evacCounter); F(d_allowedThisStep); F(d_exitDemand);
        F(d_blockMax); F(d_blockSum); F(d_blockNonEmpty);
    }

    void allocateAgents(int newN) {
        n = newN;
        reallocDevice(d_posX, capPosX, n); reallocDevice(d_posY, capPosY, n);
        reallocDevice(d_velX, capVelX, n); reallocDevice(d_velY, capVelY, n);
        reallocDevice(d_desiredSpeed, capSpeed, n); reallocDevice(d_radius, capRadius, n);
        reallocDevice(d_reactionDelay, capReact, n); reallocDevice(d_elapsedTime, capElapsed, n);
        reallocDevice(d_assignedExit, capAssign, n); reallocDevice(d_hazardExposure, capHazard, n);
        reallocDevice(d_evacuated, capEvac, n); reallocDevice(d_rngState, capRng, n);
        reallocDevice(d_nextPosX, capNextPosX, n); reallocDevice(d_nextPosY, capNextPosY, n);
        reallocDevice(d_nextVelX, capNextVelX, n); reallocDevice(d_nextVelY, capNextVelY, n);
        reallocDevice(d_cellOf, capCellOf, n); reallocDevice(d_sortedIdx, capSortedIdx, n);
    }

    void uploadVenue(const Venue& v) {
        venueHost = v;
        venueW = v.width; venueH = v.height;
        cols = std::max(1, (int)std::ceil(v.width / cellSize));
        rows = std::max(1, (int)std::ceil(v.height / cellSize));
        numCells = cols * rows;
        reallocDevice(d_cellCount, capCellCount, numCells);
        reallocDevice(d_cellStart, capCellStart, numCells + 1);
        reallocDevice(d_cellInsertPos, capCellInsertPos, numCells);

        wallCount = (int)v.walls.size();
        if (d_walls) cudaFree(d_walls);
        CS_CUDA_CHECK(cudaMalloc(&d_walls, sizeof(Wall) * std::max(wallCount, 1)));
        if (wallCount) CS_CUDA_CHECK(cudaMemcpy(d_walls, v.walls.data(), sizeof(Wall) * wallCount, cudaMemcpyHostToDevice));

        obstacleCount = (int)v.obstacles.size();
        if (d_obstacles) cudaFree(d_obstacles);
        CS_CUDA_CHECK(cudaMalloc(&d_obstacles, sizeof(Obstacle) * std::max(obstacleCount, 1)));
        if (obstacleCount) CS_CUDA_CHECK(cudaMemcpy(d_obstacles, v.obstacles.data(), sizeof(Obstacle) * obstacleCount, cudaMemcpyHostToDevice));

        exitCount = (int)v.exits.size();
        if (d_exits) cudaFree(d_exits);
        CS_CUDA_CHECK(cudaMalloc(&d_exits, sizeof(ExitGate) * std::max(exitCount, 1)));
        if (exitCount) CS_CUDA_CHECK(cudaMemcpy(d_exits, v.exits.data(), sizeof(ExitGate) * exitCount, cudaMemcpyHostToDevice));

        hazardCount = (int)v.hazards.size();
        if (d_hazards) cudaFree(d_hazards);
        CS_CUDA_CHECK(cudaMalloc(&d_hazards, sizeof(Hazard) * std::max(hazardCount, 1)));
        if (hazardCount) CS_CUDA_CHECK(cudaMemcpy(d_hazards, v.hazards.data(), sizeof(Hazard) * hazardCount, cudaMemcpyHostToDevice));

        if (d_evacCounter) cudaFree(d_evacCounter);
        if (d_allowedThisStep) cudaFree(d_allowedThisStep);
        if (d_exitDemand) cudaFree(d_exitDemand);
        CS_CUDA_CHECK(cudaMalloc(&d_evacCounter, sizeof(int) * std::max(exitCount, 1)));
        CS_CUDA_CHECK(cudaMalloc(&d_allowedThisStep, sizeof(int) * std::max(exitCount, 1)));
        CS_CUDA_CHECK(cudaMalloc(&d_exitDemand, sizeof(int) * std::max(exitCount, 1)));
        exitCapacityAcc.assign(exitCount, 0.f);
    }

    void pushExitsToDevice() {
        // Hazards/exits may be toggled at runtime (blocked exit, new fire) without a
        // full setVenue() re-upload; re-sync just those small arrays.
        if (exitCount) CS_CUDA_CHECK(cudaMemcpy(d_exits, venueHost.exits.data(), sizeof(ExitGate) * exitCount, cudaMemcpyHostToDevice));
        if (hazardCount) CS_CUDA_CHECK(cudaMemcpy(d_hazards, venueHost.hazards.data(), sizeof(Hazard) * hazardCount, cudaMemcpyHostToDevice));
    }

    void buildGrid() {
        CS_CUDA_CHECK(cudaMemset(d_cellCount, 0, sizeof(int) * numCells));
        int blocks = gridBlocks(n, GPU_BLOCK_SIZE);
        computeCellIndexAndCountKernel<<<blocks, GPU_BLOCK_SIZE>>>(
            d_posX, d_posY, n, cols, rows, cellSize, d_cellOf, d_cellCount);
        CS_CUDA_CHECK(cudaGetLastError());

        thrust::exclusive_scan(thrust::device, thrust::device_ptr<int>(d_cellCount),
                                thrust::device_ptr<int>(d_cellCount + numCells),
                                thrust::device_ptr<int>(d_cellStart));
        setLastKernel<<<1, 1>>>(d_cellStart, numCells, n);

        CS_CUDA_CHECK(cudaMemcpy(d_cellInsertPos, d_cellStart, sizeof(int) * numCells, cudaMemcpyDeviceToDevice));
        scatterAgentsKernel<<<blocks, GPU_BLOCK_SIZE>>>(d_cellOf, n, d_cellInsertPos, d_sortedIdx);
        CS_CUDA_CHECK(cudaGetLastError());
    }
};

CudaEngine::CudaEngine() : impl_(std::make_unique<Impl>()) {}
CudaEngine::~CudaEngine() = default;

bool CudaEngine::cudaAvailable() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

std::string CudaEngine::deviceName() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return "unavailable";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return "unavailable";
    return std::string(prop.name);
}

void CudaEngine::setVenue(const Venue& v) {
    impl_->uploadVenue(v);
    hostCacheDirty_ = true;
}

void CudaEngine::loadAgentState(const AgentSoA& initial) {
    int n = initial.count;
    impl_->allocateAgents(n);
    Impl* im = impl_.get();
    if (n > 0) {
        CS_CUDA_CHECK(cudaMemcpy(im->d_posX, initial.pos_x.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_posY, initial.pos_y.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_velX, initial.vel_x.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_velY, initial.vel_y.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_desiredSpeed, initial.desired_speed.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_radius, initial.radius.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_reactionDelay, initial.reaction_delay.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_elapsedTime, initial.elapsed_time.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_assignedExit, initial.assigned_exit.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_hazardExposure, initial.hazard_exposure.data(), sizeof(float) * n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_evacuated, initial.evacuated.data(), n, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemcpy(im->d_rngState, initial.rng_state.data(), sizeof(uint32_t) * n, cudaMemcpyHostToDevice));
    }
    CS_CUDA_CHECK(cudaDeviceSynchronize());
    stepCount_ = 0;
    metrics_ = StepMetrics{};
    hostCacheDirty_ = true;
}

void CudaEngine::spawnAgents(int n, uint64_t seed) {
    impl_->allocateAgents(n);
    int blocks = gridBlocks(n, GPU_BLOCK_SIZE);
    initAgentsKernel<<<blocks, GPU_BLOCK_SIZE>>>(
        impl_->d_posX, impl_->d_posY, impl_->d_velX, impl_->d_velY,
        impl_->d_desiredSpeed, impl_->d_radius, impl_->d_reactionDelay, impl_->d_elapsedTime,
        impl_->d_assignedExit, impl_->d_hazardExposure, impl_->d_evacuated, impl_->d_rngState,
        impl_->d_walls, impl_->wallCount, impl_->d_obstacles, impl_->obstacleCount,
        impl_->venueW, impl_->venueH, seed, n);
    CS_CUDA_CHECK(cudaGetLastError());
    assignExitKernel<<<blocks, GPU_BLOCK_SIZE>>>(
        impl_->d_posX, impl_->d_posY, impl_->d_evacuated, impl_->d_assignedExit,
        impl_->d_exits, impl_->exitCount, n);
    CS_CUDA_CHECK(cudaGetLastError());
    CS_CUDA_CHECK(cudaDeviceSynchronize());
    stepCount_ = 0;
    metrics_ = StepMetrics{};
    hostCacheDirty_ = true;
}

void CudaEngine::step(const SimConfig& cfg) {
    auto t0 = std::chrono::high_resolution_clock::now();
    Impl* im = impl_.get();
    int n = im->n;
    int blocks = gridBlocks(n, GPU_BLOCK_SIZE);

    im->buildGrid();

    forceIntegrationKernel<<<blocks, GPU_BLOCK_SIZE>>>(
        im->d_posX, im->d_posY, im->d_velX, im->d_velY,
        im->d_radius, im->d_desiredSpeed, im->d_evacuated,
        im->d_assignedExit, im->d_elapsedTime, im->d_reactionDelay,
        im->d_cellStart, im->d_sortedIdx, im->cols, im->rows, im->cellSize,
        im->d_walls, im->wallCount, im->d_obstacles, im->obstacleCount,
        im->d_hazards, im->hazardCount, im->d_exits, im->exitCount,
        cfg, im->venueW, im->venueH, n,
        im->d_nextPosX, im->d_nextPosY, im->d_nextVelX, im->d_nextVelY, im->d_hazardExposure);
    CS_CUDA_CHECK(cudaGetLastError());

    std::swap(im->d_posX, im->d_nextPosX);
    std::swap(im->d_posY, im->d_nextPosY);
    std::swap(im->d_velX, im->d_nextVelX);
    std::swap(im->d_velY, im->d_nextVelY);

    // Capacity-gated exit evacuation: host computes this step's per-exit allowance
    // from the same fractional accumulator used by the CPU/OpenMP engines, then the
    // device kernel enforces it atomically.
    for (size_t e = 0; e < im->exitCapacityAcc.size(); ++e) {
        if (!im->venueHost.exits[e].blocked) im->exitCapacityAcc[e] += im->venueHost.exits[e].capacity * cfg.dt;
    }
    std::vector<int> allowed(im->exitCount);
    for (int e = 0; e < im->exitCount; ++e) allowed[e] = (int)std::floor(im->exitCapacityAcc[e]);
    if (im->exitCount) {
        CS_CUDA_CHECK(cudaMemcpy(im->d_allowedThisStep, allowed.data(), sizeof(int) * im->exitCount, cudaMemcpyHostToDevice));
        CS_CUDA_CHECK(cudaMemset(im->d_evacCounter, 0, sizeof(int) * im->exitCount));
        CS_CUDA_CHECK(cudaMemset(im->d_exitDemand, 0, sizeof(int) * im->exitCount));
    }
    exitEvacuationKernel<<<blocks, GPU_BLOCK_SIZE>>>(
        im->d_posX, im->d_posY, im->d_velX, im->d_velY, im->d_evacuated,
        im->d_assignedExit, im->d_radius, im->d_exits, im->exitCount,
        im->d_allowedThisStep, im->d_evacCounter, n);
    CS_CUDA_CHECK(cudaGetLastError());
    exitDemandKernel<<<blocks, GPU_BLOCK_SIZE>>>(
        im->d_assignedExit, im->d_evacuated, n, im->d_exitDemand, im->exitCount);
    CS_CUDA_CHECK(cudaGetLastError());

    // Subtract what was actually allowed (not what was attempted) from the accumulator.
    if (im->exitCount) {
        std::vector<int> evacCounts(im->exitCount);
        CS_CUDA_CHECK(cudaMemcpy(evacCounts.data(), im->d_evacCounter, sizeof(int) * im->exitCount, cudaMemcpyDeviceToHost));
        for (int e = 0; e < im->exitCount; ++e) {
            int used = std::min(evacCounts[e], allowed[e]);
            im->exitCapacityAcc[e] -= used;
        }
    }

    stepCount_++;
    if (stepCount_ % 25 == 0) {
        assignExitKernel<<<blocks, GPU_BLOCK_SIZE>>>(
            im->d_posX, im->d_posY, im->d_evacuated, im->d_assignedExit,
            im->d_exits, im->exitCount, n);
        CS_CUDA_CHECK(cudaGetLastError());
    }

    // Density reduction (shared-memory block reduction + tiny host finish).
    int reductionBlocks = gridBlocks(im->numCells, GPU_BLOCK_SIZE);
    if (reductionBlocks > im->reductionBlocksAlloc) {
        if (im->d_blockMax) { cudaFree(im->d_blockMax); cudaFree(im->d_blockSum); cudaFree(im->d_blockNonEmpty); }
        CS_CUDA_CHECK(cudaMalloc(&im->d_blockMax, sizeof(int) * reductionBlocks));
        CS_CUDA_CHECK(cudaMalloc(&im->d_blockSum, sizeof(long long) * reductionBlocks));
        CS_CUDA_CHECK(cudaMalloc(&im->d_blockNonEmpty, sizeof(int) * reductionBlocks));
        im->reductionBlocksAlloc = reductionBlocks;
    }
    size_t smemBytes = GPU_BLOCK_SIZE * (sizeof(int) + sizeof(long long) + sizeof(int));
    reduceCellStatsKernel<<<reductionBlocks, GPU_BLOCK_SIZE, smemBytes>>>(
        im->d_cellCount, im->numCells, im->d_blockMax, im->d_blockSum, im->d_blockNonEmpty);
    CS_CUDA_CHECK(cudaGetLastError());

    std::vector<int> blockMax(reductionBlocks);
    std::vector<long long> blockSum(reductionBlocks);
    std::vector<int> blockNonEmpty(reductionBlocks);
    CS_CUDA_CHECK(cudaMemcpy(blockMax.data(), im->d_blockMax, sizeof(int) * reductionBlocks, cudaMemcpyDeviceToHost));
    CS_CUDA_CHECK(cudaMemcpy(blockSum.data(), im->d_blockSum, sizeof(long long) * reductionBlocks, cudaMemcpyDeviceToHost));
    CS_CUDA_CHECK(cudaMemcpy(blockNonEmpty.data(), im->d_blockNonEmpty, sizeof(int) * reductionBlocks, cudaMemcpyDeviceToHost));

    int maxCount = 0; long long sum = 0; int nonEmpty = 0;
    for (int b = 0; b < reductionBlocks; ++b) {
        maxCount = std::max(maxCount, blockMax[b]);
        sum += blockSum[b];
        nonEmpty += blockNonEmpty[b];
    }
    float cellArea = im->cellSize * im->cellSize;
    metrics_.max_cell_density = maxCount / cellArea;
    metrics_.mean_cell_density = nonEmpty > 0 ? (float)sum / nonEmpty / cellArea : 0.f;
    metrics_.sim_time += cfg.dt;

    std::vector<uint8_t> evacHost(n);
    CS_CUDA_CHECK(cudaMemcpy(evacHost.data(), im->d_evacuated, n, cudaMemcpyDeviceToHost));
    int evac = 0;
    for (int i = 0; i < n; ++i) evac += evacHost[i];
    metrics_.evacuated_count = evac;
    metrics_.remaining_count = n - evac;

    hostCacheDirty_ = true;

    CS_CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    lastStepMillis_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

const AgentSoA& CudaEngine::agents() const {
    if (!hostCacheDirty_) return hostCache_;
    Impl* im = impl_.get();
    int n = im->n;
    hostCache_.resize(n);
    if (n > 0) {
        cudaMemcpy(hostCache_.pos_x.data(), im->d_posX, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.pos_y.data(), im->d_posY, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.vel_x.data(), im->d_velX, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.vel_y.data(), im->d_velY, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.radius.data(), im->d_radius, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.desired_speed.data(), im->d_desiredSpeed, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.assigned_exit.data(), im->d_assignedExit, sizeof(int) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.hazard_exposure.data(), im->d_hazardExposure, sizeof(float) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hostCache_.evacuated.data(), im->d_evacuated, n, cudaMemcpyDeviceToHost);
    }
    hostCacheDirty_ = false;
    return hostCache_;
}

} // namespace crowdsafe
