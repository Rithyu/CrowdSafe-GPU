#include "kernels.cuh"
#include "../../common/geometry.h"

namespace crowdsafe {

// Kernel 10: Exit demand aggregation. Counts how many still-active agents are
// currently routed toward each exit, via atomicAdd into a per-exit counter. Read by
// the capacity-aware (strategy C) and predictive (strategy F) optimizers.
__global__ void exitDemandKernel(
    const int* assignedExit, const uint8_t* evacuated, int n,
    int* exitDemandCounts, int exitCount) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (evacuated[i]) return;
    int ex = assignedExit[i];
    if (ex >= 0 && ex < exitCount) atomicAdd(&exitDemandCounts[ex], 1);
}

// Capacity-gated evacuation: an agent close enough to its assigned exit gate attempts
// to cross it; atomicAdd hands out a strictly ordered ticket per exit, and only the
// tickets below this step's capacity allowance (computed on the host from the per-exit
// throughput accumulator, mirroring the CPU/OpenMP engines) actually evacuate. This is
// what makes exit capacity a hard constraint rather than a cosmetic slowdown.
__global__ void exitEvacuationKernel(
    float* posX, float* posY, float* velX, float* velY, uint8_t* evacuated,
    const int* assignedExit, const float* radius, const ExitGate* exits, int exitCount,
    const int* allowedThisStep, int* evacCounter, int n) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (evacuated[i]) return;
    int ex = assignedExit[i];
    if (ex < 0 || ex >= exitCount) return;
    ExitGate eg = exits[ex];
    if (eg.blocked) return;

    float d = distPointToSegment(eg.x1, eg.y1, eg.x2, eg.y2, posX[i], posY[i]);
    if (d < radius[i] + 0.15f) {
        int slot = atomicAdd(&evacCounter[ex], 1);
        if (slot < allowedThisStep[ex]) {
            evacuated[i] = 1;
            velX[i] = 0.f; velY[i] = 0.f;
        }
    }
}

} // namespace crowdsafe
