#include "kernels.cuh"

namespace crowdsafe {

// Kernel 4: Spatial grid construction, phase 1 — counting-sort histogram.
// Each thread computes its agent's cell index and atomically increments that cell's
// bucket count. This is the classic uniform-grid neighbor-search build used to avoid
// naive O(N^2) all-pairs interaction (kernel 5: neighbour lookup uses the result).
__global__ void computeCellIndexAndCountKernel(
    const float* posX, const float* posY, int n,
    int cols, int rows, float cellSize, int* cellOf, int* cellCount) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int cx = (int)(posX[i] / cellSize); if (cx < 0) cx = 0; if (cx > cols - 1) cx = cols - 1;
    int cy = (int)(posY[i] / cellSize); if (cy < 0) cy = 0; if (cy > rows - 1) cy = rows - 1;
    int c = cy * cols + cx;
    cellOf[i] = c;
    atomicAdd(&cellCount[c], 1);
}

// Phase 2 — scatter: after an exclusive scan turns per-cell counts into start offsets
// (cellInsertPos is initialized to a copy of those offsets by the host), each thread
// atomically claims the next free slot in its cell's bucket and writes its own agent
// index there. Produces sortedIdx, grouped by cell, matching the CPU/OpenMP grid.
__global__ void scatterAgentsKernel(
    const int* cellOf, int n, int* cellInsertPos, int* sortedIdx) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = cellOf[i];
    int slot = atomicAdd(&cellInsertPos[c], 1);
    sortedIdx[slot] = i;
}

__global__ void setLastKernel(int* cellStart, int numCells, int n) {
    if (blockIdx.x == 0 && threadIdx.x == 0) cellStart[numCells] = n;
}

} // namespace crowdsafe
