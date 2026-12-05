#include "kernels.cuh"

namespace crowdsafe {

// Kernel 8/14/15: Crowd density + parallel reduction + statistical aggregation.
// Block-level shared-memory reduction over the per-cell occupancy counts produced by
// the grid build, computing max/sum/non-empty-cell-count per block. The host finishes
// the (tiny) final reduction over the per-block partial results.
__global__ void reduceCellStatsKernel(
    const int* cellCount, int numCells, int* blockMax, long long* blockSum, int* blockNonEmpty) {

    extern __shared__ unsigned char smem[];
    int* sMax = reinterpret_cast<int*>(smem);
    long long* sSum = reinterpret_cast<long long*>(smem + blockDim.x * sizeof(int));
    int* sCnt = reinterpret_cast<int*>(smem + blockDim.x * sizeof(int) + blockDim.x * sizeof(long long));

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int v = (idx < numCells) ? cellCount[idx] : 0;
    sMax[tid] = v;
    sSum[tid] = v;
    sCnt[tid] = (idx < numCells && v > 0) ? 1 : 0;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sMax[tid] = max(sMax[tid], sMax[tid + s]);
            sSum[tid] += sSum[tid + s];
            sCnt[tid] += sCnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blockMax[blockIdx.x] = sMax[0];
        blockSum[blockIdx.x] = sSum[0];
        blockNonEmpty[blockIdx.x] = sCnt[0];
    }
}

// Kernel 9 aggregate: total hazard exposure across all (non-evacuated) agents, used for
// the risk objective's H term. Same shared-memory reduction pattern as above.
__global__ void reduceFloatSumKernel(const float* values, const uint8_t* evacuated, int n,
                                      float* blockSum) {
    extern __shared__ float sVal[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float v = (idx < n && !evacuated[idx]) ? values[idx] : 0.f;
    sVal[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sVal[tid] += sVal[tid + s];
        __syncthreads();
    }
    if (tid == 0) blockSum[blockIdx.x] = sVal[0];
}

} // namespace crowdsafe
