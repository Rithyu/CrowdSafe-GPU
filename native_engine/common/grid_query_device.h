#pragma once

#ifdef __CUDACC__
#define CS_HD __host__ __device__ __forceinline__
#else
#define CS_HD inline
#endif

// Raw-pointer neighbor query over a counting-sort uniform grid (cellStart has
// numCells+1 entries). Logically identical to SpatialGrid::queryNeighbors used by the
// CPU/OpenMP backends; expressed on raw pointers so it compiles as a CUDA __device__
// function as well.
namespace crowdsafe {

CS_HD int queryNeighborsRaw(float x, float y, const int* cellStart, const int* sortedIdx,
                            int cols, int rows, float cellSize, int* out, int maxOut) {
    int cx = (int)(x / cellSize); if (cx < 0) cx = 0; if (cx > cols - 1) cx = cols - 1;
    int cy = (int)(y / cellSize); if (cy < 0) cy = 0; if (cy > rows - 1) cy = rows - 1;
    int count = 0;
    for (int ddy = -1; ddy <= 1; ++ddy) {
        int ny = cy + ddy;
        if (ny < 0 || ny >= rows) continue;
        for (int ddx = -1; ddx <= 1; ++ddx) {
            int nx = cx + ddx;
            if (nx < 0 || nx >= cols) continue;
            int c = ny * cols + nx;
            int start = cellStart[c], end = cellStart[c + 1];
            for (int k = start; k < end; ++k) {
                if (count >= maxOut) return count;
                out[count++] = sortedIdx[k];
            }
        }
    }
    return count;
}

} // namespace crowdsafe

#undef CS_HD
