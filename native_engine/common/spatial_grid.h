#pragma once
#include <vector>
#include <cmath>
#include <algorithm>

// Host-side uniform spatial grid built via counting sort (bucket sort by cell index).
// Used identically by the CPU sequential and OpenMP backends so neighbor queries are
// O(1) amortized instead of the naive O(N^2) all-pairs scan the spec explicitly rules out.
// The CUDA backend builds the equivalent structure on-device (see cuda/kernels/grid.cu)
// using the same counting-sort scheme, parallelized.
namespace crowdsafe {

struct SpatialGrid {
    int cols = 1, rows = 1;
    float cellSize = 1.0f;
    std::vector<int> cellStart; // size cols*rows+1 (prefix-summed counts)
    std::vector<int> sortedIdx; // size n, agent indices grouped by cell

    int cellOfPoint(float x, float y) const {
        int cx = std::max(0, std::min(cols - 1, (int)(x / cellSize)));
        int cy = std::max(0, std::min(rows - 1, (int)(y / cellSize)));
        return cy * cols + cx;
    }

    void build(const float* pos_x, const float* pos_y, int n, float width, float height, float cellSz) {
        cellSize = cellSz;
        cols = std::max(1, (int)std::ceil(width / cellSize));
        rows = std::max(1, (int)std::ceil(height / cellSize));
        int numCells = cols * rows;
        std::vector<int> cellOf(n);
        cellStart.assign(numCells + 1, 0);
        for (int i = 0; i < n; ++i) {
            int c = cellOfPoint(pos_x[i], pos_y[i]);
            cellOf[i] = c;
            cellStart[c + 1]++;
        }
        for (int c = 0; c < numCells; ++c) cellStart[c + 1] += cellStart[c];
        sortedIdx.resize(n);
        std::vector<int> cursor(cellStart.begin(), cellStart.end());
        for (int i = 0; i < n; ++i) {
            int c = cellOf[i];
            sortedIdx[cursor[c]++] = i;
        }
    }

    int queryNeighbors(float x, float y, int* out, int maxOut) const {
        int cx = std::max(0, std::min(cols - 1, (int)(x / cellSize)));
        int cy = std::max(0, std::min(rows - 1, (int)(y / cellSize)));
        int count = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = cy + dy;
            if (ny < 0 || ny >= rows) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = cx + dx;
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

    int cellCount(int cellIdx) const { return cellStart[cellIdx + 1] - cellStart[cellIdx]; }
    int numCells() const { return cols * rows; }
};

} // namespace crowdsafe
