#pragma once
#include "types.h"
#include "geometry.h"

#ifdef __CUDACC__
#define CS_HD __host__ __device__ __forceinline__
#else
#define CS_HD inline
#endif

namespace crowdsafe {

// Hard positional correction so an agent can never tunnel through a wall or obstacle,
// regardless of how stiff the repulsion force would need to be at this dt. A single
// pass over the constraint list can leave a small residual violation near a corner
// (resolving wall A can slightly reintroduce a violation of wall B), so this iterates
// a few times — standard position-based-dynamics-style constraint projection. Shared
// verbatim by all three backends so none of them can silently diverge on this logic
// again (see the Gauss-Seidel/Jacobi bug this header was extracted to prevent a repeat of).
constexpr int COLLISION_RESOLVE_ITERATIONS = 3;

CS_HD void resolveWallObstacleCollisions(float& nx, float& ny, float radius,
                                          const Wall* walls, int wallCount,
                                          const Obstacle* obstacles, int obstacleCount) {
    for (int iter = 0; iter < COLLISION_RESOLVE_ITERATIONS; ++iter) {
        for (int w = 0; w < wallCount; ++w) {
            float cx, cy;
            closestPointOnSegment(walls[w].x1, walls[w].y1, walls[w].x2, walls[w].y2, nx, ny, cx, cy);
            float dx = nx - cx, dy = ny - cy;
            float d = std::sqrt(dx * dx + dy * dy);
            if (d < radius && d > 1e-6f) {
                float push = (radius - d) / d;
                nx += dx * push; ny += dy * push;
            }
        }
        for (int o = 0; o < obstacleCount; ++o) {
            float dx = nx - obstacles[o].x, dy = ny - obstacles[o].y;
            float d = std::sqrt(dx * dx + dy * dy);
            float minD = obstacles[o].radius + radius;
            if (d < minD && d > 1e-6f) {
                float push = (minD - d) / d;
                nx += dx * push; ny += dy * push;
            }
        }
    }
}

} // namespace crowdsafe

#undef CS_HD
