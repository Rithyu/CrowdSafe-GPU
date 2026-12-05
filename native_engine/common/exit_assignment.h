#pragma once
#include "types.h"
#include <limits>
#include <cmath>

// Nearest-feasible-exit assignment shared by CPU and OpenMP backends. This is the
// "Strategy A" baseline (section 13 of the spec). Capacity-aware / congestion-aware /
// hazard-aware / predictive strategies (B-F) are implemented at the optimization layer
// (backend/optimization), which re-runs the engine with different assignment policies;
// this function only guarantees every agent has *some* feasible, unblocked goal to walk
// toward each time assignment runs.
namespace crowdsafe {

inline void assignNearestExit(AgentSoA& a, const Venue& v) {
    for (int i = 0; i < a.count; ++i) {
        if (a.evacuated[i]) continue;
        float best = std::numeric_limits<float>::max();
        int bestExit = -1;
        for (size_t e = 0; e < v.exits.size(); ++e) {
            const ExitGate& ex = v.exits[e];
            if (ex.blocked) continue;
            float mx = (ex.x1 + ex.x2) * 0.5f, my = (ex.y1 + ex.y2) * 0.5f;
            float dx = mx - a.pos_x[i], dy = my - a.pos_y[i];
            float d = dx * dx + dy * dy;
            if (d < best) { best = d; bestExit = (int)e; }
        }
        a.assigned_exit[i] = bestExit;
    }
}

} // namespace crowdsafe
