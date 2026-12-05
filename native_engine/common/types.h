#pragma once
#include <vector>
#include <cstdint>
#include <string>

namespace crowdsafe {

constexpr float DEFAULT_TIME_STEP = 0.08f;        // seconds per sim step (~12.5 Hz)
constexpr float DEFAULT_AGENT_RADIUS = 0.25f;      // meters
constexpr float GRID_CELL_SIZE = 1.0f;             // meters; must be >= max interaction range

struct Wall {
    float x1, y1, x2, y2;
};

struct Obstacle {
    float x, y, radius;
};

struct ExitGate {
    int id;
    float x1, y1, x2, y2;  // door segment
    float capacity;        // agents/sec sustained throughput
    bool blocked;
};

struct Hazard {
    int id;
    float x, y, radius;
    float intensity; // 0..1, scales repulsion force and exposure accumulation
    bool active;
};

// Venue geometry. Walkable area is implicit: anything not blocked by a wall/obstacle
// within [0,width]x[0,height] is considered walkable. Venue is intentionally simple
// (rectangular bounds + line-segment walls) so it stays exactly representable on both
// CPU and GPU without needing a navmesh for the social-force layer; routing (Dijkstra/A*)
// operates on a derived occupancy grid built from this same geometry.
struct Venue {
    std::string id;
    float width = 40.0f;
    float height = 30.0f;
    std::vector<Wall> walls;
    std::vector<Obstacle> obstacles;
    std::vector<ExitGate> exits;
    std::vector<Hazard> hazards;
};

// Structure-of-Arrays agent state. Chosen over AoS because:
//  - CPU: sequential access per field is cache-friendly for the vectorizable inner loops.
//  - CUDA: each field is a separate coalesced global memory array (classic SoA GPU pattern).
// The same layout is shared verbatim by all three backends.
struct AgentSoA {
    int count = 0;
    std::vector<float> pos_x, pos_y;
    std::vector<float> vel_x, vel_y;
    std::vector<float> desired_speed;
    std::vector<float> radius;
    std::vector<float> reaction_delay;   // seconds before agent starts moving
    std::vector<float> elapsed_time;     // seconds since spawn, for reaction-delay gating
    std::vector<int>   assigned_exit;    // index into Venue::exits, or -1 if unassigned
    std::vector<float> hazard_exposure;  // cumulative exposure integral
    std::vector<uint8_t> evacuated;      // 1 once agent exits through an exit segment
    std::vector<uint32_t> rng_state;     // per-agent xorshift state for seeded variability

    void resize(int n) {
        count = n;
        pos_x.resize(n); pos_y.resize(n);
        vel_x.assign(n, 0.f); vel_y.assign(n, 0.f);
        desired_speed.resize(n);
        radius.assign(n, DEFAULT_AGENT_RADIUS);
        reaction_delay.assign(n, 0.f);
        elapsed_time.assign(n, 0.f);
        assigned_exit.assign(n, -1);
        hazard_exposure.assign(n, 0.f);
        evacuated.assign(n, 0);
        rng_state.resize(n);
    }
};

// Social-force model parameters (Helbing-style), shared verbatim by all backends so
// CPU/OpenMP/CUDA results are numerically comparable within floating-point tolerance.
struct SimConfig {
    float dt = DEFAULT_TIME_STEP;
    float relaxation_time = 0.5f;          // tau: time to reach desired velocity
    float agent_repulsion_strength = 2.0e3f;
    float agent_repulsion_range = 0.30f;   // meters, decay length
    float wall_repulsion_strength = 2.0e3f;
    float wall_repulsion_range = 0.20f;
    float hazard_repulsion_strength = 4.0e3f;
    float hazard_falloff_range = 1.5f;
    float max_speed_factor = 1.3f;         // cap vs desired_speed
    uint64_t seed = 42;
};

struct StepMetrics {
    float sim_time = 0.f;
    float max_cell_density = 0.f;   // agents per GRID_CELL_SIZE^2 cell, peak
    float mean_cell_density = 0.f;
    int evacuated_count = 0;
    int remaining_count = 0;
};

enum class EngineKind { Sequential, OpenMP, Cuda };

} // namespace crowdsafe
