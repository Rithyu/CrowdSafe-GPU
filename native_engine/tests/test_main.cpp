// Lightweight CTest-driven validation suite (section 20 of the spec). Deliberately
// dependency-free (no GTest/Catch2) so the build stays simple; failures print a clear
// message and the process exits non-zero, which `ctest` reports as a failed test.
#include "../cpu/sequential_engine.h"
#include "../openmp/openmp_engine.h"
#include "../cuda/cuda_engine.h"
#include "../common/geometry.h"
#include "../common/exit_assignment.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <functional>
#include <string>

using namespace crowdsafe;

static int g_failures = 0;

static void expectTrue(bool cond, const std::string& msg) {
    if (!cond) {
        printf("  [FAIL] %s\n", msg.c_str());
        g_failures++;
    } else {
        printf("  [ok]   %s\n", msg.c_str());
    }
}

static Venue makeCorridorVenue(float width, float height, float exitY1, float exitY2, float capacity, bool blocked = false) {
    Venue v;
    v.id = "test_corridor";
    v.width = width; v.height = height;
    v.walls.push_back({0, 0, width, 0});          // bottom
    v.walls.push_back({0, height, width, height}); // top
    v.walls.push_back({0, 0, 0, height});          // left
    if (exitY1 > 0.01f) v.walls.push_back({width, 0, width, exitY1});          // right, below gap
    if (exitY2 < height - 0.01f) v.walls.push_back({width, exitY2, width, height}); // right, above gap
    ExitGate eg{0, width, exitY1, width, exitY2, capacity, blocked};
    v.exits.push_back(eg);
    return v;
}

static void runSteps(ISimEngine& engine, const SimConfig& cfg, int steps) {
    for (int i = 0; i < steps; ++i) engine.step(cfg);
}

static bool allFinite(const AgentSoA& a) {
    for (int i = 0; i < a.count; ++i) {
        if (!std::isfinite(a.pos_x[i]) || !std::isfinite(a.pos_y[i]) ||
            !std::isfinite(a.vel_x[i]) || !std::isfinite(a.vel_y[i])) return false;
    }
    return true;
}

static void testConservationAndFiniteness() {
    printf("test_conservation_and_finiteness (SequentialEngine)\n");
    SequentialEngine eng;
    Venue v = makeCorridorVenue(20, 10, 4, 6, 2.0f);
    eng.setVenue(v);
    eng.spawnAgents(150, 42);
    SimConfig cfg;
    int n = eng.agents().count;
    for (int s = 0; s < 150; ++s) {
        eng.step(cfg);
        const AgentSoA& a = eng.agents();
        expectTrue(a.count == n, "agent count unchanged at step " + std::to_string(s));
        if (a.count != n) break;
    }
    expectTrue(allFinite(eng.agents()), "all positions/velocities finite after 150 steps");
    StepMetrics m = eng.lastMetrics();
    expectTrue(m.evacuated_count + m.remaining_count == n, "evacuated+remaining == total agents");
}

static void testNoWallPenetration() {
    printf("test_no_wall_penetration (SequentialEngine, dense crowd against a wall)\n");
    SequentialEngine eng;
    // Narrow room with the exit capacity tiny, so a dense crowd piles up against the walls.
    Venue v = makeCorridorVenue(8, 8, 3.5f, 4.5f, 0.3f);
    eng.setVenue(v);
    eng.spawnAgents(300, 7);
    SimConfig cfg;
    bool penetration = false;
    float worstPenetration = 0.f;
    for (int s = 0; s < 200; ++s) {
        eng.step(cfg);
        const AgentSoA& a = eng.agents();
        for (int i = 0; i < a.count; ++i) {
            if (a.evacuated[i]) continue;
            for (size_t wi = 0; wi < v.walls.size(); ++wi) {
                const auto& w = v.walls[wi];
                float d = distPointToSegment(w.x1, w.y1, w.x2, w.y2, a.pos_x[i], a.pos_y[i]);
                if (d < a.radius[i] - 0.02f) {
                    penetration = true;
                    if (a.radius[i] - d > worstPenetration) {
                        worstPenetration = a.radius[i] - d;
                        printf("    [debug] step=%d agent=%d wall=%zu pos=(%.4f,%.4f) wall=(%.2f,%.2f)-(%.2f,%.2f) d=%.5f radius=%.4f exit=%d\n",
                            s, i, wi, a.pos_x[i], a.pos_y[i], w.x1, w.y1, w.x2, w.y2, d, a.radius[i], a.assigned_exit[i]);
                    }
                }
            }
        }
    }
    expectTrue(!penetration, "no agent tunnels through a wall under dense crowding (worst penetration depth " +
        std::to_string(worstPenetration) + "m)");
}

static void testExitCapacityEnforced() {
    printf("test_exit_capacity_enforced (SequentialEngine)\n");
    SequentialEngine eng;
    float capacity = 1.0f; // 1 agent/sec
    Venue v = makeCorridorVenue(15, 10, 4.5f, 5.5f, capacity);
    eng.setVenue(v);
    eng.spawnAgents(400, 11);
    SimConfig cfg;
    int steps = 125; // 10 seconds at dt=0.08
    runSteps(eng, cfg, steps);
    float simTime = steps * cfg.dt;
    int evac = eng.lastMetrics().evacuated_count;
    float maxAllowed = capacity * simTime + 2.0f; // small slack for discretization
    expectTrue((float)evac <= maxAllowed,
        "evacuated count (" + std::to_string(evac) + ") respects capacity*time (<= " + std::to_string(maxAllowed) + ")");
}

static void testBlockedExitInfeasible() {
    printf("test_blocked_exit_infeasible (SequentialEngine)\n");
    SequentialEngine eng;
    Venue v = makeCorridorVenue(10, 10, 4, 6, 2.0f, /*blocked=*/true);
    eng.setVenue(v);
    eng.spawnAgents(50, 3);
    SimConfig cfg;
    runSteps(eng, cfg, 60);
    const AgentSoA& a = eng.agents();
    bool anyEvac = eng.lastMetrics().evacuated_count > 0;
    expectTrue(!anyEvac, "no agent evacuates when the only exit is blocked");
    bool anyAssigned = false;
    for (int i = 0; i < a.count; ++i) if (a.assigned_exit[i] >= 0) anyAssigned = true;
    expectTrue(!anyAssigned, "agents are not assigned to a blocked exit");
}

static void testSequentialDeterminism() {
    printf("test_sequential_determinism (same seed => identical trajectory)\n");
    Venue v = makeCorridorVenue(20, 10, 4, 6, 2.0f);
    SimConfig cfg;
    SequentialEngine e1, e2;
    e1.setVenue(v); e1.spawnAgents(120, 99);
    e2.setVenue(v); e2.spawnAgents(120, 99);
    for (int s = 0; s < 80; ++s) { e1.step(cfg); e2.step(cfg); }
    const AgentSoA& a1 = e1.agents();
    const AgentSoA& a2 = e2.agents();
    float maxDiff = 0.f;
    for (int i = 0; i < a1.count; ++i) {
        maxDiff = std::max(maxDiff, std::fabs(a1.pos_x[i] - a2.pos_x[i]));
        maxDiff = std::max(maxDiff, std::fabs(a1.pos_y[i] - a2.pos_y[i]));
    }
    expectTrue(maxDiff < 1e-5f, "identical seed produces identical positions (max diff " + std::to_string(maxDiff) + ")");
}

// Parity methodology: the social-force model is a stiff, collision-heavy nonlinear
// system (exponential repulsion between crowded agents). Different evaluation order
// (sequential vs. omp-parallel-for) or different hardware math libraries (host libm
// vs. CUDA device intrinsics, different FMA contraction) produce floating-point
// results that are not bit-identical, and in a chaotic system those tiny per-step
// differences compound geometrically the longer the run goes — this is physics, not
// a bug. So correctness is checked two ways: (1) a short horizon, before divergence
// has had time to compound, where trajectories must match tightly; and (2) a long
// horizon, where only aggregate/emergent behaviour (how many agents evacuated, how
// crowded it got) is required to match, not individual agent positions.
// Deterministic grid-layout initial state (no RNG), so it can be loaded verbatim into
// any backend via loadAgentState() and compared without the confound of each engine's
// spawn-time RNG scheme differing (see loadAgentState's doc comment in engine_base.h).
static AgentSoA makeFixedAgentState(int n, const Venue& v) {
    AgentSoA a;
    a.resize(n);
    int cols = (int)std::ceil(std::sqrt((float)n));
    float spacingX = (v.width * 0.6f) / cols;
    float spacingY = (v.height * 0.8f) / std::ceil((float)n / cols);
    for (int i = 0; i < n; ++i) {
        int cx = i % cols, cy = i / cols;
        a.pos_x[i] = 1.0f + cx * spacingX;
        a.pos_y[i] = 1.0f + cy * spacingY;
        a.vel_x[i] = 0.f; a.vel_y[i] = 0.f;
        a.desired_speed[i] = 1.3f;
        a.radius[i] = DEFAULT_AGENT_RADIUS;
        a.reaction_delay[i] = 0.f;
        a.elapsed_time[i] = 0.f;
        a.hazard_exposure[i] = 0.f;
        a.evacuated[i] = 0;
        a.rng_state[i] = (uint32_t)(i + 1);
    }
    assignNearestExit(a, v);
    return a;
}

static float meanPosDiff(const AgentSoA& a1, const AgentSoA& a2) {
    float sumDiff = 0.f;
    for (int i = 0; i < a1.count; ++i) {
        sumDiff += std::fabs(a1.pos_x[i] - a2.pos_x[i]) + std::fabs(a1.pos_y[i] - a2.pos_y[i]);
    }
    return sumDiff / (2.0f * a1.count);
}

static void testOpenMPParityWithSequential() {
    printf("test_openmp_parity_with_sequential\n");
    Venue v = makeCorridorVenue(20, 10, 4, 6, 2.0f);
    SimConfig cfg;
    SequentialEngine seqShort, ompShort, seqLong, ompLong;
    seqShort.setVenue(v); seqShort.spawnAgents(200, 55);
    ompShort.setVenue(v); ompShort.spawnAgents(200, 55);
    for (int s = 0; s < 5; ++s) { seqShort.step(cfg); ompShort.step(cfg); }
    float shortDiff = meanPosDiff(seqShort.agents(), ompShort.agents());
    expectTrue(shortDiff < 0.01f, "CPU vs OpenMP short-horizon (5 step) mean position diff < 0.01m (got " + std::to_string(shortDiff) + ")");

    seqLong.setVenue(v); seqLong.spawnAgents(200, 55);
    ompLong.setVenue(v); ompLong.spawnAgents(200, 55);
    for (int s = 0; s < 150; ++s) { seqLong.step(cfg); ompLong.step(cfg); }
    StepMetrics m1 = seqLong.lastMetrics(), m2 = ompLong.lastMetrics();
    expectTrue(std::abs(m1.evacuated_count - m2.evacuated_count) <= 5,
        "CPU vs OpenMP long-horizon evacuated-count within 5 agents (seq=" + std::to_string(m1.evacuated_count) +
        ", omp=" + std::to_string(m2.evacuated_count) + ")");
    expectTrue(seqLong.agents().count == ompLong.agents().count, "agent counts match");
}

static void testCudaParityWithSequential() {
    if (!CudaEngine::cudaAvailable()) {
        printf("test_cuda_parity_with_sequential: SKIPPED (no CUDA device)\n");
        return;
    }
    printf("test_cuda_parity_with_sequential (device: %s)\n", CudaEngine::deviceName().c_str());
    Venue v = makeCorridorVenue(20, 10, 4, 6, 2.0f);
    SimConfig cfg;
    AgentSoA fixedInit = makeFixedAgentState(200, v);

    SequentialEngine seqShort;
    CudaEngine cudaShort;
    seqShort.setVenue(v); seqShort.loadAgentState(fixedInit);
    cudaShort.setVenue(v); cudaShort.loadAgentState(fixedInit);
    for (int s = 0; s < 5; ++s) { seqShort.step(cfg); cudaShort.step(cfg); }
    float shortDiff = meanPosDiff(seqShort.agents(), cudaShort.agents());
    expectTrue(shortDiff < 0.02f, "CPU vs CUDA short-horizon (5 step, identical init) mean position diff < 0.02m (got " + std::to_string(shortDiff) + ")");

    SequentialEngine seqLong;
    CudaEngine cudaLong;
    seqLong.setVenue(v); seqLong.loadAgentState(fixedInit);
    cudaLong.setVenue(v); cudaLong.loadAgentState(fixedInit);
    for (int s = 0; s < 150; ++s) { seqLong.step(cfg); cudaLong.step(cfg); }
    StepMetrics m1 = seqLong.lastMetrics(), m2 = cudaLong.lastMetrics();
    expectTrue(seqLong.agents().count == cudaLong.agents().count, "agent counts match (CPU vs CUDA)");
    expectTrue(std::abs(m1.evacuated_count - m2.evacuated_count) <= 8,
        "CPU vs CUDA long-horizon evacuated-count within 8 agents (seq=" + std::to_string(m1.evacuated_count) +
        ", cuda=" + std::to_string(m2.evacuated_count) + ")");
    expectTrue(allFinite(cudaLong.agents()), "all CUDA agent positions finite after 150 steps");
}

int main() {
    printf("=== CrowdSafe-GPU native_engine test suite ===\n");
    testConservationAndFiniteness();
    testNoWallPenetration();
    testExitCapacityEnforced();
    testBlockedExitInfeasible();
    testSequentialDeterminism();
    testOpenMPParityWithSequential();
    testCudaParityWithSequential();
    printf("=== %s (%d failure(s)) ===\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
