#pragma once
#include "../common/engine_base.h"
#include "../common/spatial_grid.h"

namespace crowdsafe {

// Engine A: single-threaded C++ reference implementation. Correctness baseline for
// the OpenMP and CUDA backends, and the sequential-time operand of the speedup metric
// (Speedup = SequentialTime / CudaTime).
class SequentialEngine : public ISimEngine {
public:
    void setVenue(const Venue& v) override;
    void spawnAgents(int n, uint64_t seed) override;
    void loadAgentState(const AgentSoA& initial) override;
    void step(const SimConfig& cfg) override;
    const AgentSoA& agents() const override { return agents_; }
    StepMetrics lastMetrics() const override { return metrics_; }
    const char* name() const override { return "sequential_cpu"; }
    double lastStepMillis() const override { return lastStepMillis_; }

private:
    Venue venue_;
    AgentSoA agents_;
    SpatialGrid grid_;
    StepMetrics metrics_;
    double lastStepMillis_ = 0.0;
    int stepCount_ = 0;
    std::vector<float> exitCapacityAcc_;
    // Jacobi-style double buffers: every agent's force this step is computed from the
    // *previous* step's frozen positions/velocities, matching OpenMP/CUDA exactly.
    // Writing agents_.pos_x[i] in place during the per-agent loop (Gauss-Seidel order-
    // dependent update) would make agent i+1's neighbor force see agent i's already-
    // moved position while agent i-1's is unmoved — a different algorithm, not just a
    // different schedule, and the two diverge sharply in dense crowds.
    std::vector<float> nextPosX_, nextPosY_, nextVelX_, nextVelY_;

    void reassignExits();
    void computeMetrics(const SimConfig& cfg);
};

} // namespace crowdsafe
