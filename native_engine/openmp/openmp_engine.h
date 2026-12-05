#pragma once
#include "../common/engine_base.h"
#include "../common/spatial_grid.h"
#include <vector>

namespace crowdsafe {

// Engine B: OpenMP multicore implementation. Same social-force physics as
// SequentialEngine (shared force_model.h / exit_assignment.h) but the per-agent
// force/integration loop runs under #pragma omp parallel for. Race-free via double
// buffering: all threads read the previous step's positions/velocities and write into
// separate "next" buffers, which are only swapped in after every thread has finished.
class OpenMPEngine : public ISimEngine {
public:
    void setVenue(const Venue& v) override;
    void spawnAgents(int n, uint64_t seed) override;
    void loadAgentState(const AgentSoA& initial) override;
    void step(const SimConfig& cfg) override;
    const AgentSoA& agents() const override { return agents_; }
    StepMetrics lastMetrics() const override { return metrics_; }
    const char* name() const override { return "openmp_cpu"; }
    double lastStepMillis() const override { return lastStepMillis_; }
    void setThreadCount(int n) { threadCount_ = n; }
    int threadCount() const { return threadCount_; }

private:
    Venue venue_;
    AgentSoA agents_;
    SpatialGrid grid_;
    StepMetrics metrics_;
    double lastStepMillis_ = 0.0;
    int stepCount_ = 0;
    int threadCount_ = 0; // 0 = OpenMP default (all available)
    std::vector<float> exitCapacityAcc_;

    std::vector<float> nextPosX_, nextPosY_, nextVelX_, nextVelY_, hazardDelta_;

    void reassignExits();
    void computeMetrics(const SimConfig& cfg);
};

} // namespace crowdsafe
