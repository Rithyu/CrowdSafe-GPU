#pragma once
#include "../common/engine_base.h"
#include <memory>
#include <string>

namespace crowdsafe {

// Engine C: native CUDA implementation. Device buffers are held behind an opaque
// pImpl (defined in cuda_engine.cu, compiled by nvcc) so this header can be included
// from plain MSVC/GCC translation units (e.g. the pybind11 binding module) without
// pulling in <cuda_runtime.h> everywhere.
class CudaEngine : public ISimEngine {
public:
    CudaEngine();
    ~CudaEngine() override;

    void setVenue(const Venue& v) override;
    void spawnAgents(int n, uint64_t seed) override;
    void loadAgentState(const AgentSoA& initial) override;
    void step(const SimConfig& cfg) override;
    const AgentSoA& agents() const override;
    StepMetrics lastMetrics() const override { return metrics_; }
    const char* name() const override { return "cuda_gpu"; }
    double lastStepMillis() const override { return lastStepMillis_; }

    static bool cudaAvailable();
    static std::string deviceName();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable AgentSoA hostCache_;
    mutable bool hostCacheDirty_ = true;
    StepMetrics metrics_;
    double lastStepMillis_ = 0.0;
    int stepCount_ = 0;
};

} // namespace crowdsafe
