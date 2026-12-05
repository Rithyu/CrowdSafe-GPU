#pragma once
#include "types.h"

namespace crowdsafe {

// Common interface implemented identically by the Sequential, OpenMP and CUDA
// backends so the rest of the system (bindings, benchmarks, backend API) is
// written once against this interface and can swap engines at runtime.
class ISimEngine {
public:
    virtual ~ISimEngine() = default;
    virtual void setVenue(const Venue& v) = 0;
    virtual void spawnAgents(int n, uint64_t seed) = 0;
    // Overrides whatever spawnAgents() produced with an explicit agent state. Used by
    // (a) the video-reconstruction pipeline to initialize the engine from an observed
    // crowd state (section 8/15 of the spec), and (b) CPU/CUDA parity tests, which
    // need identical initial conditions to isolate the physics kernels from the fact
    // that CPU and GPU spawn agents with different (architecturally necessary) RNG
    // schemes — a shared sequential RNG stream across agents has no GPU equivalent.
    virtual void loadAgentState(const AgentSoA& initial) = 0;
    virtual void step(const SimConfig& cfg) = 0;
    virtual const AgentSoA& agents() const = 0;
    virtual StepMetrics lastMetrics() const = 0;
    virtual const char* name() const = 0;
    virtual double lastStepMillis() const = 0; // wall-clock time of the most recent step() call
};

} // namespace crowdsafe
