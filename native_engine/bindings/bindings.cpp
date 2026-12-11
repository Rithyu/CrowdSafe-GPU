#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "../common/types.h"
#include "../common/engine_base.h"
#include "../common/exit_assignment.h"
#include "../common/geometry.h"
#include "../cpu/sequential_engine.h"
#include "../openmp/openmp_engine.h"
#include "../cuda/cuda_engine.h"
#include <cstring>

namespace py = pybind11;
using namespace crowdsafe;

namespace {

py::array_t<float> toArray(const std::vector<float>& v) {
    py::array_t<float> arr(v.size());
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(float));
    return arr;
}

py::array_t<int> toArrayInt(const std::vector<int>& v) {
    py::array_t<int> arr(v.size());
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(int));
    return arr;
}

py::array_t<uint8_t> toArrayU8(const std::vector<uint8_t>& v) {
    py::array_t<uint8_t> arr(v.size());
    std::memcpy(arr.mutable_data(), v.data(), v.size() * sizeof(uint8_t));
    return arr;
}

// Builds a fully-populated AgentSoA from observed (x, y) positions — the bridge used
// by the video-reconstruction pipeline (backend/video_analysis) to seed the engine
// from a detected crowd instead of spawnAgents()'s uniform-random placement, and by
// the exit-optimization search (backend/optimization) to re-run the same observed
// crowd under different candidate exit configurations. Per-agent desired_speed/
// reaction_delay get the same seeded variability spawnAgents() uses so the physics
// stays consistent, just with caller-supplied positions instead of random ones.
AgentSoA makeAgentStateFromPositions(const std::vector<float>& xs, const std::vector<float>& ys,
                                      const Venue& v, uint64_t seed) {
    AgentSoA a;
    int n = (int)xs.size();
    a.resize(n);
    uint32_t state = (uint32_t)(seed ? seed : 1);
    for (int i = 0; i < n; ++i) {
        a.pos_x[i] = xs[i];
        a.pos_y[i] = ys[i];
        a.desired_speed[i] = clampf(1.34f + (randUnit(state) - 0.5f) * 0.6f, 0.6f, 2.2f);
        a.reaction_delay[i] = randUnit(state) * 1.0f;
        a.rng_state[i] = state + (uint32_t)i * 2654435761u;
    }
    assignNearestExit(a, v);
    return a;
}

} // namespace

// Generic wrapper so Python sees one "Engine" interface regardless of which
// backend (sequential / openmp / cuda) it was constructed with — this is what lets
// the FastAPI backend swap compute engines at runtime via a single code path.
struct PyEngine {
    std::unique_ptr<ISimEngine> impl;
    explicit PyEngine(EngineKind kind) {
        switch (kind) {
            case EngineKind::Sequential: impl = std::make_unique<SequentialEngine>(); break;
            case EngineKind::OpenMP: impl = std::make_unique<OpenMPEngine>(); break;
            case EngineKind::Cuda: impl = std::make_unique<CudaEngine>(); break;
        }
    }
    void setVenue(const Venue& v) { impl->setVenue(v); }
    void spawnAgents(int n, uint64_t seed) { impl->spawnAgents(n, seed); }
    void loadAgentState(const AgentSoA& initial) { impl->loadAgentState(initial); }
    void step(const SimConfig& cfg) { impl->step(cfg); }
    StepMetrics lastMetrics() const { return impl->lastMetrics(); }
    std::string name() const { return impl->name(); }
    double lastStepMillis() const { return impl->lastStepMillis(); }

    py::dict agentsAsArrays() const {
        const AgentSoA& a = impl->agents();
        py::dict d;
        d["count"] = a.count;
        d["pos_x"] = toArray(a.pos_x);
        d["pos_y"] = toArray(a.pos_y);
        d["vel_x"] = toArray(a.vel_x);
        d["vel_y"] = toArray(a.vel_y);
        d["radius"] = toArray(a.radius);
        d["desired_speed"] = toArray(a.desired_speed);
        d["assigned_exit"] = toArrayInt(a.assigned_exit);
        d["hazard_exposure"] = toArray(a.hazard_exposure);
        d["evacuated"] = toArrayU8(a.evacuated);
        return d;
    }

    void setOpenMPThreads(int n) {
        if (auto* o = dynamic_cast<OpenMPEngine*>(impl.get())) o->setThreadCount(n);
    }
};

PYBIND11_MODULE(crowdsafe_native, m) {
    m.doc() = "CrowdSafe-GPU native simulation engine (CPU sequential / OpenMP / CUDA)";

    py::enum_<EngineKind>(m, "EngineKind")
        .value("Sequential", EngineKind::Sequential)
        .value("OpenMP", EngineKind::OpenMP)
        .value("Cuda", EngineKind::Cuda);

    py::class_<Wall>(m, "Wall")
        .def(py::init<>())
        .def(py::init([](float x1, float y1, float x2, float y2) {
            return Wall{x1, y1, x2, y2};
        }))
        .def_readwrite("x1", &Wall::x1).def_readwrite("y1", &Wall::y1)
        .def_readwrite("x2", &Wall::x2).def_readwrite("y2", &Wall::y2);

    py::class_<Obstacle>(m, "Obstacle")
        .def(py::init<>())
        .def(py::init([](float x, float y, float r) { return Obstacle{x, y, r}; }))
        .def_readwrite("x", &Obstacle::x).def_readwrite("y", &Obstacle::y)
        .def_readwrite("radius", &Obstacle::radius);

    py::class_<ExitGate>(m, "ExitGate")
        .def(py::init<>())
        .def(py::init([](int id, float x1, float y1, float x2, float y2, float capacity, bool blocked) {
            return ExitGate{id, x1, y1, x2, y2, capacity, blocked};
        }))
        .def_readwrite("id", &ExitGate::id)
        .def_readwrite("x1", &ExitGate::x1).def_readwrite("y1", &ExitGate::y1)
        .def_readwrite("x2", &ExitGate::x2).def_readwrite("y2", &ExitGate::y2)
        .def_readwrite("capacity", &ExitGate::capacity)
        .def_readwrite("blocked", &ExitGate::blocked);

    py::class_<Hazard>(m, "Hazard")
        .def(py::init<>())
        .def(py::init([](int id, float x, float y, float radius, float intensity, bool active) {
            return Hazard{id, x, y, radius, intensity, active};
        }))
        .def_readwrite("id", &Hazard::id)
        .def_readwrite("x", &Hazard::x).def_readwrite("y", &Hazard::y)
        .def_readwrite("radius", &Hazard::radius)
        .def_readwrite("intensity", &Hazard::intensity)
        .def_readwrite("active", &Hazard::active);

    py::class_<Venue>(m, "Venue")
        .def(py::init<>())
        .def_readwrite("id", &Venue::id)
        .def_readwrite("width", &Venue::width)
        .def_readwrite("height", &Venue::height)
        .def_readwrite("walls", &Venue::walls)
        .def_readwrite("obstacles", &Venue::obstacles)
        .def_readwrite("exits", &Venue::exits)
        .def_readwrite("hazards", &Venue::hazards);

    py::class_<AgentSoA>(m, "AgentSoA")
        .def(py::init<>())
        .def_readonly("count", &AgentSoA::count)
        .def_property_readonly("pos_x", [](const AgentSoA& a) { return toArray(a.pos_x); })
        .def_property_readonly("pos_y", [](const AgentSoA& a) { return toArray(a.pos_y); });

    m.def("make_agent_state_from_positions",
          [](std::vector<float> xs, std::vector<float> ys, const Venue& v, uint64_t seed) {
              return makeAgentStateFromPositions(xs, ys, v, seed);
          },
          "Builds a seeded AgentSoA from observed (x, y) world-coordinate positions, "
          "with exits pre-assigned, ready to pass to Engine.load_agent_state().");

    py::class_<SimConfig>(m, "SimConfig")
        .def(py::init<>())
        .def_readwrite("dt", &SimConfig::dt)
        .def_readwrite("relaxation_time", &SimConfig::relaxation_time)
        .def_readwrite("agent_repulsion_strength", &SimConfig::agent_repulsion_strength)
        .def_readwrite("agent_repulsion_range", &SimConfig::agent_repulsion_range)
        .def_readwrite("wall_repulsion_strength", &SimConfig::wall_repulsion_strength)
        .def_readwrite("wall_repulsion_range", &SimConfig::wall_repulsion_range)
        .def_readwrite("hazard_repulsion_strength", &SimConfig::hazard_repulsion_strength)
        .def_readwrite("hazard_falloff_range", &SimConfig::hazard_falloff_range)
        .def_readwrite("max_speed_factor", &SimConfig::max_speed_factor)
        .def_readwrite("seed", &SimConfig::seed);

    py::class_<StepMetrics>(m, "StepMetrics")
        .def_readonly("sim_time", &StepMetrics::sim_time)
        .def_readonly("max_cell_density", &StepMetrics::max_cell_density)
        .def_readonly("mean_cell_density", &StepMetrics::mean_cell_density)
        .def_readonly("evacuated_count", &StepMetrics::evacuated_count)
        .def_readonly("remaining_count", &StepMetrics::remaining_count);

    py::class_<PyEngine>(m, "Engine")
        .def(py::init<EngineKind>())
        .def("set_venue", &PyEngine::setVenue)
        .def("spawn_agents", &PyEngine::spawnAgents)
        .def("load_agent_state", &PyEngine::loadAgentState)
        .def("step", &PyEngine::step)
        .def("agents", &PyEngine::agentsAsArrays)
        .def("last_metrics", &PyEngine::lastMetrics)
        .def("name", &PyEngine::name)
        .def("last_step_millis", &PyEngine::lastStepMillis)
        .def("set_openmp_threads", &PyEngine::setOpenMPThreads);

    m.def("cuda_available", &CudaEngine::cudaAvailable);
    m.def("cuda_device_name", &CudaEngine::deviceName);
}
