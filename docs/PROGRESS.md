# CrowdSafe-GPU — Development Progress Log

This file is updated as work proceeds. It records what is actually implemented and
verified, not what is planned. See section 28/33 of the master prompt for why this
file exists: "maintain a development progress file recording completed work,
unresolved problems, test results and next actions."

## Status overview (as of this entry)

| Area | Status |
|---|---|
| Environment verification (Phase 0) | Done |
| Native engine foundation & data contracts (Phase 1) | Done |
| Sequential CPU engine (Phase 2) | Done, tested |
| OpenMP engine (Phase 3) | Done, tested |
| Native CUDA engine (Phase 4) | Done, tested |
| Pathfinding / capacity-aware routing (Phase 5) | Not started (only nearest-exit baseline exists) |
| Predictive congestion / scenario-parallel optimization (Phase 6, 13, 14) | Not started |
| Video intelligence (Phase 7) | Not started |
| Digital twin / calibration (Phase 8) | Not started |
| Backend API / WebSocket integration (Phase 9) | Vertical slice done: FastAPI app driving the real native engine over REST + WebSocket |
| Frontend (Phase 10) | Vertical slice done: one page (Live Crowd Simulation) rendering the live stream; other 7 pages from the spec not started |
| Counterfactual analysis (Phase 11) | Not started |
| Benchmarking (Phase 12) | Core CPU/OpenMP/CUDA benchmark harness done; results below |
| Reporting (Phase 13) | Not started |
| Academic documentation (Phase 15) | Not started beyond this log |

## Environment (verified by actual execution, not assumed)

- OS: Windows 11, GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8GB VRAM, compute capability 8.9
- Driver 621.24, CUDA Toolkit 12.8 (nvcc 12.8.61), MSVC 19.44.35230 (VS2022 Build Tools)
- CMake 3.31.6, Ninja (bundled with VS), Python 3.13.3, Node 24.13.0
- A minimal CUDA kernel was compiled and **actually executed** on the RTX 4060 (verified
  device name + compute capability printed from a running kernel), and a minimal OpenMP
  program confirmed 32 available threads. Python 3.13 has working wheels for the planned
  stack (torch 2.15 has cp313 Windows wheels; opencv-python ships an abi3 wheel valid for
  3.13; pybind11/ultralytics/fastapi are pure Python) — no fallback to Python 3.12 was
  needed.

## Native engine (native_engine/)

Three backends share identical physics (common/force_model.h, common/collision.h,
common/geometry.h, common/types.h) — a Helbing-style social-force pedestrian model with
a uniform-grid (counting-sort) spatial hash for neighbor queries, hard positional
collision correction against walls/obstacles, capacity-gated exit evacuation, and
nearest-feasible-exit assignment (the "Strategy A" baseline from section 13 — strategies
B–F do not exist yet).

- **Sequential CPU** (`cpu/sequential_engine.*`): single-threaded reference.
- **OpenMP** (`openmp/openmp_engine.*`): `#pragma omp parallel for` over agents, double
  (Jacobi-style) buffering, configurable thread count.
- **CUDA** (`cuda/cuda_engine.cu`, `cuda/kernels/*.cu`): persistent device buffers,
  on-device uniform-grid build (atomic histogram + `thrust::exclusive_scan` prefix sum +
  atomic scatter), fused force/collision/integration kernel, atomic-gated capacity
  evacuation kernel, shared-memory block reduction for density statistics. Covers
  spec section 10's kernel list items 1–10, 14, 15. Items 11–13 (predictive trajectory,
  scenario-parallel batching, risk-metric reduction) are **not implemented** — they
  belong to the optimization layer (Phase 6/13), not yet built.
- pybind11 bindings (`bindings/bindings.cpp`) expose a single `Engine` class
  parameterized by `EngineKind`, built as `backend/core/_native/crowdsafe_native*.pyd`
  and importable from the venv Python. No backend code consumes it yet.

### Bugs found and fixed during validation (kept here since they're instructive)

1. **OpenMP reaction-delay timing bug**: `elapsed_time` was incremented *after* the
   parallel force pass instead of before the reaction-delay gate check, one step out of
   phase with the Sequential/CUDA engines. Fixed by incrementing it in-place inside the
   parallel loop (safe: never read cross-agent).
2. **Sequential engine Gauss-Seidel bug (the significant one)**: the CPU engine updated
   `agents_.pos_x[i]`/`vel_x[i]` in place inside the per-agent loop, so agent *i+1*'s
   neighbor force saw agent *i*'s already-moved position while agent *i-1*'s was frozen —
   an order-dependent (Gauss-Seidel) update, not the order-independent (Jacobi) update
   OpenMP and CUDA correctly used. In a dense crowd this is not a rounding-level
   difference: it was diverging by several meters within 5 steps. Fixed by giving the
   Sequential engine the same double-buffer (`nextPosX_`/`nextVelX_` etc.) structure as
   OpenMP, so all three backends now run the literal same algorithm.
3. **Venue-bounds clamp re-penetrating exits**: a safety clamp (`clampf(pos, 0, width)`)
   applied after wall collision correction was snapping an agent's x-coordinate back to
   exactly the wall plane even when the agent had validly stepped *through* an exit gap
   (where x > width is correct — that's the agent walking out the door). This silently
   reintroduced wall penetration for every agent near an exit under crowding. Fixed by
   removing the clamp: wall segments already define the real boundary, including gaps.

Parity testing methodology note: the social-force model is a stiff, collision-heavy
nonlinear system, so CPU/OpenMP/CUDA floating-point differences (instruction order,
host libm vs. device math, FMA contraction) compound over a long run even with
*correct*, equivalent physics — that's chaos, not a bug. `native_engine/tests/test_main.cpp`
therefore checks (a) tight position parity over a short horizon (5 steps, before
divergence compounds) and (b) loose aggregate parity (evacuated-agent count) over a
long horizon (150 steps). After the three fixes above, CPU vs. CUDA mean position
divergence from identical initial conditions is ~3 micrometers after 5 steps.

### Test results (native_engine/tests, run via `ctest`)

All 9 checks pass: agent-count conservation, finite positions/velocities, zero wall
penetration under deliberately extreme crowding (300 agents, 8×8m room, 0.3 agents/sec
exit capacity), exit-capacity enforcement, blocked-exit infeasibility (no agent is ever
assigned to or evacuates through a blocked exit), bit-exact determinism from a fixed
seed, CPU/OpenMP short- and long-horizon parity, and CPU/CUDA short- and long-horizon
parity (run on the actual RTX 4060, not mocked).

### Benchmark results (native_engine/benchmarks, measured on the RTX 4060 Laptop GPU)

10 warm-up steps + 50 measured steps per configuration, `std::chrono`-based per-step
timing taken inside each engine. Raw data: `benchmarks/results.csv`.

| Agents | Sequential (ms) | OpenMP (ms) | CUDA (ms) | Speedup (CUDA/Seq) | Speedup (OpenMP/Seq) |
|---|---|---|---|---|---|
| 100 | 0.056 | 0.110 | 0.430 | 0.13× | 0.51× |
| 500 | 0.228 | 0.162 | 0.442 | 0.52× | 1.41× |
| 1,000 | 0.555 | 0.189 | 0.435 | 1.28× | 2.93× |
| 5,000 | 5.032 | 0.628 | 0.472 | 10.7× | 8.0× |
| 10,000 | 15.93 | 1.445 | 0.495 | 32.2× | 11.0× |
| 25,000 | 77.39 | 5.631 | 5.666 | 13.7× | 13.7× |
| 50,000 | 217.98 | 14.11 | 3.435 | 63.5× | 15.5× |

Honest reading, not a sales pitch: at 100–500 agents CUDA is **slower** than both CPU
engines — fixed per-step overhead (kernel launches, grid rebuild, three small
host↔device syncs for exit capacity) dominates when there's little work to parallelize.
OpenMP alone already gives a solid 1.4–15× speedup across the range on a 32-thread
laptop CPU. CUDA's advantage shows up clearly from ~5,000 agents (10–63×). The dip at
25,000 (5.67ms, worse than both 10,000 and 50,000) was measured, not fabricated, and
has not yet been root-caused — a candidate explanation is occupancy/neighbor-count
sensitivity at that specific density in the fixed 60×40m venue, but this needs a proper
profiling pass (Nsight Compute) before being stated as fact, so it is logged here as an
open question rather than explained away.

## Vertical slice: backend + frontend (added this entry)

Per explicit direction ("vertical slice first"), the native engine is now wired into a
real, running backend and frontend rather than being left as a tested library only.

**Backend** (`backend/`): FastAPI app (`main.py`) binding `127.0.0.1` only, CORS scoped to
the Vite dev origin. `core/simulation_runtime.py` wraps the pybind11 `Engine` in a
`SimulationSession` (a `threading.Lock`-guarded session holding one live native engine
instance) managed by a `SessionManager`. `core/venues.py` defines three fixed venues
(concert hall, shopping mall, university building) as real `Venue` geometry, not stubs.
`api/simulation.py` exposes `POST /sessions` (create + spawn agents on a chosen engine),
`POST /sessions/{id}/control` (start/pause/reset), `POST /sessions/{id}/engine` (hot-swap
Sequential/OpenMP/CUDA on a live session), `POST /sessions/{id}/exit` (block/unblock a
named exit), `POST /sessions/{id}/hazard` and `/hazard/clear` (inject/clear a fire
hazard), `DELETE /sessions/{id}`, and `WebSocket /sessions/{id}/stream` which steps the
real engine at a fixed 20Hz and pushes the actual agent SoA arrays (position, velocity,
evacuated flags), real per-step timing (`last_step_ms` from the engine, not computed in
Python), and real evacuated/remaining/max-density figures every tick. `api/system.py`
exposes `/health` and `/hardware` (reports actual `torch.cuda.is_available()` /
device name / reachable engines, not a hardcoded capability list).

**Verification performed**: `uvicorn` started and the following were confirmed live
against the real engine via `curl` and a scratch WebSocket client script (not assumed
from reading the code): session creation on CUDA with real spawned-agent geometry;
WebSocket frames showing agent positions actually changing step over step; engine
hot-swap from CUDA to OpenMP mid-session continuing to produce moving, physically
consistent positions; exit blocking taking effect (blocked exit stops being a feasible
assignment); hazard injection/clearing; pause/reset/delete. This confirms the backend is
driving the real native engine end-to-end, not returning canned data.

**Frontend** (`frontend/`): Vite + React + TypeScript (strict) + Tailwind + PixiJS 8.
`src/pages/LiveSimulation.tsx` is the one built page: venue/agent-count/engine picker,
then live PixiJS canvas (`src/visualizations/CrowdCanvas.tsx`) driven by
`useSimulationSocket.ts` (a plain WebSocket hook, no mock data path), start/pause/reset,
live engine switcher, fire-hazard button, per-exit block checkboxes, and a metrics panel
reading the real fields off each snapshot (step, sim time, step time, evacuated,
remaining, max density). `src/pages/OperationsOverview.tsx` reads `/api/hardware` live
and is explicit on-page that this is a vertical slice, not the finished system.
`tsc --noEmit` and `npm run build` both pass cleanly; the dev server was confirmed via
`curl` to serve the correct `index.html` and module graph on `127.0.0.1:5173`.

**Known verification gap, stated plainly rather than glossed over**: no browser
automation tool is available in this environment (checked; the one browser-pane tool
this environment exposes explicitly cannot open `localhost` servers started by the
assistant itself). So while the network/data path (backend → WebSocket → frontend
fetch/parse) is verified end-to-end, the actual PixiJS canvas rendering — pixels on
screen, click-through of Start/Pause/exit-block/fire-hazard buttons — has **not** been
visually confirmed in a real browser by the assistant. This should be checked by a human
opening `http://127.0.0.1:5173` before this slice is considered fully done, per this
project's own rule against claiming UI success without having tested the UI.

## Immediate next actions

1. Human visual confirmation of the Live Crowd Simulation page in a real browser (see
   verification gap above) — the one item the assistant could not itself verify.
2. Capacity-aware / congestion-aware / hazard-aware exit assignment (strategies B–F) and
   the multi-objective risk scorer (section 14) — currently only nearest-exit exists.
3. Video intelligence pipeline (Phase 7) is unstarted; until it exists, Mode B (real
   incident video analysis) and everything downstream of it (calibration, reconstruction,
   counterfactual analysis) does not exist either. This is the single largest remaining
   body of work and should be scoped honestly with the user before claiming any of it done.
