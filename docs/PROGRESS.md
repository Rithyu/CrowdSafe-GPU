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
| Video intelligence (Phase 7) | Vertical slice done: real YOLOv8n person detection on uploaded footage (+ a Hough-circle path for the synthetic stand-in); mapping detections to venue world coordinates is direct proportional scaling, not real camera calibration |
| Digital twin / calibration (Phase 8) | Not started (see calibration_note limitation below) |
| Backend API / WebSocket integration (Phase 9) | Vertical slice done: FastAPI app driving the real native engine over REST + WebSocket |
| Frontend (Phase 10) | Vertical slice done: two pages (Live Crowd Simulation, Video-Driven Evacuation Scenario) rendering live streams; other 6 pages from the spec not started |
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

## Video-driven evacuation scenario (added this entry)

Per explicit direction — stop generating a random synthetic case and instead let the
user supply their own crowd video, and recommend the exit configuration that actually
clears it fastest/safest — a first real slice of Phase 7 (video intelligence) was built,
along with a new optimization layer and native-engine changes it exposed a need for.

**Native engine (`native_engine/`)**: `common/engine_base.h`'s `loadAgentState()` existed
already (used only by CPU/CUDA parity tests) but had no Python binding. Added
`bindings/bindings.cpp`: `Engine.load_agent_state()`, and `make_agent_state_from_positions(xs, ys, venue, seed)`
— builds a fully-populated, exit-pre-assigned `AgentSoA` from observed (x, y) world
positions (same per-agent desired-speed/reaction-delay seeding `spawnAgents()` uses) so
a video-observed crowd can seed the engine instead of only `spawnAgents()`'s uniform-
random placement. Verified directly against the pybind11 module (not just that it
compiles): loaded 3 custom positions into a Sequential engine, stepped it, confirmed
positions evolved and metrics updated.

**Bug found and fixed (the significant one): evacuated agents never left the physics
simulation.** `SequentialEngine::step()`/`OpenMPEngine::step()`/CUDA's
`forceIntegrationKernel` all mark an agent evacuated once it is within
`radius + 0.15m` of its exit gate's door segment, freeze it in place, and skip it in
their own per-agent update loop — but the **spatial grid build and
`computeSocialForce`'s agent-agent repulsion loop still included every evacuated agent
as a solid, permanently-repelling neighbor**, because neither the grid build
(`common/spatial_grid.h`, `cuda/kernels/grid_kernels.cu`) nor the repulsion loop checked
the `evacuated` flag. A frozen evacuated agent, having just been marked evacuated
*because* it was standing in the doorway, then permanently blocked that exact doorway
from the inside for everyone still approaching it — identically in all three backends,
since they share `force_model.h` verbatim. This had never been caught because no
existing test (`native_engine/tests/test_main.cpp`) ever runs an engine long enough,
with agents already dense near a door, to check that `remaining_count` reaches zero —
only aggregate parity and short-horizon physics were checked. It was found by this
feature specifically because seeding from a real/video-observed crowd produces exactly
that density-near-a-door initial condition, unlike `spawnAgents()`'s whole-room-uniform
placement. Reproduced minimally (10 agents in front of one exit: only 4/10 ever
evacuated, frozen for 400+ steps) before touching any code, confirmed it was not a
`SimConfig` tuning issue (tried lower wall/agent repulsion strength and range — no
effect, consistent with a structural exclusion bug rather than a force-balance one),
then fixed at the root: `computeSocialForce()` (shared by CPU/OpenMP/CUDA) now takes an
`evacuated` array and skips any neighbor that has it set; `cpu/sequential_engine.cpp`'s
and `openmp/openmp_engine.cpp`'s `computeMetrics()` now build their density grid from
only non-evacuated positions too, so density readings stop being inflated by evacuated
agents' frozen (often doorway) positions. **Known residual asymmetry**: CUDA's density
reduction (`cuda/kernels/density_kernels.cu`) still counts evacuated agents, since fixing
that would mean changing the on-device grid-build/exclusive-scan kernels
(`grid_kernels.cu`) rather than just the force computation, which was judged a
disproportionate risk for a metrics-only discrepancy once the actual deadlock (the
correctness bug) was fixed via the lower-risk `computeSocialForce` change alone. Verified
by: rebuilding, re-running the full `native_tests.exe` suite (all 9 checks still pass),
re-running the minimal 10-agent repro on both Sequential (10/10 evacuate, previously
4/10) and Cuda (10/10) engines directly, and re-running the full video pipeline (below),
where every one of 15 exit combinations in a 51-person shopping-mall scenario now
reaches `remaining: 0` with sensible, differentiated clearance times (30.6s all-exits-open
up to 73.1s single-exit) instead of every combination plateauing at a handful evacuated.

**Video analysis (`backend/video_analysis/`)**: `detector.py` — `detect_people_yolo()`
runs a real pretrained YOLOv8n model (ultralytics; weights download once from GitHub on
first use, verified live: a real 6.2MB download was observed in the server log) over
sampled frames, class-filtered to "person", with an automatic fallback to
`detect_people_motion()` (OpenCV `BackgroundSubtractorMOG2`, frozen after a warm-up
window, then connected-component blobs area-ratio-split against a mode-estimated
single-person unit size) if the model can't load. A **third** mode,
`detect_synthetic_markers()` (Hough-circle detection), is used only for the synthetic
stand-in video, because neither YOLO (trained on real humans, not drawn circles) nor the
generic motion-blob heuristic (tried first; measured 2-3x over/undercounting on tightly
clustered markers — the area-ratio assumption breaks down when markers partially overlap
without fully merging) gave an accurate count on it; Hough circles vote per-circle in
parameter space instead of relying on connected-component separation, measured at
36-39/40 true markers across sampled frames of the actual test clip. Which mode ran is
always reported back (`detection_mode`), never silently substituted.
`crowd_state.py` maps detections onto venue world coordinates by direct proportional
scaling (documented plainly as `calibration_note` in every response, since real
camera-to-floorplan calibration is Phase 8 and does not exist) and nudges any point that
lands inside an obstacle's clearance radius back out.
`synthetic.py` generates a short clip of moving circles (70% clustered, pre-evacuation-
crowding-style, kept off the outer walls so it doesn't manufacture the no-pathfinding
wall-stranding case described in Known limitations below) for exercising the pipeline
without a real venue clip; since OpenCV's local build has no H.264 *encoder* (only a
decoder — `openh264` isn't installed), it additionally writes a `.gif` from the same
frames purely so the frontend has something guaranteed to render in a browser, separate
from the `.mp4` used for detection. A real uploaded video is never transcoded — the
browser plays the user's own original file directly.

**Optimization (`backend/optimization/exit_search.py`)**: given a venue and observed
crowd positions, runs the real native engine to completion (or a 144 simulated-second
cap) once per non-empty subset of open exits (capped at 31 combinations), using OpenMP
specifically regardless of the requested live-replay engine — at these crowd sizes
(tens to low hundreds) CUDA's fixed per-step launch overhead makes it the *slower*
engine (see the benchmark table above), and the search runs the engine to completion up
to 15-31 times, not interactively. Ranks results: fully cleared beats not cleared, then
fewer agents left stuck, then faster clearance, then lower peak density — this ordering
is what makes a partial-clear result still meaningful (not just "it failed") if a
real/denser video ever does produce one.

**Backend API (`backend/api/video.py`)**: `POST /api/video/synthetic` (generate +
analyze, no upload needed) and `POST /api/video/upload` (multipart) both run
detect → map → search → create a *live* `SimulationSession` (via
`core/simulation_runtime.py`'s new `initial_positions` support and `set_exit_mask()`)
seeded with the same observed crowd and the recommended exit configuration pre-applied,
so the existing `/control` and `/stream` WebSocket endpoints work unchanged for replay.
Static files served from `backend/storage/videos/` at `/media/videos/`.

**Frontend (`frontend/src/pages/VideoScenario.tsx`)**: venue/engine picker, a toggle
between "generate synthetic demo video" and "upload my own video", a results view
showing the detection mode/notes, the source preview (GIF or video depending on
`preview_url`), a ranked table of every exit configuration with the recommended one
starred, and a live replay of the recommended plan reusing the existing
`CrowdCanvas`/`useSimulationSocket`/`controlSession` building blocks unchanged.
`tsc --noEmit` and `npm run build` both pass.

**Verification performed**: native rebuild + full `ctest` pass (above); direct Python
smoke test of the new bindings; full HTTP round-trips against a live `uvicorn` process
for `/api/video/synthetic` (concert_hall default params, and shopping_mall/60-people) —
confirmed real detected counts (44, 51/59 — not literally 60, since both the generator's
moving markers and Hough detection are imperfect, reported honestly rather than
hardcoded), confirmed every exit combination now clears, confirmed ranking order is
sensible; and `/api/video/upload` with a real file upload — confirmed a genuine YOLOv8n
weights download and inference pass in the server log, and confirmed it correctly
returns a 422 ("no people detected") rather than fabricating agents when run against
the synthetic clip's drawn circles, which a person detector correctly does not recognize
as people. `npx tsc --noEmit` and `npm run build` pass for the frontend.

**Known limitations, stated plainly**:
1. No real camera calibration (Phase 8) — position mapping is proportional scaling,
   accurate only for a roughly top-down camera. Reported in every response as
   `calibration_note`.
2. The motion-blob fallback's person *count* is a density-ratio estimate, not instance
   segmentation — approximate by construction for footage without a usable YOLO model.
3. The engine still has no real pathfinding (Phase 5) — only straight-line
   nearest-exit targeting. A crowd positioned with no direct line of sight to any open
   exit gap (e.g. hard against a wall segment far from that wall's one gap) will still
   show genuine, correctly-reported non-clearance. `synthetic.py`'s cluster placement
   was tuned to avoid manufacturing this case for the demo, but real video showing an
   actually wall-trapped crowd would surface it, correctly.
4. CUDA's density metric still includes evacuated agents (see the bug writeup above) —
   a known, minor, metrics-only residual asymmetry versus the now-fixed CPU/OpenMP.
5. **Not visually confirmed by the assistant in a real browser** — no browser automation
   tool was available in this environment (checked again for this entry). The
   network/data path end-to-end (HTTP → React state → `CrowdCanvas`/WebSocket) is
   verified; actual pixels on screen are not. Same standing gap as the Live Crowd
   Simulation page above — a human should open `http://127.0.0.1:5173/video` before
   this is considered fully done.

## Immediate next actions

1. Human visual confirmation of both frontend pages in a real browser (see verification
   gaps above) — the one category of thing the assistant cannot itself verify here.
2. Capacity-aware / congestion-aware / hazard-aware exit assignment (strategies B–F) and
   the multi-objective risk scorer (section 14) — currently only nearest-exit exists.
3. Real camera calibration (Phase 8) so video-derived positions reflect an actual
   camera's perspective instead of a flat proportional scaling assumption.
4. Pathfinding/routing (Phase 5) — would also let the engine correctly route a crowd
   around walls to a non-line-of-sight exit instead of only being able to report that
   it can't (see Known limitations #3 above).
