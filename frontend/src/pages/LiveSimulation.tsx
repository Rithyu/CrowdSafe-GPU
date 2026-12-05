import { useEffect, useState } from "react";
import {
  addHazard,
  clearHazards,
  controlSession,
  createSession,
  getHardware,
  setExitBlocked,
  switchEngine,
} from "../services/api";
import { useSimulationSocket } from "../hooks/useSimulationSocket";
import { CrowdCanvas } from "../visualizations/CrowdCanvas";
import type { CreateSessionResponse, EngineName, HardwareInfo } from "../types/simulation";

const VENUES = ["concert_hall", "shopping_mall", "university_building"] as const;

export function LiveSimulation() {
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [venueId, setVenueId] = useState<string>("concert_hall");
  const [agentCount, setAgentCount] = useState(300);
  const [engine, setEngine] = useState<EngineName>("cuda");
  const [session, setSession] = useState<CreateSessionResponse | null>(null);
  const [venue, setVenue] = useState(session?.venue ?? null);
  const [error, setError] = useState<string | null>(null);

  const { snapshot, connected } = useSimulationSocket(session?.session_id ?? null);

  useEffect(() => {
    getHardware().then(setHardware).catch((e) => setError(String(e)));
  }, []);

  async function handleCreate() {
    setError(null);
    try {
      const res = await createSession(venueId, agentCount, engine);
      setSession(res);
      setVenue(res.venue);
    } catch (e) {
      setError(String(e));
    }
  }

  async function handleControl(action: "start" | "pause" | "reset") {
    if (!session) return;
    await controlSession(session.session_id, action);
  }

  async function handleEngineSwitch(next: EngineName) {
    if (!session) return;
    try {
      await switchEngine(session.session_id, next);
      setEngine(next);
    } catch (e) {
      setError(String(e));
    }
  }

  async function handleToggleExit(index: number, blocked: boolean) {
    if (!session || !venue) return;
    await setExitBlocked(session.session_id, index, blocked);
    setVenue({
      ...venue,
      exits: venue.exits.map((ex, i) =>
        i === index ? ([ex[0], ex[1], ex[2], ex[3], ex[4], ex[5], blocked] as typeof ex) : ex
      ),
    });
  }

  async function handleAddFire() {
    if (!session || !venue) return;
    await addHazard(session.session_id, venue.width / 2, venue.height / 2, 3.0, 1.0);
    setVenue({ ...venue, hazards: [...venue.hazards, [venue.hazards.length, venue.width / 2, venue.height / 2, 3.0, 1.0, true]] });
  }

  async function handleClearHazards() {
    if (!session || !venue) return;
    await clearHazards(session.session_id);
    setVenue({ ...venue, hazards: [] });
  }

  return (
    <div className="p-6 text-slate-200">
      <h1 className="text-xl font-semibold mb-1">Live Crowd Simulation</h1>
      <p className="text-sm text-slate-400 mb-4">
        Native engine: {hardware?.cuda_available ? `CUDA (${hardware.cuda_device_name})` : "CUDA unavailable"} &middot;{" "}
        OpenMP/CPU available &middot; engines reachable: {hardware?.available_engines.join(", ") ?? "..."}
      </p>

      {error && <div className="mb-3 rounded border border-red-700 bg-red-950/50 p-2 text-sm text-red-300">{error}</div>}

      {!session && (
        <div className="flex flex-wrap items-end gap-3 mb-6 rounded border border-slate-800 bg-slate-900/40 p-4">
          <label className="flex flex-col text-sm">
            Venue
            <select
              className="mt-1 rounded bg-slate-800 px-2 py-1"
              value={venueId}
              onChange={(e) => setVenueId(e.target.value)}
            >
              {VENUES.map((v) => (
                <option key={v} value={v}>
                  {v.replace("_", " ")}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col text-sm">
            Crowd size
            <input
              type="number"
              min={1}
              max={50000}
              className="mt-1 w-28 rounded bg-slate-800 px-2 py-1"
              value={agentCount}
              onChange={(e) => setAgentCount(Number(e.target.value))}
            />
          </label>
          <label className="flex flex-col text-sm">
            Engine
            <select
              className="mt-1 rounded bg-slate-800 px-2 py-1"
              value={engine}
              onChange={(e) => setEngine(e.target.value as EngineName)}
            >
              {(hardware?.available_engines ?? ["sequential", "openmp", "cuda"]).map((e) => (
                <option key={e} value={e}>
                  {e}
                </option>
              ))}
            </select>
          </label>
          <button
            onClick={handleCreate}
            className="rounded bg-sky-600 px-4 py-1.5 text-sm font-medium hover:bg-sky-500"
          >
            Create Simulation
          </button>
        </div>
      )}

      {session && venue && (
        <div className="flex gap-6">
          <CrowdCanvas venue={venue} snapshot={snapshot} />
          <div className="w-80 shrink-0 space-y-4 text-sm">
            <div className="rounded border border-slate-800 bg-slate-900/40 p-3">
              <div className="mb-2 font-medium text-slate-300">Controls</div>
              <div className="flex gap-2 mb-2">
                <button onClick={() => handleControl("start")} className="flex-1 rounded bg-emerald-700 px-2 py-1 hover:bg-emerald-600">Start</button>
                <button onClick={() => handleControl("pause")} className="flex-1 rounded bg-amber-700 px-2 py-1 hover:bg-amber-600">Pause</button>
                <button onClick={() => handleControl("reset")} className="flex-1 rounded bg-slate-700 px-2 py-1 hover:bg-slate-600">Reset</button>
              </div>
              <label className="flex flex-col">
                Engine
                <select
                  className="mt-1 rounded bg-slate-800 px-2 py-1"
                  value={engine}
                  onChange={(e) => handleEngineSwitch(e.target.value as EngineName)}
                >
                  {(hardware?.available_engines ?? ["sequential", "openmp", "cuda"]).map((e) => (
                    <option key={e} value={e}>{e}</option>
                  ))}
                </select>
              </label>
            </div>

            <div className="rounded border border-slate-800 bg-slate-900/40 p-3">
              <div className="mb-2 font-medium text-slate-300">Emergency scenario</div>
              <div className="flex gap-2">
                <button onClick={handleAddFire} className="flex-1 rounded bg-red-800 px-2 py-1 hover:bg-red-700">Introduce fire (center)</button>
                <button onClick={handleClearHazards} className="flex-1 rounded bg-slate-700 px-2 py-1 hover:bg-slate-600">Clear</button>
              </div>
              <div className="mt-2 space-y-1">
                {venue.exits.map((ex, i) => (
                  <label key={i} className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={ex[6]}
                      onChange={(e) => handleToggleExit(i, e.target.checked)}
                    />
                    Block exit {i} (capacity {ex[5]})
                  </label>
                ))}
              </div>
            </div>

            <div className="rounded border border-slate-800 bg-slate-900/40 p-3">
              <div className="mb-2 font-medium text-slate-300">Live metrics</div>
              <div className="grid grid-cols-2 gap-1 text-slate-400">
                <span>WebSocket</span><span className={connected ? "text-emerald-400" : "text-red-400"}>{connected ? "connected" : "disconnected"}</span>
                <span>Engine</span><span className="text-slate-200">{snapshot?.engine ?? "-"}</span>
                <span>Step</span><span className="text-slate-200">{snapshot?.step ?? 0}</span>
                <span>Sim time</span><span className="text-slate-200">{snapshot?.sim_time.toFixed(2) ?? "0.00"}s</span>
                <span>Step time</span><span className="text-slate-200">{snapshot?.last_step_ms.toFixed(3) ?? "-"}ms</span>
                <span>Evacuated</span><span className="text-slate-200">{snapshot?.evacuated ?? 0}</span>
                <span>Remaining</span><span className="text-slate-200">{snapshot?.remaining ?? 0}</span>
                <span>Max density</span><span className="text-slate-200">{snapshot?.max_density.toFixed(2) ?? "0.00"}/m&sup2;</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
