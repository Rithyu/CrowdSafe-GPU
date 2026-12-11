import { useMemo, useState } from "react";
import { analyzeSyntheticVideo, analyzeUploadedVideo, controlSession, mediaUrl } from "../services/api";
import { useSimulationSocket } from "../hooks/useSimulationSocket";
import { CrowdCanvas } from "../visualizations/CrowdCanvas";
import type { EngineName } from "../types/simulation";
import type { AnalyzeVideoResponse } from "../types/video";

const VENUES = ["concert_hall", "shopping_mall", "university_building"] as const;

const DETECTION_LABEL: Record<AnalyzeVideoResponse["detection_mode"], string> = {
  yolo: "Real person detection (YOLOv8n)",
  motion: "Motion-blob heuristic (fallback)",
  synthetic_markers: "Synthetic marker detection (demo stand-in)",
};

const EXIT_COLORS = ["#4ade80", "#38bdf8", "#f472b6", "#fbbf24", "#a78bfa", "#fb923c"];

export function VideoScenario() {
  const [mode, setMode] = useState<"synthetic" | "upload">("synthetic");
  const [venueId, setVenueId] = useState<string>("shopping_mall");
  const [engine, setEngine] = useState<EngineName>("cuda");
  const [numPeople, setNumPeople] = useState(60);
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeVideoResponse | null>(null);
  const [running, setRunning] = useState(false);

  const { snapshot, connected } = useSimulationSocket(result?.session_id ?? null);

  const exitStats = useMemo(() => {
    if (!result) return [];
    const counts = snapshot?.exit_evacuated_counts ?? result.venue.exits.map(() => 0);
    const totalEvacuated = counts.reduce((a, b) => a + b, 0);
    return result.venue.exits.map(([id, , , , , capacity, blocked], i) => ({
      id,
      capacity,
      blocked,
      count: counts[i] ?? 0,
      share: totalEvacuated > 0 ? (counts[i] ?? 0) / totalEvacuated : 0,
      color: EXIT_COLORS[i % EXIT_COLORS.length],
    }));
  }, [result, snapshot]);

  async function handleAnalyze() {
    setError(null);
    setLoading(true);
    try {
      const res =
        mode === "synthetic"
          ? await analyzeSyntheticVideo(venueId, numPeople, engine)
          : await analyzeUploadedVideo(file as File, venueId, engine);
      setResult(res);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  async function handleControl(action: "start" | "pause" | "reset") {
    if (!result) return;
    await controlSession(result.session_id, action);
    setRunning(action === "start");
  }

  function reset() {
    setResult(null);
    setError(null);
    setRunning(false);
  }

  const isGif = result?.preview_url.endsWith(".gif");

  return (
    <div className="p-6 text-slate-200">
      <h1 className="text-xl font-semibold mb-1">Video-Driven Evacuation Scenario</h1>
      <p className="text-sm text-slate-400 mb-4 max-w-3xl">
        Upload footage of a venue (or generate a synthetic stand-in crowd video), the
        system estimates where people are from it, then runs the real simulation engine
        once per exit on/off combination against that observed crowd and recommends
        whichever configuration clears people fastest with the least crowding.
      </p>

      {error && <div className="mb-3 rounded border border-red-700 bg-red-950/50 p-2 text-sm text-red-300">{error}</div>}

      {!result && (
        <div className="max-w-xl space-y-4 rounded border border-slate-800 bg-slate-900/40 p-4">
          <div className="flex gap-2">
            <button
              onClick={() => setMode("synthetic")}
              className={`flex-1 rounded px-3 py-1.5 text-sm ${mode === "synthetic" ? "bg-sky-700" : "bg-slate-800 hover:bg-slate-700"}`}
            >
              Generate synthetic demo video
            </button>
            <button
              onClick={() => setMode("upload")}
              className={`flex-1 rounded px-3 py-1.5 text-sm ${mode === "upload" ? "bg-sky-700" : "bg-slate-800 hover:bg-slate-700"}`}
            >
              Upload my own video
            </button>
          </div>

          <label className="flex flex-col text-sm">
            Venue this footage represents
            <select
              className="mt-1 rounded bg-slate-800 px-2 py-1"
              value={venueId}
              onChange={(e) => setVenueId(e.target.value)}
            >
              {VENUES.map((v) => (
                <option key={v} value={v}>
                  {v.replace(/_/g, " ")}
                </option>
              ))}
            </select>
          </label>

          <label className="flex flex-col text-sm">
            Engine (live replay of the recommended plan)
            <select
              className="mt-1 rounded bg-slate-800 px-2 py-1"
              value={engine}
              onChange={(e) => setEngine(e.target.value as EngineName)}
            >
              <option value="cuda">cuda</option>
              <option value="openmp">openmp</option>
              <option value="sequential">sequential</option>
            </select>
          </label>

          {mode === "synthetic" ? (
            <label className="flex flex-col text-sm">
              Number of people in the synthetic crowd
              <input
                type="number"
                min={2}
                max={500}
                className="mt-1 w-32 rounded bg-slate-800 px-2 py-1"
                value={numPeople}
                onChange={(e) => setNumPeople(Number(e.target.value))}
              />
            </label>
          ) : (
            <label className="flex flex-col text-sm">
              Video file
              <input
                type="file"
                accept="video/*"
                className="mt-1 text-sm"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </label>
          )}

          <button
            onClick={handleAnalyze}
            disabled={loading || (mode === "upload" && !file)}
            className="w-full rounded bg-sky-600 px-4 py-2 text-sm font-medium hover:bg-sky-500 disabled:opacity-50"
          >
            {loading ? "Analyzing… (running the engine once per exit combination)" : "Analyze"}
          </button>
        </div>
      )}

      {result && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <div className="text-sm text-slate-400">
              Detection: <span className="text-slate-200">{DETECTION_LABEL[result.detection_mode]}</span>
              {" · "}
              {result.agent_count} people detected from {result.sampled_frames} sampled frames
            </div>
            <button onClick={reset} className="rounded bg-slate-700 px-3 py-1 text-sm hover:bg-slate-600">
              Analyze another video
            </button>
          </div>

          {result.detection_note && (
            <div className="rounded border border-amber-800 bg-amber-950/40 p-2 text-sm text-amber-300">
              {result.detection_note}
            </div>
          )}
          <div className="text-xs text-slate-500 max-w-3xl">{result.calibration_note}</div>

          <div className="flex gap-6">
            <div className="space-y-4">
              <div>
                <div className="mb-1 text-sm font-medium text-slate-300">Source video</div>
                {isGif ? (
                  <img src={mediaUrl(result.preview_url)} alt="crowd preview" className="rounded border border-slate-800" />
                ) : (
                  <video
                    src={mediaUrl(result.preview_url)}
                    controls
                    className="max-w-sm rounded border border-slate-800"
                  />
                )}
              </div>

              <div>
                <div className="mb-1 text-sm font-medium text-slate-300">Recommended plan — live replay</div>
                <CrowdCanvas venue={result.venue} snapshot={snapshot} width={520} height={360} />
                <div className="mt-2 flex gap-2">
                  <button onClick={() => handleControl("start")} className="rounded bg-emerald-700 px-3 py-1 text-sm hover:bg-emerald-600">Start</button>
                  <button onClick={() => handleControl("pause")} className="rounded bg-amber-700 px-3 py-1 text-sm hover:bg-amber-600">Pause</button>
                  <button onClick={() => handleControl("reset")} className="rounded bg-slate-700 px-3 py-1 text-sm hover:bg-slate-600">Reset</button>
                  <span className={`self-center text-xs ${connected ? "text-emerald-400" : "text-red-400"}`}>
                    {connected ? "connected" : "disconnected"}
                  </span>
                  {running && <span className="self-center text-xs text-slate-400">step {snapshot?.step ?? 0}</span>}
                </div>
              </div>

              <div className="rounded border border-slate-800 bg-slate-900/40 p-3">
                <div className="mb-2 text-sm font-medium text-slate-300">
                  Who left through which exit {snapshot ? "(live)" : "(not started yet)"}
                </div>
                <div className="mb-2 flex h-4 w-full overflow-hidden rounded bg-slate-950">
                  {exitStats.map((e) =>
                    e.share > 0 ? (
                      <div key={e.id} style={{ width: `${e.share * 100}%`, backgroundColor: e.color }} title={`Exit ${e.id}: ${e.count}`} />
                    ) : null
                  )}
                </div>
                <table className="w-full text-xs">
                  <thead className="text-slate-400">
                    <tr className="border-b border-slate-800">
                      <th className="py-1 text-left">Exit</th>
                      <th className="py-1 text-right">Status</th>
                      <th className="py-1 text-right">Capacity</th>
                      <th className="py-1 text-right">Evacuated</th>
                      <th className="py-1 text-right">Share</th>
                    </tr>
                  </thead>
                  <tbody>
                    {exitStats.map((e) => (
                      <tr key={e.id} className="border-b border-slate-900 text-slate-300">
                        <td className="py-1">
                          <span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ backgroundColor: e.color }} />
                          Exit {e.id}
                        </td>
                        <td className="py-1 text-right">{e.blocked ? "blocked" : "open"}</td>
                        <td className="py-1 text-right">{e.capacity}/s</td>
                        <td className="py-1 text-right">{e.count}</td>
                        <td className="py-1 text-right">{(e.share * 100).toFixed(0)}%</td>
                      </tr>
                    ))}
                    <tr className="text-slate-400">
                      <td className="py-1" colSpan={3}>
                        Total evacuated / remaining
                      </td>
                      <td className="py-1 text-right">{snapshot?.evacuated ?? 0}</td>
                      <td className="py-1 text-right">{snapshot?.remaining ?? result.agent_count}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div className="flex-1 overflow-auto">
              <div className="mb-1 text-sm font-medium text-slate-300">
                Exit configurations ranked (best first — this is what "most viable" is based on)
              </div>
              <table className="w-full text-xs">
                <thead className="text-slate-400">
                  <tr className="border-b border-slate-800">
                    <th className="py-1 text-left">#</th>
                    <th className="py-1 text-left">Open exits</th>
                    <th className="py-1 text-right">Cleared?</th>
                    <th className="py-1 text-right">Time to clear</th>
                    <th className="py-1 text-right">Evacuated</th>
                    <th className="py-1 text-right">Remaining</th>
                    <th className="py-1 text-right">Peak density</th>
                  </tr>
                </thead>
                <tbody>
                  {result.results.map((r, i) => (
                    <tr
                      key={i}
                      className={`border-b border-slate-900 ${i === result.recommended_index ? "bg-emerald-950/40 text-emerald-200" : "text-slate-300"}`}
                    >
                      <td className="py-1">{i === result.recommended_index ? "★" : i + 1}</td>
                      <td className="py-1">{r.open_exits.join(", ")}</td>
                      <td className="py-1 text-right">{r.cleared ? "yes" : "no"}</td>
                      <td className="py-1 text-right">{r.sim_time.toFixed(1)}s</td>
                      <td className="py-1 text-right">{r.evacuated}</td>
                      <td className="py-1 text-right">{r.remaining}</td>
                      <td className="py-1 text-right">{r.peak_max_density.toFixed(1)}/m²</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
