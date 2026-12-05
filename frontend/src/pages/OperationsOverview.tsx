import { useEffect, useState } from "react";
import { getHardware } from "../services/api";
import type { HardwareInfo } from "../types/simulation";

export function OperationsOverview() {
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getHardware().then(setHardware).catch((e) => setError(String(e)));
  }, []);

  return (
    <div className="p-6 text-slate-200">
      <h1 className="text-xl font-semibold mb-1">Operations Overview</h1>
      <p className="text-sm text-slate-400 mb-6">
        System status, reported live from the backend — not hardcoded.
      </p>

      {error && (
        <div className="rounded border border-red-700 bg-red-950/50 p-3 text-sm text-red-300">
          Backend unreachable: {error}. Start it with{" "}
          <code>uvicorn main:app --host 127.0.0.1 --port 8000</code> from the backend/ directory.
        </div>
      )}

      {hardware && (
        <div className="grid max-w-2xl grid-cols-2 gap-3 text-sm">
          <StatCard label="CUDA available" value={hardware.cuda_available ? "Yes" : "No"} />
          <StatCard label="GPU" value={hardware.cuda_device_name ?? "—"} />
          <StatCard label="Platform" value={hardware.platform} />
          <StatCard label="Python" value={hardware.python_version} />
          <StatCard label="Engines reachable" value={hardware.available_engines.join(", ")} />
        </div>
      )}

      <div className="mt-8 rounded border border-slate-800 bg-slate-900/40 p-4 text-sm text-slate-400 max-w-2xl">
        This is an early vertical slice of CrowdSafe-GPU: the native CPU/OpenMP/CUDA
        simulation engine, a FastAPI backend, and this frontend. Video analysis,
        predictive congestion, multi-strategy optimization and reporting are not built
        yet — see <code>docs/PROGRESS.md</code> in the repository for exact status.
      </div>
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded border border-slate-800 bg-slate-900/40 p-3">
      <div className="text-slate-500">{label}</div>
      <div className="text-slate-100">{value}</div>
    </div>
  );
}
