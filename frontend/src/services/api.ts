import type { CreateSessionResponse, EngineName, HardwareInfo } from "../types/simulation";

const API_BASE = "http://127.0.0.1:8000";
export const WS_BASE = "ws://127.0.0.1:8000";

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`${path} failed: ${res.status} ${detail}`);
  }
  return res.json() as Promise<T>;
}

export async function getHardware(): Promise<HardwareInfo> {
  const res = await fetch(`${API_BASE}/api/system/hardware`);
  if (!res.ok) throw new Error("failed to fetch hardware info");
  return res.json();
}

export async function createSession(
  venueId: string,
  agentCount: number,
  engine: EngineName,
  seed = 42
): Promise<CreateSessionResponse> {
  return postJson<CreateSessionResponse>("/api/simulation/sessions", {
    venue_id: venueId,
    agent_count: agentCount,
    engine,
    seed,
  });
}

export async function controlSession(sessionId: string, action: "start" | "pause" | "reset") {
  return postJson(`/api/simulation/sessions/${sessionId}/control`, { action });
}

export async function switchEngine(sessionId: string, engine: EngineName) {
  return postJson(`/api/simulation/sessions/${sessionId}/engine`, { engine });
}

export async function setExitBlocked(sessionId: string, exitIndex: number, blocked: boolean) {
  return postJson(`/api/simulation/sessions/${sessionId}/exit`, { exit_index: exitIndex, blocked });
}

export async function addHazard(sessionId: string, x: number, y: number, radius = 2.0, intensity = 1.0) {
  return postJson(`/api/simulation/sessions/${sessionId}/hazard`, { x, y, radius, intensity });
}

export async function clearHazards(sessionId: string) {
  return postJson(`/api/simulation/sessions/${sessionId}/hazard/clear`, {});
}

export async function deleteSession(sessionId: string) {
  await fetch(`${API_BASE}/api/simulation/sessions/${sessionId}`, { method: "DELETE" });
}
