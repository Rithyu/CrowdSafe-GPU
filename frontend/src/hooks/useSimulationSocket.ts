import { useEffect, useRef, useState } from "react";
import { WS_BASE } from "../services/api";
import type { StateSnapshot } from "../types/simulation";

export function useSimulationSocket(sessionId: string | null) {
  const [snapshot, setSnapshot] = useState<StateSnapshot | null>(null);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    const ws = new WebSocket(`${WS_BASE}/api/simulation/sessions/${sessionId}/stream`);
    wsRef.current = ws;

    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onerror = () => setConnected(false);
    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data) as StateSnapshot;
      setSnapshot(data);
    };

    return () => {
      ws.close();
      wsRef.current = null;
    };
  }, [sessionId]);

  return { snapshot, connected };
}
