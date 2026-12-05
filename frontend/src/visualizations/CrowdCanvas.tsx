import { useEffect, useRef } from "react";
import { Application, Graphics } from "pixi.js";
import type { StateSnapshot, VenueGeometry } from "../types/simulation";

interface Props {
  venue: VenueGeometry;
  snapshot: StateSnapshot | null;
  width?: number;
  height?: number;
}

// Renders the venue geometry once (walls/exits/obstacles don't change every frame,
// except exit blocked-state and hazards, redrawn on venue prop change) and the agent
// layer every snapshot. Agent count in this slice is bounded to a few thousand, so a
// redrawn Graphics per frame is fine; at the spec's upper target (50k-100k agents) this
// would need batched point sprites instead — tracked as a follow-up, not built here.
export function CrowdCanvas({ venue, snapshot, width = 960, height = 640 }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const appRef = useRef<Application | null>(null);
  const staticLayerRef = useRef<Graphics | null>(null);
  const agentLayerRef = useRef<Graphics | null>(null);
  const scaleRef = useRef(1);

  useEffect(() => {
    let destroyed = false;
    const app = new Application();
    (async () => {
      await app.init({ width, height, backgroundColor: 0x0b0f14, antialias: true });
      if (destroyed) {
        app.destroy(true);
        return;
      }
      containerRef.current?.appendChild(app.canvas);
      appRef.current = app;

      const staticLayer = new Graphics();
      const agentLayer = new Graphics();
      app.stage.addChild(staticLayer);
      app.stage.addChild(agentLayer);
      staticLayerRef.current = staticLayer;
      agentLayerRef.current = agentLayer;
    })();

    return () => {
      destroyed = true;
      appRef.current?.destroy(true);
      appRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Redraw static geometry when venue changes.
  useEffect(() => {
    const layer = staticLayerRef.current;
    if (!layer) return;
    const scale = Math.min(width / venue.width, height / venue.height) * 0.92;
    scaleRef.current = scale;
    const ox = (width - venue.width * scale) / 2;
    const oy = (height - venue.height * scale) / 2;
    const tx = (x: number) => ox + x * scale;
    const ty = (y: number) => oy + y * scale;

    layer.clear();
    for (const [x1, y1, x2, y2] of venue.walls) {
      layer.moveTo(tx(x1), ty(y1)).lineTo(tx(x2), ty(y2)).stroke({ width: 3, color: 0x64748b });
    }
    for (const [x, y, radius] of venue.obstacles) {
      layer.circle(tx(x), ty(y), radius * scale).fill({ color: 0x334155 });
    }
    for (const [, x1, y1, x2, y2, , blocked] of venue.exits) {
      layer
        .moveTo(tx(x1), ty(y1))
        .lineTo(tx(x2), ty(y2))
        .stroke({ width: 6, color: blocked ? 0xef4444 : 0x22c55e });
    }
    for (const [, hx, hy, hr, , active] of venue.hazards) {
      if (!active) continue;
      layer.circle(tx(hx), ty(hy), hr * scale).fill({ color: 0xf59e0b, alpha: 0.25 });
    }
  }, [venue, width, height]);

  // Redraw agents on every snapshot.
  useEffect(() => {
    const layer = agentLayerRef.current;
    if (!layer || !snapshot) return;
    const scale = scaleRef.current;
    const ox = (width - venue.width * scale) / 2;
    const oy = (height - venue.height * scale) / 2;
    const tx = (x: number) => ox + x * scale;
    const ty = (y: number) => oy + y * scale;

    layer.clear();
    const { pos_x, pos_y, radius, evacuated } = snapshot.agents;
    for (let i = 0; i < pos_x.length; i++) {
      if (evacuated[i]) continue;
      layer.circle(tx(pos_x[i]), ty(pos_y[i]), Math.max(1.5, radius[i] * scale)).fill({ color: 0x38bdf8 });
    }
  }, [snapshot, venue, width, height]);

  return <div ref={containerRef} className="inline-block rounded border border-slate-800" />;
}
