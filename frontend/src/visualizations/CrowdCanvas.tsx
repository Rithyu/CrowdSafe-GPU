import { useEffect, useRef, useState } from "react";
import { Application, Container, Graphics, Text } from "pixi.js";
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
  const labelLayerRef = useRef<Container | null>(null);
  const agentLayerRef = useRef<Graphics | null>(null);
  const scaleRef = useRef(1);
  // Pixi's app.init() is async; the static-geometry effect below used to depend only
  // on [venue, width, height], which (since venue is set once and rarely changes)
  // often fired *before* app.init() resolved and staticLayerRef was still null — so it
  // silently skipped drawing walls/exits/obstacles forever, while the agent-layer
  // effect "worked" only by accident (it reruns on every websocket snapshot, so it
  // eventually hit a non-null ref). `ready` makes the static draw retry once the
  // layers genuinely exist.
  const [ready, setReady] = useState(false);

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
      const labelLayer = new Container();
      const agentLayer = new Graphics();
      app.stage.addChild(staticLayer);
      app.stage.addChild(labelLayer);
      app.stage.addChild(agentLayer);
      staticLayerRef.current = staticLayer;
      labelLayerRef.current = labelLayer;
      agentLayerRef.current = agentLayer;
      setReady(true);
    })();

    return () => {
      destroyed = true;
      appRef.current?.destroy(true);
      appRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Redraw static geometry when venue changes (or once the Pixi app finishes
  // initializing, via `ready`).
  useEffect(() => {
    const layer = staticLayerRef.current;
    const labelLayer = labelLayerRef.current;
    if (!layer || !labelLayer) return;
    const scale = Math.min(width / venue.width, height / venue.height) * 0.92;
    scaleRef.current = scale;
    const ox = (width - venue.width * scale) / 2;
    const oy = (height - venue.height * scale) / 2;
    const tx = (x: number) => ox + x * scale;
    const ty = (y: number) => oy + y * scale;

    layer.clear();
    labelLayer.removeChildren();

    for (const [x1, y1, x2, y2] of venue.walls) {
      layer.moveTo(tx(x1), ty(y1)).lineTo(tx(x2), ty(y2)).stroke({ width: 3, color: 0x64748b });
    }
    for (const [x, y, radius] of venue.obstacles) {
      layer.circle(tx(x), ty(y), radius * scale).fill({ color: 0x334155 });
    }

    const cx = venue.width / 2;
    const cy = venue.height / 2;
    venue.exits.forEach(([, x1, y1, x2, y2, capacity, blocked], idx) => {
      const color = blocked ? 0xf87171 : 0x4ade80;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      // Outward normal (away from the venue's center) so the arrowhead and label sit
      // on the correct side of the door rather than guessing from wall orientation.
      let nx = mx - cx;
      let ny = my - cy;
      const nlen = Math.hypot(nx, ny) || 1;
      nx /= nlen;
      ny /= nlen;

      // Thick, bright door segment — the main "which exits are open/blocked" cue.
      layer.moveTo(tx(x1), ty(y1)).lineTo(tx(x2), ty(y2)).stroke({ width: 9, color });

      // A small arrowhead pointing out through the door, reinforcing egress direction.
      const tipX = mx + nx * 1.4, tipY = my + ny * 1.4;
      const baseLX = mx - ny * 0.6, baseLY = my + nx * 0.6;
      const baseRX = mx + ny * 0.6, baseRY = my - nx * 0.6;
      layer
        .moveTo(tx(tipX), ty(tipY))
        .lineTo(tx(baseLX), ty(baseLY))
        .lineTo(tx(baseRX), ty(baseRY))
        .closePath()
        .fill({ color });

      const label = new Text({
        text: `Exit ${idx}${blocked ? " (blocked)" : ""} · cap ${capacity}`,
        style: { fontSize: 12, fontWeight: "700", fill: color },
      });
      label.anchor.set(0.5, 0.5);
      label.position.set(tx(mx + nx * 3), ty(my + ny * 3));
      labelLayer.addChild(label);
    });

    for (const [, hx, hy, hr, , active] of venue.hazards) {
      if (!active) continue;
      layer.circle(tx(hx), ty(hy), hr * scale).fill({ color: 0xf59e0b, alpha: 0.25 });
    }
  }, [venue, width, height, ready]);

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
