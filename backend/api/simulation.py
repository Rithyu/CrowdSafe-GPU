from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from core.simulation_runtime import manager
from schemas.simulation import (
    CreateSessionRequest,
    CreateSessionResponse,
    ControlRequest,
    SwitchEngineRequest,
    ExitControlRequest,
    HazardRequest,
)

router = APIRouter(prefix="/api/simulation", tags=["simulation"])

# Simulation step rate and the rate state is broadcast to connected WebSocket clients
# are intentionally the same loop in this first slice (one step -> one broadcast). The
# spec's "throttle visualization updates independently of simulation updates" (section
# 18) is a decoupling this vertical slice does not need yet at these agent counts; the
# TODO to decouple is tracked in docs/PROGRESS.md rather than built speculatively now.
STEP_INTERVAL_SECONDS = 1.0 / 20.0


@router.post("/sessions", response_model=CreateSessionResponse)
def create_session(req: CreateSessionRequest):
    try:
        session = manager.create(req.venue_id, req.agent_count, req.engine, req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return CreateSessionResponse(
        session_id=session.id,
        venue=session.venue_dict(),
        engine=session.engine_name,
        agent_count=session.agent_count,
    )


@router.post("/sessions/{session_id}/control")
def control_session(session_id: str, req: ControlRequest):
    session = manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if req.action == "start":
        session.running = True
    elif req.action == "pause":
        session.running = False
    elif req.action == "reset":
        session.reset()
    return {"ok": True, "running": session.running}


@router.post("/sessions/{session_id}/engine")
def switch_engine(session_id: str, req: SwitchEngineRequest):
    session = manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    try:
        session.switch_engine(req.engine)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "engine": session.engine_name}


@router.post("/sessions/{session_id}/exit")
def set_exit(session_id: str, req: ExitControlRequest):
    session = manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    session.set_exit_blocked(req.exit_index, req.blocked)
    return {"ok": True}


@router.post("/sessions/{session_id}/hazard")
def add_hazard(session_id: str, req: HazardRequest):
    session = manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    session.set_hazard(req.x, req.y, req.radius, req.intensity)
    return {"ok": True}


@router.post("/sessions/{session_id}/hazard/clear")
def clear_hazards(session_id: str):
    session = manager.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    session.clear_hazards()
    return {"ok": True}


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    manager.delete(session_id)
    return {"ok": True}


@router.websocket("/sessions/{session_id}/stream")
async def stream_session(websocket: WebSocket, session_id: str):
    session = manager.get(session_id)
    if session is None:
        await websocket.close(code=4404)
        return
    await websocket.accept()
    try:
        while True:
            if session.running:
                await asyncio.get_event_loop().run_in_executor(None, session.step)
            snapshot = session.snapshot()
            await websocket.send_text(json.dumps(snapshot))
            await asyncio.sleep(STEP_INTERVAL_SECONDS)
    except WebSocketDisconnect:
        pass
