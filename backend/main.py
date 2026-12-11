"""CrowdSafe-GPU backend entrypoint. Run from inside backend/ with:
    uvicorn main:app --host 127.0.0.1 --port 8000 --reload
Binds to localhost only (section 23: "bind the local development application to
localhost by default").
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api import system, simulation, video

app = FastAPI(title="CrowdSafe-GPU Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system.router)
app.include_router(simulation.router)
app.include_router(video.router)

# Serves uploaded/generated videos back to the frontend for preview playback
# (section 23: localhost-only dev server — this directory holds no user data beyond
# whatever clip was just analyzed in this dev session).
_VIDEOS_DIR = os.path.join(os.path.dirname(__file__), "storage", "videos")
os.makedirs(_VIDEOS_DIR, exist_ok=True)
app.mount("/media/videos", StaticFiles(directory=_VIDEOS_DIR), name="videos")


@app.get("/")
def root():
    return {"service": "CrowdSafe-GPU", "status": "running"}
