"""CrowdSafe-GPU backend entrypoint. Run from inside backend/ with:
    uvicorn main:app --host 127.0.0.1 --port 8000 --reload
Binds to localhost only (section 23: "bind the local development application to
localhost by default").
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import system, simulation

app = FastAPI(title="CrowdSafe-GPU Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system.router)
app.include_router(simulation.router)


@app.get("/")
def root():
    return {"service": "CrowdSafe-GPU", "status": "running"}
