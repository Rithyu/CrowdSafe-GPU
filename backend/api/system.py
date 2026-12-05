from __future__ import annotations

import sys
import os
import platform

from fastapi import APIRouter

_NATIVE_DIR = os.path.join(os.path.dirname(__file__), "..", "core", "_native")
if _NATIVE_DIR not in sys.path:
    sys.path.insert(0, _NATIVE_DIR)

import crowdsafe_native as cn  # noqa: E402
from core.simulation_runtime import available_engines  # noqa: E402

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/hardware")
def hardware():
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cuda_available": cn.cuda_available(),
        "cuda_device_name": cn.cuda_device_name() if cn.cuda_available() else None,
        "available_engines": available_engines(),
    }
