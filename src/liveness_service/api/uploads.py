"""Shared request helpers for image uploads."""
from __future__ import annotations

from typing import Optional

from fastapi import HTTPException, UploadFile

from liveness_service.core.types import FaceBox


async def read_image(upload: UploadFile, limit: int, name: str = "Image") -> bytes:
    data = await upload.read(limit + 1)
    if not data:
        raise HTTPException(400, f"{name} is empty")
    if len(data) > limit:
        raise HTTPException(413, f"{name} exceeds maximum upload limit")
    return data


def parse_face_box(x: Optional[float], y: Optional[float], w: Optional[float], h: Optional[float]) -> Optional[FaceBox]:
    vals = (x, y, w, h)
    if all(v is None for v in vals):
        return None
    if any(v is None for v in vals):
        raise HTTPException(400, "Provide all four face box values")
    if w <= 0 or h <= 0:
        raise HTTPException(400, "Face box dimensions must be positive")
    return FaceBox(x=x, y=y, width=w, height=h)
