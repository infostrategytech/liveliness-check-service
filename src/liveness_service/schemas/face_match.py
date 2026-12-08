"""Backend <-> AI service contract for POST /v1/face-match (spec v1.1, section 6.3 and 6.4)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import AwareDatetime, BaseModel, Field


class IdDocument(BaseModel):
    type: Literal["BVN", "NIN"]
    photo_base64: Optional[str] = Field(default=None, description="Null when the provider returned no photo")
    provider: str = Field(min_length=1, max_length=64)
    fetched_at: AwareDatetime


class FaceMatchRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    kyc_session_id: str = Field(min_length=1, max_length=128)
    liveness_session_id: str = Field(min_length=1, max_length=128)
    capture_ref: str = Field(min_length=1, max_length=512)
    capture_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    id_document: IdDocument
    threshold: float = Field(ge=-1.0, le=1.0)
    threshold_version: str = Field(min_length=1, max_length=64)


class ImageQualityOut(BaseModel):
    ok: bool
    sub_reason: Optional[str] = None
    note: Optional[str] = None


class FaceMatchQuality(BaseModel):
    selfie: Optional[ImageQualityOut] = None
    id_photo: Optional[ImageQualityOut] = None


class FaceMatchResponse(BaseModel):
    request_id: str
    status: Literal["COMPLETED", "ERROR"]
    reason_code: str
    similarity_score: Optional[float]
    threshold_applied: float
    threshold_version: str
    quality: FaceMatchQuality
    model_version: str
    signature: str
