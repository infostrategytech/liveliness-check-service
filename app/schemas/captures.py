from typing import Any
from pydantic import BaseModel, Field, AwareDatetime


class DeviceInformation(BaseModel):
    model: str
    os: str
    app_version: str


class DeviceSignals(BaseModel):
    emulator: bool
    rooted: bool
    debugger: bool
    virtual_camera: bool


class CaptureMetadata(BaseModel):
    package_id: str = Field(min_length=1, max_length=128)
    kyc_session_id: str = Field(min_length=1, max_length=128)
    captured_at: AwareDatetime
    frame_sha256: list[str] = Field(min_length=1, max_length=271)
    challenge_id: str | None = None
    device: DeviceInformation
    device_signals: DeviceSignals
    telemetry: dict[str, Any]
