from typing import Any

from pydantic import AwareDatetime, BaseModel, Field


class DeviceInformation(BaseModel):
    model: str
    os: str
    app_version: str


class DeviceSignals(BaseModel):
    emulator: bool
    rooted: bool
    debugger: bool
    virtual_camera: bool


class ChallengeEvidence(BaseModel):
    """Client-supplied frame timestamps and optional legacy traces."""

    groups: list[list[float]] | None = Field(default=None, max_length=6)
    # Set for an individual streamed challenge upload.
    step_index: int | None = Field(default=None, ge=0, le=5)
    neutral_box: dict[str, float] | None = None
    step_boxes: list[dict[str, float] | None] = Field(default_factory=list, max_length=6)
    steps: list[dict[str, Any]] = Field(default_factory=list, max_length=6)


class CaptureMetadata(BaseModel):
    """Metadata for one passive check or active challenge submission."""

    package_id: str = Field(min_length=1, max_length=128)
    kyc_session_id: str = Field(min_length=1, max_length=128)
    captured_at: AwareDatetime
    frame_sha256: list[str] = Field(min_length=1, max_length=541)  # neutral + frames; settings cap the count
    challenge_id: str | None = Field(default=None, max_length=128)
    attempt_nonce: str | None = Field(default=None, max_length=128)
    challenge_nonce: str | None = Field(default=None, max_length=128)
    challenge_evidence: ChallengeEvidence | None = None
    device: DeviceInformation
    device_signals: DeviceSignals
    telemetry: dict[str, Any]
