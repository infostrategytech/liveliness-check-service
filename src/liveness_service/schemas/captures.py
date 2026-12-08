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
    """Evidence for an active challenge package.

    groups (server-derived, preferred): per challenge, the capture timestamps in ms of its frames. step_frames
    then carries every frame of every group, in order, and the server measures the movement itself.
    neutral_box, step_boxes, steps (legacy client traces): one step frame per challenge plus device-measured
    traces; accepted only when LIVENESS_ALLOW_CLIENT_TRACES=true.
    """

    groups: list[list[float]] | None = Field(default=None, max_length=6)
    # Streaming: send one challenge's frames as soon as it is done (step_index set, one group, no neutral_frame
    # file needed). The server measures it at once and answers STEP_ACCEPTED or STEP_RETRY. The final package
    # then sends an empty group for every accepted step.
    step_index: int | None = Field(default=None, ge=0, le=5)
    neutral_box: dict[str, float] | None = None
    step_boxes: list[dict[str, float] | None] = Field(default_factory=list, max_length=6)
    steps: list[dict[str, Any]] = Field(default_factory=list, max_length=6)


class CaptureMetadata(BaseModel):
    """One capture package. challenge_id null = passive check on neutral_frame; set = answer to that challenge."""

    package_id: str = Field(min_length=1, max_length=128)
    kyc_session_id: str = Field(min_length=1, max_length=128)
    captured_at: AwareDatetime
    frame_sha256: list[str] = Field(min_length=1, max_length=541)  # neutral + frames; settings cap the count
    challenge_id: str | None = Field(default=None, max_length=128)
    challenge_nonce: str | None = Field(default=None, max_length=128)
    challenge_evidence: ChallengeEvidence | None = None
    device: DeviceInformation
    device_signals: DeviceSignals
    telemetry: dict[str, Any]
