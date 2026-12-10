"""OpenBiometrics-compatible absolute yaw action detection (not a liveness verdict)."""
import math

def detect_head_turn(code: str, yaw: float) -> tuple[bool, float]:
    if code not in ("TURN_LEFT", "TURN_RIGHT"):
        raise ValueError("Unknown head turn")
    if not math.isfinite(yaw):
        return False, 0.0
    signed = -yaw if code == "TURN_LEFT" else yaw
    return (True, min(1.0, (signed - 15.0) / 30.0)) if signed > 15.0 else (False, 0.0)
