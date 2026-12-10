"""Adapter for existing server-derived MediaPipe movement metrics."""
from dataclasses import dataclass
from enum import Enum

class ChallengeType(Enum):
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    LOOK_UP = "look_up"
    LOOK_DOWN = "look_down"
    BLINK = "blink"
    SMILE = "smile"
    OPEN_MOUTH = "open_mouth"

@dataclass
class FaceMesh:
    left_eye_ar: float = 1.0
    right_eye_ar: float = 1.0
    smile_ratio: float = 0.0
    mouth_ar: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
