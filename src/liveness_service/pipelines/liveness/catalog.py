
from __future__ import annotations

import secrets
from typing import Any, Dict, List

GENERIC_SECURITY_MESSAGE = "We couldn't verify you. Please try again."

HEAD_TURN_CHALLENGES = ("TURN_LEFT", "TURN_RIGHT")
POSE_CHALLENGES = (*HEAD_TURN_CHALLENGES, "NOD_UP")
EXPRESSION_CHALLENGES = ("SMILE", "BLINK", "OPEN_MOUTH")
RELAXED_OTHER_OCCLUSION_CHALLENGES = ("OPEN_MOUTH", "TURN_LEFT", "TURN_RIGHT", "NOD_UP")


CHALLENGE_CATALOG: Dict[str, Dict[str, Any]] = {
    "TURN_LEFT": {
        "code": "TURN_LEFT",
        "instruction": "Turn your head slightly to the left",
        "short_label": "Turn left",
        "kind": "hold",
        "metric": "yaw",
        "direction": "negative",
        "threshold": 15.0,
        "neutral_max": 9.0,
        "hold_frames": 4,
    },
    "TURN_RIGHT": {
        "code": "TURN_RIGHT",
        "instruction": "Turn your head slightly to the right",
        "short_label": "Turn right",
        "kind": "hold",
        "metric": "yaw",
        "direction": "positive",
        "threshold": 15.0,
        "neutral_max": 9.0,
        "hold_frames": 4,
    },
    "SMILE": {
        "code": "SMILE",
        "instruction": "Give a natural smile",
        "short_label": "Smile",
        "kind": "hold",
        "metric": "smile",
        "direction": "positive",
        "threshold": 0.42,
        "neutral_max": 0.28,
        "hold_frames": 4,
    },
    "BLINK": {
        "code": "BLINK",
        "instruction": "Blink both eyes naturally",
        "short_label": "Blink",
        "kind": "pulse",
        "metric": "blink",
        "direction": "positive",
        "threshold": 0.42,
        "neutral_max": 0.25,
        "hold_frames": 1,
    },
    "NOD_UP": {
        "code": "NOD_UP",
        "instruction": "Tilt your head slightly upward",
        "short_label": "Look up",
        "kind": "hold",
        "metric": "pitch",
        "direction": "positive",
        "threshold": 10.0,
        "neutral_max": 7.0,
        "hold_frames": 4,
    },
    "OPEN_MOUTH": {
        "code": "OPEN_MOUTH",
        "instruction": "Open your mouth slightly, then close it",
        "short_label": "Open mouth",
        "kind": "pulse",
        "metric": "jaw_open",
        "direction": "positive",
        "threshold": 0.24,
        "neutral_max": 0.13,
        "hold_frames": 2,
    },
}


def pick_random_challenges(count: int = 3, rng: secrets.SystemRandom | None = None) -> List[str]:
    sys_rng = rng or secrets.SystemRandom()
    bounded = max(1, min(count, len(CHALLENGE_CATALOG)))
    if bounded == 3:
        # Always include left/right turns; randomize the optional third step and order.
        selected = ["TURN_LEFT", "TURN_RIGHT", sys_rng.choice(("NOD_UP", *EXPRESSION_CHALLENGES))]
        sys_rng.shuffle(selected)
        return selected
    selected: List[str] = []

    if bounded >= 2:
        selected.append(sys_rng.choice(POSE_CHALLENGES))
        selected.append(sys_rng.choice(EXPRESSION_CHALLENGES))

    remaining = [code for code in CHALLENGE_CATALOG if code not in selected]
    while len(selected) < bounded and remaining:
        pick = sys_rng.choice(remaining)
        selected.append(pick)
        remaining.remove(pick)

    sys_rng.shuffle(selected)
    return selected
