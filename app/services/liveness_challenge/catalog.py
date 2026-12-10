
from __future__ import annotations

import secrets
from typing import Any, Dict, List


GENERIC_SECURITY_MESSAGE = "We couldn't verify you. Please try again."

POSE_CHALLENGES = ("TURN_LEFT", "TURN_RIGHT", "NOD_UP")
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
    # Adapted from OpenBiometrics ChallengeSequence: avoid consecutive
    # similar actions; retain cryptographic randomness and unique actions.
    remaining = list(CHALLENGE_CATALOG)
    selected = []
    similar = {"TURN_LEFT", "TURN_RIGHT"}
    while len(selected) < bounded:
        candidates = [c for c in remaining if not (selected and selected[-1] in similar and c in similar)]
        choice = sys_rng.choice(candidates or remaining)
        selected.append(choice)
        remaining.remove(choice)
    return selected


# Server-derived geometry thresholds adapted from OpenBiometrics.
# Legacy client telemetry retains its original catalog.
SERVER_CHALLENGE_CATALOG = {code: dict(spec) for code, spec in CHALLENGE_CATALOG.items()}
SERVER_CHALLENGE_CATALOG['BLINK'].update(direction='below', threshold=0.20, neutral_min=0.22)
SERVER_CHALLENGE_CATALOG['SMILE'].update(threshold=0.42, neutral_delta=0.035)
SERVER_CHALLENGE_CATALOG['NOD_UP'].update(direction='negative')

SERVER_CHALLENGE_CATALOG['OPEN_MOUTH'].update(metric='mar', threshold=0.6, neutral_max=0.6, instruction='Open your mouth')
for _spec in SERVER_CHALLENGE_CATALOG.values():
    _spec['hold_frames'] = 1
