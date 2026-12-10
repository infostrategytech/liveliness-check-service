"""OpenBiometrics action detection over validated server-derived traces."""
import math
from .catalog import SERVER_CHALLENGE_CATALOG as CHALLENGE_CATALOG
from .action_detector import ActionDetector
from .action_types import ChallengeType, FaceMesh

_DETECTOR = ActionDetector()

def evaluate_capture_trace(code, trace):
    spec = CHALLENGE_CATALOG[code]
    metric = spec['metric']
    details = {'metric': metric, 'phase': 'WAIT_FOR_MOVEMENT', 'confidence': 0.0}
    if len(trace) < 3:
        return False, 'INSUFFICIENT_TRACE', details
    times = [s['t_ms'] for s in trace]
    values = [s[metric] for s in trace]
    if not all(math.isfinite(v) for v in times + values) or times[0] < 0 or any(b <= a for a,b in zip(times,times[1:])):
        return False, 'INVALID_TIMESTAMPS', details
    if any(b-a > 500 for a,b in zip(times,times[1:])):
        return False, 'FRAME_GAP_TOO_LARGE', details
    if any(s['face_count'] != 1 for s in trace):
        return False, 'INVALID_FACE_COUNT', details
    action = ChallengeType.LOOK_UP if code == 'NOD_UP' else ChallengeType[code]
    details.update(values=values, relative_value=values[-1], baseline=values[0])
    # Require evidence of movement rather than a static expression or pose.
    # No previous hold-duration, neutral calibration or return-to-neutral gate.
    for i, v in enumerate(values[1:], 1):
        mesh = FaceMesh()
        if code == 'BLINK':
            mesh.left_eye_ar = mesh.right_eye_ar = v
            changed = any(x >= .22 for x in values[:i])
        elif code == 'SMILE':
            mesh.smile_ratio = v
            changed = v - min(values[:i]) >= .035
        elif code == 'OPEN_MOUTH':
            mesh.mouth_ar = v
            changed = any(x <= .6 for x in values[:i])
        elif metric == 'yaw':
            mesh.head_yaw = v
            changed = any(abs(x) <= 9 for x in values[:i])
        else:
            mesh.head_pitch = v
            changed = any(abs(x) <= 7 for x in values[:i])
        passed, confidence = _DETECTOR.check(mesh, action)
        if passed and changed:
            details.update(phase='COMPLETED', confidence=confidence, matched_index=i)
            return True, 'STEP_VERIFIED', details
    return False, 'CHALLENGE_NOT_HELD', details

def challenge_instruction(code, reason, details):
    if reason == 'STEP_VERIFIED':
        return 'Movement confirmed.'
    if reason in ('INSUFFICIENT_TRACE', 'FRAME_GAP_TOO_LARGE'):
        return 'Look straight at the camera and try again.'
    return CHALLENGE_CATALOG[code]['instruction'] + '.'
