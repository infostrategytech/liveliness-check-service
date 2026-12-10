"""Local active capture adapter. Derive challenge traces from uploaded pixels."""
import logging

logger = logging.getLogger("uvicorn.error")

class ChallengeEvidenceError(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics

from app.services.liveness_challenge.catalog import CHALLENGE_CATALOG
from app.services.liveness_challenge.state_machine import evaluate_capture_trace
from app.services.liveness_challenge.movement_metrics import measure
from app.utils.image_processing import decode_camera_frame


def derive_evidence(service, neutral, groups, codes, debug=False):
    base = service.analyze(decode_camera_frame(neutral))
    if base['status'] != 'OK':
        raise ValueError('Neutral frame unsuitable: ' + base['reason_code'])
    telemetry = {'neutral_box': base['face']['box'], 'step_boxes': [], 'steps': []}
    selected = []
    for code, group in zip(codes, groups):
        spec = CHALLENGE_CATALOG[code]
        trace, candidates = [], []
        for timestamp, data in group:
            a = service.analyze(decode_camera_frame(data))
            if a['status'] != 'OK':
                raise ValueError('Challenge frame unsuitable: ' + a['reason_code'])
            sample = {'t_ms': timestamp, **measure(a)}
            trace.append(sample)
            candidates.append((sample[spec['metric']], data, a['face']['box']))
        ok, reason, details = evaluate_capture_trace(code, trace)
        diagnostics = {'code': code, 'reason': reason, **details,
                       'values': [round(s[spec['metric']], 3) for s in trace],
                       'threshold': spec['threshold'], 'direction': spec['direction']}
        if debug:
            logger.info('Active challenge: %s', diagnostics)
        if not ok:
            raise ChallengeEvidenceError(code + ': ' + reason, diagnostics)
        _, data, box = (min if spec['direction'] == 'negative' else max)(candidates, key=lambda c: c[0])
        selected.append(data)
        telemetry['step_boxes'].append(box)
        telemetry['steps'].append({'code': code, 'trace': trace})
    return selected, telemetry, base
