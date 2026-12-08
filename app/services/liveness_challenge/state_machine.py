"""Temporal verifier for server-derived capture traces (not client telemetry)."""
import math
from statistics import median
from app.services.liveness_challenge.catalog import CHALLENGE_CATALOG


def evaluate_capture_trace(code, trace):
    spec = CHALLENGE_CATALOG[code]
    metric = spec['metric']
    hold_ms = {'BLINK': 0, 'OPEN_MOUTH': 160}.get(code, 300)
    details = {'metric': metric, 'required_hold_ms': hold_ms, 'phase': 'CALIBRATE_NEUTRAL'}
    def result(ok, reason):
        return ok, reason, details
    if len(trace) < 3:
        return result(False, 'INSUFFICIENT_TRACE')
    times = [s['t_ms'] for s in trace]
    values = [s[metric] for s in trace]
    if not all(math.isfinite(v) for v in times+values) or times[0]<0 or any(b<=a for a,b in zip(times,times[1:])):
        return result(False,'INVALID_TIMESTAMPS')
    if any(s['face_count'] != 1 for s in trace):
        return result(False,'INVALID_FACE_COUNT')
    baseline = median(values[:3])
    details['baseline'] = baseline
    if times[2]-times[0]<150 or any(b-a>500 for a,b in zip(times[:3],times[1:3])):
        return result(False,'NEUTRAL_NOT_STABLE')
    if metric in ('yaw','pitch'):
        if abs(baseline)>20 or max(values[:3])-min(values[:3])>5:
            return result(False,'NEUTRAL_NOT_STABLE')
        values = [v-baseline for v in values]
    elif max(values[:3])>spec['neutral_max']:
        return result(False,'NEUTRAL_NOT_STABLE')
    details['phase']='WAIT_FOR_MOVEMENT'
    details['peak']=min(values) if spec['direction']=='negative' else max(values)
    details['values']=values
    details['relative_value']=values[-1]
    details['signed_target']=spec['threshold'] * (-1 if spec['direction']=='negative' else 1)
    start=None; count=0; held=False
    for i in range(3,len(values)):
        v,t=values[i],times[i]
        if t-times[i-1]>500:
            return result(False,'FRAME_GAP_TOO_LARGE')
        target=v<=-spec['threshold'] if spec['direction']=='negative' else v>=spec['threshold']
        neutral=abs(v)<=spec['neutral_max'] if metric in ('yaw','pitch') else v<=spec['neutral_max']
        if held:
            if neutral:
                details['phase']='COMPLETED'
                return result(True,'STEP_VERIFIED')
            continue
        if target:
            if start is None: start=t; count=0
            count+=1
            details.update(phase='HOLD_TARGET',hold_ms=t-start,valid_frames=count)
            if t-start>=hold_ms and count>= (1 if code=='BLINK' else 2):
                held=True; details['phase']='RETURN_TO_NEUTRAL'
        else:
            start=None; count=0; details['phase']='WAIT_FOR_MOVEMENT'
    return result(False,'RETURN_TO_NEUTRAL' if held else 'CHALLENGE_NOT_HELD')


def challenge_instruction(code, reason, details):
    spec = CHALLENGE_CATALOG[code]
    phase = details.get('phase')
    if reason == 'STEP_VERIFIED':
        return 'Movement confirmed.'
    if reason in ('NEUTRAL_NOT_STABLE', 'FRAME_GAP_TOO_LARGE', 'INSUFFICIENT_TRACE') or phase == 'CALIBRATE_NEUTRAL':
        return 'Look straight at the camera and relax your face.'
    if phase == 'RETURN_TO_NEUTRAL':
        return 'Good! Look straight at the camera and relax your face.'
    if phase == 'HOLD_TARGET':
        return 'Good! Keep holding that position.'
    value = details.get('relative_value', 0)
    if spec['metric'] in ('yaw', 'pitch'):
        signed = value * (-1 if spec['direction'] == 'negative' else 1)
        if signed < -spec['neutral_max']:
            return spec['instruction'] + ' (the opposite direction).'
        if signed > spec['neutral_max']:
            return spec['instruction'] + ' a little further.'
    return spec['instruction'] + '.'
