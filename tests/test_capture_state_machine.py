from app.services.liveness_challenge.state_machine import evaluate_capture_trace


def trace(values, metric='pitch', gap=100):
    return [{'t_ms':i*gap,'face_count':1,metric:v} for i,v in enumerate(values)]


def test_relative_pose_and_return():
    assert evaluate_capture_trace('NOD_UP',trace([-8]*3+[7]*4+[-8]))[0]
    assert not evaluate_capture_trace('NOD_UP',trace([-8]*3+[7]*4))[0]


def test_insufficient_hold():
    assert not evaluate_capture_trace('NOD_UP',trace([0]*3+[15]*2+[0]))[0]


def test_gap():
    assert not evaluate_capture_trace('NOD_UP',trace([0]*3+[15]*4+[0],gap=600))[0]


def test_blink():
    assert evaluate_capture_trace('BLINK',trace([.05]*3+[.8,.05], 'blink'))[0]


def test_bad_baseline():
    assert not evaluate_capture_trace('NOD_UP',trace([0,15,0]+[15]*4+[0]))[0]
