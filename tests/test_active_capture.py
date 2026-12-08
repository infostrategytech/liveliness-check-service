from unittest.mock import Mock
import pytest
from app.services.capture_verification import active
from app.services.liveness_challenge.session_store import SessionStore


def test_server_derived_smile(monkeypatch):
    monkeypatch.setattr(active, 'decode_camera_frame', lambda data: data)
    service = Mock()
    def assess(data):
        smile = .7 if data.startswith(b'target') else .1
        return {'status':'OK','face_count':1,'face':{'box':{'x':10,'y':10,'width':200,'height':200}},
                'head_pose':{'yaw':0,'pitch':0,'roll':0}, 'landmarks':{'blendshapes':{
                    'mouthSmileLeft':smile,'mouthSmileRight':smile,'eyeBlinkLeft':0,'eyeBlinkRight':0,'jawOpen':0}}}
    service.analyze.side_effect = assess
    group = [(100*i, f'neutral{i}'.encode()) for i in range(3)]+[(100*i, f'target{i}'.encode()) for i in range(3,7)]+[(700,b'neutral_end')]
    selected, telemetry, _ = active.derive_evidence(service,b'neutral',[group],['SMILE'])
    assert selected[0].startswith(b'target')
    assert telemetry['steps'][0]['trace'][3]['smile'] == .7
    with pytest.raises(ValueError):
        active.derive_evidence(service,b'neutral',[[(i*100,b'neutral2') for i in range(5)]],['SMILE'])


def test_capture_binding():
    store = SessionStore()
    s = store.create()
    store.bind_capture(s['session_id'],'kyc','hash')
    assert store.capture_challenges(s['session_id'],s['nonce'],'kyc','hash')
    assert not store.capture_challenges(s['session_id'],s['nonce'],'other','hash')
    assert not store.capture_challenges(s['session_id'],s['nonce'],'kyc','other')
