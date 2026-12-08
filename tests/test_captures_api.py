"""Mocked integration tests for the local unified capture endpoint."""
import io
import json
from unittest.mock import Mock
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from app.api import routes_captures as routes
from demos.test_capture_api import metadata_for

@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(routes.settings, 'ENABLE_LOCAL_CAPTURE_API', True)
    app = FastAPI()
    app.include_router(routes.router)
    buf = io.BytesIO()
    Image.new('RGB', (320, 320), 'gray').save(buf, 'JPEG')
    data = buf.getvalue()
    face, occ, pad, manager = Mock(), Mock(), Mock(), Mock()
    face.analyze.return_value = {'status':'OK', 'face':{'box':{'x':60,'y':60,'width':180,'height':180}}}
    occ.analyze_frame.return_value = {'status':'OK'}
    pad.evaluate_frame.return_value = {'band':'GENUINE','model_version':'mock'}
    pad.model_version = 'mock'
    manager.create_session.return_value = {'session_id':'mock-session'}
    for name, service in [('get_face_assessment_service',face),('get_occlusion_service',occ),('get_pad_service',pad),('get_challenge_manager',manager)]:
        monkeypatch.setattr(routes, name, Mock(return_value=service))
    with TestClient(app) as client:
        yield client, data, face, occ, pad, manager

def post(setup, **changes):
    client, data, *_ = setup
    metadata = metadata_for(data)
    metadata.update(changes)
    return client.post('/v1/liveness/captures', data={'metadata':json.dumps(metadata)}, files={'neutral_frame':('test.jpg',data,'image/jpeg')})

def test_hash_mismatch(setup):
    assert post(setup, frame_sha256=['bad']).status_code == 400
    setup[2].analyze.assert_not_called()

def test_unknown_active_session(setup):
    setup[5].store.capture_challenges.return_value = None
    assert post(setup, challenge_id='challenge').status_code == 400

def test_no_face_stops_pipeline(setup):
    setup[2].analyze.return_value = {'status':'RECAPTURE','reason_code':'NO_FACE','instruction':'Show your face'}
    response = post(setup)
    assert response.status_code == 200
    assert response.json()['reason_code'] == 'NO_FACE'
    setup[3].analyze_frame.assert_not_called()
    setup[4].evaluate_frame.assert_not_called()

@pytest.mark.parametrize('band,status', [('GENUINE','SUCCESSFUL'),('SUSPECTED_SPOOF','FAILED'),('INCONCLUSIVE','STEP_UP_REQUIRED')])
def test_pad_decisions(setup, band, status):
    setup[4].evaluate_frame.return_value = {'band':band,'model_version':'mock'}
    response = post(setup)
    assert response.status_code == 200
    assert response.json()['status'] == status
    for service, method in [(setup[3],'analyze_frame'),(setup[4],'evaluate_frame')]:
        box = getattr(service,method).call_args.kwargs['face_box']
        assert (box.x,box.y,box.width,box.height) == (60,60,180,180)

def test_occlusion_stops_pad(setup):
    setup[3].analyze_frame.return_value = {'status':'RECAPTURE','reason_code':'OCCLUDED','instruction':'Uncover face'}
    assert post(setup).json()['status'] == 'RECAPTURE'
    setup[4].evaluate_frame.assert_not_called()
