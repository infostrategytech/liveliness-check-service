from types import SimpleNamespace
import pytest
from app.services.face_positioning.positioning import assess_position


def box(iw, ih, w, h, cx=.5, cy=.5):
    return SimpleNamespace(x=iw*cx-w/2, y=ih*cy-h/2, width=w, height=h)


@pytest.mark.parametrize('iw,ih,w,h', [(1280,720,300,330),(720,1280,300,330),(640,480,160,180),(1080,1920,350,400),(2048,1536,500,550)])
def test_device_shapes(iw,ih,w,h):
    assert assess_position(box(iw,ih,w,h),iw,ih) == 'OK'


@pytest.mark.parametrize('w,h,cx,cy,expected', [(100,120,.5,.5,'FACE_TOO_FAR'),(560,580,.5,.5,'FACE_TOO_CLOSE'),(300,330,.7,.5,'FACE_NOT_CENTERED'),(300,330,.5,.7,'FACE_NOT_CENTERED'),(300,330,.1,.5,'FACE_OUT_OF_FRAME'),(300,330,.5,.6,'OK'),(0,330,.5,.5,'INVALID_FACE_BOX')])
def test_rejections(w,h,cx,cy,expected):
    assert assess_position(box(1280,720,w,h,cx,cy),1280,720) == expected
