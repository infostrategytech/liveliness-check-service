"""Measurements derived from server-side facial landmarks."""
import math


def measure(assessment):
    b = assessment['landmarks']['blendshapes']
 
    pose = assessment['head_pose']
    result = {**pose, 'yaw_camera': pose['yaw'], 'yaw': -pose['yaw'], 'face_count': assessment['face_count'],
              'smile': (b['mouthSmileLeft'] + b['mouthSmileRight']) / 2,
              'blink': min(b['eyeBlinkLeft'], b['eyeBlinkRight']), 'jaw_open': b['jawOpen']}
    points = assessment['landmarks'].get('points', [])
    if len(points) >= 468:
        w, h = assessment['image']['width'], assessment['image']['height']
        def distance(i, j):
            return math.hypot((points[i]['x']-points[j]['x'])*w, (points[i]['y']-points[j]['y'])*h)
        def ear(ids):
            a,b,c,d,e,f = ids
            return (distance(b,f)+distance(c,e))/(2*max(distance(a,d),1e-6))
        result['ear'] = (ear((33,160,158,133,153,144))+ear((362,385,387,263,373,380)))/2
        # Independent, dimensionless diagnostic; never an acceptance fallback.
        ax, ay = points[33]['x']*w, points[33]['y']*h
        bx, by = points[263]['x']*w, points[263]['y']*h
        nx, ny = points[1]['x']*w, points[1]['y']*h
        dx, dy = bx-ax, by-ay
        denom = dx*dx + dy*dy
        if denom > 1e-6:
            result['yaw_proxy'] = 1 - 2*((nx-ax)*dx+(ny-ay)*dy)/denom
        result['mar'] = distance(13,14)/max(distance(78,308),1e-6)
    return result
