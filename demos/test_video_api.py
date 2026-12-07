"""Test sampled video frames independently (not active liveness)."""
import argparse
import json
import math
from pathlib import Path
from collections import Counter
import cv2
import httpx
from demos.test_capture_api import URL, submit, report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--fps', type=float, default=1)
    parser.add_argument('--max-frames', type=int, default=100)
    parser.add_argument('--url', default=URL)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0 or args.max_frames <= 0:
        parser.error('FPS and max frames must be positive')
    cap = cv2.VideoCapture(str(args.video))
    records = []
    try:
        if not cap.isOpened():
            parser.error('Cannot open video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            parser.error('Invalid source FPS')
        interval = 1 / min(fps, args.fps)
        index, next_time = 0, 0.0
        with httpx.Client(timeout=60) as client:
            while len(records) < args.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                timestamp = index / fps
                index += 1
                if timestamp + 1e-9 < next_time:
                    continue
                next_time += interval
                ok, encoded = cv2.imencode('.jpg', frame)
                if not ok:
                    continue
                record = submit(client, args.url, encoded.tobytes(), f'frame_{index-1}.jpg')
                record['video_time_seconds'] = timestamp
                records.append(record)
                report(record, args.verbose)
    finally:
        cap.release()
    print('Summary:', dict(Counter(r['result'].get('status', 'ERROR') for r in records)))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2))
    return int(not records or any(r['http_status'] != 200 for r in records))

if __name__ == '__main__':
    raise SystemExit(main())
