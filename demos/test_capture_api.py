"""Submit images to the local unified liveness endpoint."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from collections import Counter
import httpx

URL = 'http://127.0.0.1:8000/v1/liveness/captures'

def metadata_for(data):
    return dict(package_id=str(uuid4()), kyc_session_id=str(uuid4()),
                captured_at=datetime.now(timezone.utc).isoformat(),
                frame_sha256=[hashlib.sha256(data).hexdigest()], challenge_id=None,
                device=dict(model='Local test', os='Local', app_version='1.0'),
                device_signals=dict(emulator=False, rooted=False, debugger=False, virtual_camera=False),
                telemetry={})

def submit(client, url, data, name, mime='image/jpeg'):
    try:
        response = client.post(url, data={'metadata': json.dumps(metadata_for(data))},
                               files={'neutral_frame': (name, data, mime)})
        try:
            result = response.json()
        except ValueError:
            result = {'detail': response.text}
        return {'file': name, 'http_status': response.status_code, 'result': result}
    except httpx.RequestError as exc:
        return {'file': name, 'http_status': None, 'result': {'detail': str(exc)}}

def report(record, verbose=False):
    result = record['result']
    print(f"{record['file']}: HTTP {record['http_status']} | {result.get('status', 'ERROR')} | {result.get('reason_code', result.get('detail', ''))}")
    if verbose:
        print(json.dumps(result, indent=2))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--url', default=URL)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    paths = [args.path] if args.path.is_file() else sorted(p for p in args.path.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png'} and p.is_file())
    if not paths:
        parser.error('No images found')
    records = []
    with httpx.Client(timeout=60) as client:
        for path in paths:
            record = submit(client, args.url, path.read_bytes(), str(path), 'image/png' if path.suffix.lower()=='.png' else 'image/jpeg')
            records.append(record)
            report(record, args.verbose)
    print('Summary:', dict(Counter(r['result'].get('status', 'ERROR') for r in records)))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2))
    return int(any(r['http_status'] != 200 for r in records))

if __name__ == '__main__':
    raise SystemExit(main())
