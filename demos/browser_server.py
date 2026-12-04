"""Local-only static demo server; never serves the repository or .env."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from app.core.config import settings

ROOT = Path(__file__).resolve().parent / 'browser'


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        routes = {
            '/': (ROOT / 'index.html', 'text/html; charset=utf-8'),
            '/styles.css': (ROOT / 'styles.css', 'text/css; charset=utf-8'),
            '/face_detection.js': (ROOT / 'face_detection.js', 'text/javascript; charset=utf-8'),
            '/model.tflite': (settings.FACE_DETECTOR_MODEL_PATH, 'application/octet-stream'),
        }
        if path == '/config.json':
            data = json.dumps({'confidence': settings.MIN_FACE_DETECTION_CONFIDENCE,
                               'fps': settings.TARGET_INFERENCE_FPS}).encode()
            mime = 'application/json'
        elif path in routes:
            file, mime = routes[path]
            try:
                data = file.read_bytes()
            except OSError:
                self.send_error(404, 'Demo asset missing')
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    if not settings.FACE_DETECTOR_MODEL_PATH.is_file():
        parser.error('Face detector model missing; run scripts/download_models.sh')
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        print(f'Open http://localhost:{args.port} in Windows Chrome or Edge', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
