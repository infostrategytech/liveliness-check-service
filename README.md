# Liveness Check Service

Modular FastAPI service and browser frontend for real-time facial capture guidance, glasses/occlusion detection, and server-verified active liveness challenges.

## Architecture

```text
liveliness-check-service/
├── app/
│   ├── main.py
│   ├── core/config.py
│   ├── schemas/liveness.py
│   ├── api/
│   ├── utils/
│   └── services/
│       ├── quality_assessment/metrics.py
│       ├── face_assessment/occlusion.py
│       └── liveness_challenge/
├── web/                                    
├── models/
├── scripts/download_models.sh
└── tests/
```

## Quick Start

1. Download MediaPipe models (if not already in `models/`):
   ```bash
   bash scripts/download_models.sh
   ```
2. Place `occlusion_fp32.onnx`, `occlusion_int8.onnx`, and `thresholds.json` in `models/`.
3. Install dependencies and start the API + live frontend:
   ```bash
   pip install -r requirements.txt
   uvicorn app.main:app --reload --port 8000
   ```
4. Open `http://127.0.0.1:8000`.

## API Endpoints

- `GET /api/health` — Service health, model version, and unified threshold
- `GET /config.json` — Runtime MediaPipe confidence and FPS config for clients
- `POST /api/analyze` — Single-frame quality gating and occlusion classification
- `POST /api/liveness/passive` — Passive-first anti-spoofing gate (passes genuine, rejects spoof, or issues 3-step challenge when inconclusive)
- `GET /api/liveness/challenges` — Predefined challenge catalog
- `POST /api/liveness/session` — Issues a one-time session with 3 random challenges & single-use nonce
- `POST /api/liveness/verify` — Authoritatively verifies neutral selfie, 3 challenge frames, traces & anti-replay

## Running Tests

```bash
python -m pytest -v
```
