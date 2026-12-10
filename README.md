# Liveness Check Service

The AI Lab's liveness check and 1:1 face match service for iRecharge and Accelerate KYC. It confirms that a real person is in front of the camera, stores the verified capture, and compares it with the BVN or NIN photo. It is a FastAPI service running ONNX Runtime and MediaPipe models on CPU, with the model registry, evaluation, release gates and monitoring built in.

This repository covers the AI service only. The mobile app, web client and Backend are built by their own teams against the API below.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
liveness init-secrets              # writes .env, a signing key, an encryption key and a service API key
liveness models fetch              # downloads public models; copy in-house models into models/
liveness serve --reload            # http://127.0.0.1:8000, API docs at /docs
pytest
```

For local runs, Redis is optional. Without `REDIS_URL` the service keeps sessions in memory.

## How it works

1. **Passive check.** The client sends a neutral frame. The service checks quality and positioning, runs presentation attack detection (PAD). If it passes, the service issues a challenge session: a few random head movements, with a one-time nonce and a 10-minute expiry.
2. **Challenges.** The client sends the frames for each movement. The service measures each movement from the frames itself and never trusts client-side measurements. It also checks frame integrity and replays across sessions, and it binds the session to the KYC session and the neutral frame.
3. **Capture.** A verified capture is encrypted and stored, and the client gets back a `capture_ref`.
4. **Face match.** Backend sends the `capture_ref` and the ID photo. The service aligns both faces, checks their quality, embeds them and scores them against the threshold Backend sends. It returns a signed result with a typed reason code.
5. **Final result.** Backend can read any session's signed final state. Sessions that are abandoned and expire are sent to Backend once as `EXPIRED`.

## API

| Endpoint | Caller | Purpose |
| --- | --- | --- |
| `POST /v1/liveness/captures` | Client app | Passive check, challenge answers (whole package or one step at a time), and `capture_ref` on success. |
| `GET /v1/liveness/challenges` | Client app | Challenge catalog. |
| `POST /v1/face-match` | Backend (`X-Service-Key`) | Live capture vs BVN/NIN photo. Signed result, typed reason code, idempotent on `Idempotency-Key`. In shadow mode (`FACE_MATCH_SHADOW_ENABLED=true`) it accepts `selfie_base64` with `shadow: true` and marks the result as shadow. |
| `GET /v1/liveness/sessions/{session_id}/result` | Backend (`X-Service-Key`) | Signed final state: `SUCCESSFUL`, `FAILED`, `IN_PROGRESS` or `EXPIRED`, with attempts used. |
| `GET /v1/cms/captures?capture_ref=...` | CMS (`X-CMS-Key`, `X-Actor-Id`, `X-Access-Reason`) | The stored capture, within the retention period. Every call is audit-logged. |
| `GET /.well-known/jwks.json` | Anyone verifying results | Public key for the signed results. |
| `GET /api/health`, `GET /api/ready` | Ops | Liveness probe, and readiness (503 until the models are loaded). |
| `GET /metrics` | Prometheus | Decisions, latency and score distributions per model version. |
| `GET /v1/models` | Ops | Model inventory: versions, licenses, pinned, present. |

Every response carries a `status`, a typed `reason_code` and a `model_version`. The service never holds a match threshold; Backend sends `threshold` and `threshold_version` on every call.

## Project layout

```text
configs/
  models.yaml              model registry: file, version, sha256, source, license, params
  release_gates.yaml       metrics a model must meet before it ships
models/                    model binaries (gitignored)
src/liveness_service/
  config/                  settings (environment and .env) and logging
  core/                    shared types, image decoding, face cropping
  registry/                model registry (resolve, verify, license checks) and fetcher
  inference/               one class per model on shared ONNX and MediaPipe bases
  pipelines/
    frame_assessment/      positioning, occlusion, head pose
    quality/               frame quality metrics
    liveness/              passive check, challenges, evidence, integrity, session stores
    face_match/            locate, align, quality-gate, embed, score, decide
  storage/                 encrypted capture store (local disk or S3)
  security/                service-key auth, result signing (JWS), idempotency
  monitoring/              Prometheus metrics, decision log, drift
  evaluation/              face match and PAD evaluation, release gates, reports
  services/                liveness, face match and session result orchestration
  api/                     composition root, middleware, routers
  cli.py                   the `liveness` command
tests/
  unit/                    pure logic with fakes, no model files
  integration/             HTTP tests on the real app; real-model tests skip when models are missing
docs/DEPLOY.md             deployment guide for the Platform team
```

Dependencies run one way: `api` → `services` → `pipelines` → `inference` → `registry` and `core`. Only `api/container.py` builds objects, so tests swap in fakes by name (`ServiceContainer(settings, face_match=fake_pipeline)`).

## Model lifecycle

1. **Register.** Every model is declared in `configs/models.yaml`, and the service loads models only through the registry. In production it refuses a model that is unpinned, fails its checksum or is not cleared for commercial use.
2. **Fetch and pin.** `liveness models fetch` downloads missing files, `liveness models pin --only <key>` records a new checksum after a deliberate change, and `liveness models verify` is the CI and Docker build check.
3. **Evaluate** on the frozen local test sets:
   `liveness evaluate face-match --pairs pairs.csv --data-root data/eval` and
   `liveness evaluate pad --samples samples.csv --data-root data/pad`.
   Reports land in `artifacts/eval/<task>/<model_version>/<timestamp>/` with the git commit. Add `--mlflow` to track the run.
4. **Gate.** `liveness gates <report.json>` checks `configs/release_gates.yaml` and fails on a miss.
5. **Threshold.** The face match report's `recommended_threshold` goes to Backend as a new `threshold_version`.
6. **Shadow, then roll out** behind a feature flag, comparing outcomes from the decision log.
7. **Monitor.** `/metrics` feeds dashboards and alerts. The decision log records every decision, without images or embeddings. `liveness drift --task face_match` (or `liveness`) alerts when the score distribution shifts (PSI ≥ 0.25). Run it daily.
8. **Recalibrate** when drift, a new device mix or a new ID provider shows up, by repeating steps 3 to 6.

### Quality thresholds

The quality gate (blur, too dark, too bright, backlight) uses code defaults until it is calibrated on real captures. Label frames in a CSV (`file,label,group`, with labels `good`, `blurry`, `dark`, `overexposed` or `backlit`), then:

```bash
liveness calibrate quality --data data/quality --labels data/quality/labels.csv            # dry run
liveness calibrate quality --data data/quality --labels data/quality/labels.csv --write    # save
```

Each threshold is set so that at most 2% of good frames fail it. The report shows the false-reject rate per group (for example skin-tone band or device class) and warns when one group is rejected far more often than the rest.

### Data

Biometric data never goes into git. Version evaluation sets with DVC on the training data bucket (`pip install -e ".[mlops]"`).

## Production setup

The Dockerfile builds the image, verifies every model checksum, and starts `liveness serve --host 0.0.0.0 --port 8000` as UID `10001` on CPU. On AWS, follow `docs/DEPLOY.md`.

Redis must be private, persistent and sized to keep session and callback data, with a key prefix per environment and an eviction policy that never drops keys under memory pressure. Keep `REDIS_URL` in the deployment's secrets.

### Running on a single Linux host

Create the capture and artifact directories, put the secrets in place, and give UID `10001` read access to the key files. Keep the signing and encryption keys the same across restarts.

```bash
sudo install -d -m 0750 -o 10001 -g 10001 \
  /opt/liveness/data/captures /opt/liveness/data/artifacts

docker run -d --name liveness-service --restart unless-stopped \
  --env-file /opt/liveness/runtime/app.env \
  --mount type=bind,src=/opt/liveness/data/captures,dst=/srv/captures \
  --mount type=bind,src=/opt/liveness/data/artifacts,dst=/srv/artifacts \
  --mount type=bind,src=/opt/liveness/runtime/secrets,dst=/run/secrets/liveness,readonly \
  -p 127.0.0.1:8000:8000 \
  liveness-service:staging
```

### Environment variables

```dotenv
ENVIRONMENT=staging                      # or production
LOG_JSON=true
REDIS_URL=rediss://...                   # ai-lab-liveness-redis-{env}
CAPTURE_STORE_BACKEND=s3
CAPTURE_S3_BUCKET=irecharge-ai-lab-liveness-captures-{env}
CAPTURE_S3_KMS_KEY_ID=alias/ai-lab-liveness-{env}
CAPTURE_RETENTION_DAYS=30
PREDICTION_LOG_PATH=-                    # decision log to stdout and CloudWatch
CAPTURE_AUDIT_LOG_PATH=-                 # audit log to stdout and CloudWatch
LIVENESS_RESULT_CALLBACK_URL=            # from Backend
```

Secrets come from Secrets Manager under `ai-lab/liveness/{env}/`:

| Secret | Environment variable |
| --- | --- |
| `service-api-keys` | `SERVICE_API_KEYS` |
| `cms-api-keys` | `CMS_API_KEYS` |
| `capture-encryption-keys` | `CAPTURE_ENCRYPTION_KEY` |
| `callback-key` | `LIVENESS_RESULT_CALLBACK_KEY` |
| `result-signing-key` | `RESULT_SIGNING_PRIVATE_KEY` |

The AI Lab generates the keys and hands them over.

### Logs and scheduled jobs

Decision and audit logs are JSON lines on stdout, landing in `/ai-lab/liveness-service/{env}`. Export the audit records (`"task":"capture_access"`) to `irecharge-ai-lab-liveness-audit-{env}`.

Run `liveness captures purge` once a day as a backup to the bucket's lifecycle rule. To rotate capture keys, put the new key first in `capture-encryption-keys`, run `liveness captures rotate-key`, then remove the old key.

## Still to do before production

- A commercially licensed face embedding model (the registered baseline is research-only).
- Session-token auth on `/v1/liveness/captures`.
- Threshold calibration of PAD and face match on consented local data.
