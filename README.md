# Liveness Check Service

In-house liveness check and 1:1 facial verification for iRecharge and Accelerate KYC. A FastAPI service on
ONNX Runtime and MediaPipe, packaged as `liveness_service`, with model registry, evaluation, release gates and
monitoring built in.

## Production setup

For container deployments, the repository's Dockerfile starts `liveness serve --host 0.0.0.0 --port 8000` as UID `10001`. Use the CPU runtime provided by the image.

Provision private Redis with persistence and enough capacity to retain session and callback data. Use a dedicated database or service for this workload, a namespace per environment, and a policy that preserves keys under memory pressure. Keep the Redis URL in the deployment's secret configuration.

### Deploy with the existing Dockerfile

Deploy the liveness service using the `Dockerfile` in the repository root. 

The build runs `pip install .` to install the service and its Python dependencies from
`pyproject.toml`. The commands below assume a single Linux host with the ingress proxy on the
same machine.

1. **Prepare and build the image.** Check out the release commit. Add `redis` and `httpx` to
   `[project].dependencies` in `pyproject.toml` if they are missing. Stage the approved model files
   and the occlusion thresholds file in `models/`. Use `configs/models.yaml` for the expected
   filenames. The Dockerfile copies the models into the image and runs `liveness models verify`
   during the build. Run these commands from the repository root.

   ```bash
   image="liveness-service:$(git rev-parse --short HEAD)"
   docker build -t "$image" .
   ```

2. **Prepare persistent storage.** Create `/opt/liveness/captures`, `/opt/liveness/artifacts`, and
   `/opt/liveness/secrets` on the host. The container's UID `10001` needs read, write, and
   traversal access to the capture and artifact directories. The service stores encrypted captures
   and decision logs in these mounts across container replacements.

3. **Configure the runtime.** Create the protected file `/opt/liveness/deploy.env` using the example
   below. Put the approved ES256 signing key at
   `/opt/liveness/secrets/result-signing.pem`. Grant UID `10001` read access to the key and
   traversal access to the secrets directory. The container mounts that directory read-only.
   Keep the signing key and capture encryption key stable across restarts and redeployments.

4. **Start the container.** Use the same image tag as in the build. The port binding makes the
   service available to the ingress proxy on the same host.

   ```bash
   docker run -d \
     --name liveness-service \
     --restart unless-stopped \
     --env-file /opt/liveness/deploy.env \
     --publish 127.0.0.1:8000:8000 \
     --mount type=bind,src=/opt/liveness/captures,dst=/srv/captures \
     --mount type=bind,src=/opt/liveness/artifacts,dst=/srv/artifacts \
     --mount type=bind,src=/opt/liveness/secrets,dst=/srv/secrets,readonly \
     "$image"
   ```

5. **Verify the deployment before routing traffic.** Run the health check and review the component statuses in the response.

   ```bash
   curl -fsS http://127.0.0.1:8000/api/health
   ```

   Check the container logs for startup errors.

   ```bash
   docker logs liveness-service
   ```

   Then point the ingress proxy at `http://127.0.0.1:8000` and verify the service through its HTTPS endpoint.

### Environment variables

```dotenv
ENVIRONMENT=staging/dev                 # or production
LOG_JSON=true
REDIS_URL=rediss://...                   # ai-lab-liveness-redis-{env}
CAPTURE_STORE_BACKEND=s3
CAPTURE_S3_BUCKET=irecharge-ai-lab-liveness-captures-{env}
CAPTURE_S3_KMS_KEY_ID=alias/ai-lab-liveness-{env}
CAPTURE_RETENTION_DAYS=30
PREDICTION_LOG_PATH=-                    # decision log to CloudWatch
CAPTURE_AUDIT_LOG_PATH=-                 # audit log to CloudWatch
LIVENESS_RESULT_CALLBACK_URL=            # from Backend
```

### Secrets Manager

Use the secrets under `ai-lab/liveness/{env}/`.
These are the envs which will be shared with the platform team.

| Secret | Environment variable |
| --- | --- |
| `service-api-keys` | `SERVICE_API_KEYS` |
| `cms-api-keys` | `CMS_API_KEYS` |
| `capture-encryption-keys` | `CAPTURE_ENCRYPTION_KEY` |
| `callback-key` | `LIVENESS_RESULT_CALLBACK_KEY` |
| `result-signing-key` | `RESULT_SIGNING_PRIVATE_KEY` |

The AI Lab will generate the keys and hand them over.

### Logs

The container emits decision and audit logs as JSON lines to `/ai-lab/liveness-service/{env}`. Export the audit records (`"task":"capture_access"`) to `irecharge-ai-lab-liveness-audit-{env}`.

### Scheduled jobs

Run `liveness captures purge` once a day as a backup to the bucket's lifecycle rule.

Rotate keys manually. Put the new key first in `capture-encryption-keys`, run `liveness captures rotate-key`, then remove the old key.

## Quick start (local, no Docker)

```powershell
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
liveness init-secrets             # writes .env, a signing key and a service API key
liveness models fetch             # downloads public models; copy in-house models into models/
liveness serve --reload           # http://127.0.0.1:8000  (API docs at /docs)
pytest
```

## Project layout

```text
configs/
  models.yaml              model registry: file, version, sha256, source, licence, params
  release_gates.yaml       thresholds a model must pass before it ships
models/                    model binaries (gitignored) and the occlusion thresholds file
src/liveness_service/
  config/                  settings (env and .env) and logging
  core/                    shared types, image decoding, face cropping, exceptions
  registry/                ModelRegistry (resolve, verify, licence checks) and ModelFetcher (download, pin)
  inference/               one class per model on shared bases (OnnxModel, MediaPipeModel)
  pipelines/
    frame_assessment/      FrameAssessor, OcclusionQualityGate, positioning, head pose
    quality/               frame quality metrics
    liveness/              PassiveLivenessPipeline, LivenessChallengeManager, integrity and trace checks
    face_match/            FaceMatchPipeline: locate, align, quality-gate, embed, score, decide
  storage/                 encrypted capture store (capture_ref)
  security/                service-key auth, result signing (JWS), idempotency
  monitoring/              Prometheus metrics, prediction log, DecisionRecorder, DriftMonitor
  evaluation/              FaceMatchEvaluator, PadEvaluator, ReleaseGate, ReportWriter
  api/                     ServiceContainer (composition root), dependencies, middleware, routers
  main.py                  create_app()
  cli.py                   the `liveness` command
tests/
  unit/                    pure logic with fakes, no model files
  integration/             HTTP tests on the real app; real-model tests skip when models are missing
web/                       browser demo
demos/                     scripts that call a running server
```

Layering runs one way: `api` → `pipelines` → `inference` → `registry`/`core`. Only `api/container.py` builds
objects; every other class receives its collaborators, so tests swap in fakes by name
(`ServiceContainer(settings, face_match=fake_pipeline)`).

## API

| Endpoint | Caller | Purpose |
| --- | --- | --- |
| `POST /v1/liveness/captures` | Mobile app and web | The central liveness endpoint. `challenge_id: null` runs the passive check and returns the challenge session; a package with `challenge_id`, `challenge_nonce`, `challenge_evidence.groups` (frame timestamps per challenge) and `step_frames` (every frame of every group, in order) answers it. The server measures each movement from those frames itself; the session is bound to the KYC session and the neutral frame it was issued for. A verified capture returns `capture_ref`. To cut the wait after the last move, the client can stream each challenge as soon as it is done (`challenge_evidence.step_index`, one group, no neutral file): the server measures it at once and answers `STEP_ACCEPTED` or `STEP_RETRY`, and the final package sends an empty group for each accepted step. Off unless `ENABLE_LOCAL_CAPTURE_API=true`. |
| `GET /v1/liveness/challenges` | Mobile app and web | Challenge catalogue (instructions, metrics, thresholds). |
| `POST /api/demo/liveness/guidance` | Dev tools only | Assesses one frame and runs the challenge state machine on a running trace, for live guidance. Off unless `ENABLE_DEMO_ENDPOINTS=true`; the server-guided page is at `/static/guided.html`. |
| `POST /v1/face-match` | Backend (`X-Service-Key`) | Live capture vs BVN/NIN photo, signed result with typed reason code. |
| `POST /api/analyze`, `/api/pad-frame` | Web demo | Single-frame diagnostics (not part of the liveness decision). |
| `POST /api/demo/face-match` | Web demo | Face match playground on the same path as `/v1/face-match`. Only with `ENABLE_DEMO_ENDPOINTS=true`, never in production. |
| `GET /api/health` | Ops | Always 200 while running; reports each component. |
| `GET /api/ready` | Ops | 503 until every model-backed component can serve. |
| `GET /metrics` | Prometheus | Decisions, latency, score distributions per model version. |
| `GET /.well-known/jwks.json` | Backend | Public key for verifying signed results. |
| `GET /v1/models` | Ops | Model inventory: versions, licences, pinned, present. |

## MLOps lifecycle

1. **Register.** Every model is declared in `configs/models.yaml`. The service loads models only through the
   registry. In production it refuses a model that is unpinned, has a checksum mismatch or is not cleared for
   commercial use.
2. **Fetch and pin.** `liveness models fetch` downloads missing files; `liveness models pin --only <key>`
   writes the checksum after a deliberate change; `liveness models verify` is the CI check. In-house models
   (the occlusion classifier) come from `$MODEL_STORE_URL/<key>/<version>/<file>`.
3. **Evaluate** on the frozen local test set:
   `liveness evaluate face-match --pairs pairs.csv --data-root data/eval` and
   `liveness evaluate pad --samples samples.csv --data-root data/pad`. Reports (JSON, Markdown, scores) land in
   `artifacts/eval/<task>/<model_version>/<timestamp>/` with the git commit. Add `--mlflow` to track runs.
4. **Gate.** `liveness gates <report.json>` checks `configs/release_gates.yaml` and exits non-zero on a miss.
5. **Threshold.** The face match report's `recommended_threshold` goes to the Backend as a new
   `threshold_version`. The service never holds a match threshold; the Backend sends it on every call.
6. **Shadow, then roll out** per product behind a feature flag, comparing outcomes from the prediction log.
7. **Monitor.** `/metrics` for dashboards and alerts; `artifacts/predictions/decisions.jsonl` records every
   decision without images or embeddings; `liveness drift --task face_match` (or `liveness`) alerts when the
   score distribution shifts (PSI ≥ 0.25). Run it daily.
8. **Recalibrate** when drift, a new device mix or a new ID provider shows up: steps 3 to 6 again.

### Capture quality thresholds

The quality gate (blur, too dark, too bright, backlight) uses code defaults until it is calibrated on real
captures. Collect frames from the devices and lighting we serve, label each one in a CSV (`file,label,group`;
labels `good`, `blurry`, `dark`, `overexposed`, `backlit`; group is optional, for example a skin-tone band or a
device class; see `configs/quality_labels.example.csv`), then:

    liveness calibrate quality --data data/quality --labels data/quality/labels.csv            # dry run
    liveness calibrate quality --data data/quality --labels data/quality/labels.csv --write    # save

Each threshold is set so that at most the target share of good frames (default 2%) fails it. The report shows how
many defective frames each rule catches and the false-reject rate per group, and warns when one group is rejected
far more than the rest. `--write` saves `configs/quality_thresholds.yaml`; the server, `/config.json` and the
browser guide all pick it up after a restart. Every liveness decision also logs its quality metrics (numbers only),
so the prediction log can feed the next calibration.


### Still to do before production

A commercially licensed face embedding model (the registered baseline is research-only).
Session-token auth on /v1/liveness/captures.
Threshold calibration of PAD and face match on consented local data.
