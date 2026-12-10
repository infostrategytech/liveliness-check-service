# Deploying the Liveness Service

This is the AI Lab's liveness check and face match service. It runs as one Docker container on CPU. Resource names below follow the AWS Infrastructure Request, where `{env}` is `stg` or `prod`.

## Build

GitHub Actions builds the image from the repo's Dockerfile and pushes it to `ai-lab/liveness-service` in ECR. The build fetches the models first and fails if any model file is missing or doesn't match its checksum.

## Run

- Container port: `8000`
- Size: 2 vCPU and 4 to 8 GB RAM per task, at least 2 tasks
- Health check: `GET /api/ready`, with about 60 seconds of start-up grace while the models warm up
- Liveness probe (optional): `GET /api/health`

## Connect

| Caller | Paths | Exposure |
|---|---|---|
| Mobile app and web | `/v1/liveness/*` (challenges and captures) | Public load balancer |
| Backend | `/v1/face-match`, `/v1/liveness/sessions/*` | Internal only |
| CMS | `/v1/cms/*` | Internal only |
| Monitoring | `/metrics` | Internal only |
| Anyone verifying results | `/.well-known/jwks.json` | Can be public |

The service also calls out to Backend's callback URL to deliver results for abandoned sessions.

## Configure

Plain environment variables:

```
ENVIRONMENT=staging            # or production
LOG_JSON=true
REDIS_URL=rediss://...         # ai-lab-liveness-redis-{env}
LIVENESS_RESULT_CALLBACK_URL=  # from Backend
CAPTURE_RETENTION_DAYS=30
```

From Secrets Manager, under `ai-lab/liveness/{env}/`:

| Secret | Environment variable |
|---|---|
| `service-api-keys` | `SERVICE_API_KEYS` |
| `cms-api-keys` | `CMS_API_KEYS` |
| `capture-encryption-keys` | `CAPTURE_ENCRYPTION_KEY` |
| `callback-key` | `LIVENESS_RESULT_CALLBACK_KEY` |
| `result-signing-key` | a file at the path in `RESULT_SIGNING_KEY_PATH` |

The AI Lab will generate the keys and hand them over, so no one needs to create them by hand.

## Not ready yet (AI Lab)

- Captures are still saved to local disk. We will switch them to the S3 capture bucket before production.
- Decision and audit logs are still written to files. We will send them to the container's output so they land in CloudWatch.
- The signing key is still read from a file. We will let it come straight from an environment variable so ECS can inject it like the other secrets.

Until these land, staging can run, but captures and logs are lost whenever a task restarts.
