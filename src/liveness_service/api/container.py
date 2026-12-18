"""Build and provide application components."""
from __future__ import annotations

import logging
from threading import RLock
from typing import Any, Callable, Dict, Optional

from liveness_service.config.settings import Settings
from liveness_service.core.exceptions import ModelUnavailableError
from liveness_service.inference.face_detector import FaceDetector
from liveness_service.inference.face_embedder import EmbedderPreprocess, OnnxFaceEmbedder
from liveness_service.inference.face_landmarker import FaceLandmarker
from liveness_service.inference.occlusion_classifier import OcclusionClassifier
from liveness_service.inference.pad_model import MiniFASNet, PassivePADModel
from liveness_service.monitoring.prediction_log import PredictionLogger
from liveness_service.monitoring.recorder import DecisionRecorder
from liveness_service.pipelines.face_match.locator import MediaPipeFaceLocator
from liveness_service.pipelines.face_match.pipeline import FaceMatchPipeline
from liveness_service.pipelines.frame_assessment.assessor import FrameAssessor
from liveness_service.pipelines.frame_assessment.occlusion import OcclusionQualityGate
from liveness_service.pipelines.liveness.challenge_manager import LivenessChallengeManager
from liveness_service.pipelines.liveness.evidence import LandmarkerMeasurer, ServerEvidenceBuilder
from liveness_service.pipelines.liveness.passive import PassiveLivenessPipeline
from liveness_service.pipelines.liveness.session_store import InMemorySessionStore
from liveness_service.registry.model_registry import ModelRegistry, ModelRegistryError
from liveness_service.security.auth import ServiceKeyAuthenticator
from liveness_service.security.idempotency import InMemoryIdempotencyStore, RedisIdempotencyStore
from liveness_service.security.session_token import SessionTokenVerifier
from liveness_service.security.signing import build_signer
from liveness_service.services.face_match import FaceMatchService
from liveness_service.services.liveness import ActiveEvidencePolicy, LivenessService
from liveness_service.services.liveness_callbacks import LivenessCallbackWorker
from liveness_service.services.registered_liveness import RegisteredLiveness
from liveness_service.services.session_results import SessionResultReporter
from liveness_service.storage.capture_store import CaptureStore, build_capture_store

logger = logging.getLogger(__name__)

PAD_MEMBER_KEYS = ("pad_minifasnet_v2", "pad_minifasnet_v1se")


class ServiceContainer:
    def __init__(self, settings: Settings, registry: Optional[ModelRegistry] = None, **overrides: Any):
        self.settings = settings
        self._registry = registry
        self._overrides = overrides
        self._cache: Dict[str, Any] = {}
        self._lock = RLock()

    # Settings and registries
    def _get(self, name: str, factory: Callable[[], Any]) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        with self._lock:
            if name not in self._cache:
                self._cache[name] = factory()
            return self._cache[name]

    @property
    def registry(self) -> ModelRegistry:
        if self._registry is None:
            self._registry = ModelRegistry.load(self.settings.MODEL_REGISTRY_PATH)
        return self._registry

    def _resolve(self, key: str):
        try:
            return self.registry.resolve(key, production=self.settings.is_production)
        except ModelRegistryError as exc:
            raise ModelUnavailableError(str(exc)) from exc

    # Models
    @property
    def face_detector(self) -> FaceDetector:
        def build():
            spec, path = self._resolve("face_detector")
            return FaceDetector(path, spec.version, self.settings.MIN_FACE_DETECTION_CONFIDENCE)
        return self._get("face_detector", build)

    @property
    def face_landmarker(self) -> FaceLandmarker:
        def build():
            spec, path = self._resolve("face_landmarker")
            return FaceLandmarker(path, spec.version, self.settings.MIN_FACE_DETECTION_CONFIDENCE,
                                  self.settings.MIN_FACE_PRESENCE_CONFIDENCE)
        return self._get("face_landmarker", build)

    @property
    def occlusion_classifier(self) -> OcclusionClassifier:
        def build():
            spec, path = self._resolve("occlusion_classifier")
            thresholds = spec.params.get("thresholds_file")
            return OcclusionClassifier(path, spec.version,
                                       self.registry.root / thresholds if thresholds else None,
                                       self.settings.onnx_providers)
        return self._get("occlusion_classifier", build)

    @property
    def pad_model(self) -> PassivePADModel:
        def build():
            members = []
            for key in PAD_MEMBER_KEYS:
                spec, path = self._resolve(key)
                members.append(MiniFASNet(path, spec.version, spec.params.get("name", key),
                                          spec.params["scale"], self.settings.onnx_providers))
            return PassivePADModel(members, self.settings.PAD_LIVE_THRESHOLD, self.settings.PAD_SPOOF_THRESHOLD)
        return self._get("pad_model", build)

    @property
    def face_embedder(self) -> OnnxFaceEmbedder:
        def build():
            spec, path = self._resolve(self.settings.FACE_EMBEDDER_MODEL_KEY)
            return OnnxFaceEmbedder(path, spec.version, EmbedderPreprocess(**spec.params),
                                    self.settings.onnx_providers)
        return self._get("face_embedder", build)

    # Pipelines
    @property
    def occlusion_gate(self) -> OcclusionQualityGate:
        return self._get("occlusion_gate", lambda: OcclusionQualityGate(self.occlusion_classifier,
                                                                             self.settings.quality))

    @property
    def frame_assessor(self) -> FrameAssessor:
        return self._get("frame_assessor", lambda: FrameAssessor(self.face_detector, self.face_landmarker,
                                                                       self.settings.positioning,
                                                                       self.settings.quality))

    @property
    def challenge_manager(self) -> LivenessChallengeManager:
        s = self.settings
        return self._get("challenge_manager", lambda: LivenessChallengeManager(
            s.LIVENESS_NUM_CHALLENGES, s.LIVENESS_SESSION_TTL_SEC, s.LIVENESS_MAX_ATTEMPTS,
            store=self.session_store))

    @property
    def passive_liveness(self) -> PassiveLivenessPipeline:
        return self._get("passive_liveness", lambda: PassiveLivenessPipeline(
            self.occlusion_gate, self.pad_model, self.challenge_manager, self.frame_assessor,
            self.settings.LIVENESS_NUM_CHALLENGES, self.settings.LIVENESS_STEP_UP_RATE))

    @property
    def face_match(self) -> FaceMatchPipeline:
        def build():
            embedder = self.face_embedder
            approved = self.settings.FACE_MATCH_RELEASE_MODEL_VERSION
            if approved and embedder.model_version != approved:
                raise ModelUnavailableError("Loaded face-match model does not match the approved threshold release")
            return FaceMatchPipeline(MediaPipeFaceLocator(self.face_landmarker), embedder,
                                     inconclusive_margin=self.settings.FACE_MATCH_INCONCLUSIVE_MARGIN)

        return self._get("face_match", build)

    @property
    def evidence_builder(self) -> ServerEvidenceBuilder:
        def build():
            # MediaPipe tasks are not thread-safe, so each worker needs its own landmarker.
            spec, path = self._resolve("face_landmarker")
            measurers = [LandmarkerMeasurer(FaceLandmarker(path, spec.version, self.settings.MIN_FACE_DETECTION_CONFIDENCE,
                                                           self.settings.MIN_FACE_PRESENCE_CONFIDENCE))
                         for _ in range(self.settings.LIVENESS_EVIDENCE_WORKERS)]
            return ServerEvidenceBuilder(self.frame_assessor, measurers=measurers, detector=self.face_detector)
        return self._get("evidence_builder", build)

    @property
    def liveness_service(self) -> LivenessService:
        return self._get("liveness_service", lambda: LivenessService(
            self.passive_liveness, self.challenge_manager, self.capture_store, self.recorder,
            self.evidence_builder, ActiveEvidencePolicy.from_settings(self.settings)))

    @property
    def face_match_service(self) -> FaceMatchService:
        return self._get("face_match_service", lambda: FaceMatchService(
            self.face_match, self.capture_store, self.signer, self.idempotency, self.recorder,
            self.settings.FACE_MATCH_MAX_ID_PHOTO_BYTES, shadow_enabled=self.settings.FACE_MATCH_SHADOW_ENABLED,
            max_selfie_bytes=self.settings.MAX_IMAGE_BYTES,
            threshold_version=self.settings.FACE_MATCH_THRESHOLD_VERSION,
            release_threshold=self.settings.FACE_MATCH_RELEASE_THRESHOLD,
            release_model_version=self.settings.FACE_MATCH_RELEASE_MODEL_VERSION))

    # Infrastructure
    @property
    def capture_store(self) -> CaptureStore:
        return self._get("capture_store", lambda: build_capture_store(self.settings))

    @property
    def signer(self):
        return self._get("signer", lambda: build_signer(self.settings))

    @property
    def redis(self):
        def build():
            import redis

            return redis.Redis.from_url(self.settings.REDIS_URL)
        return self._get("redis", build)

    @property
    def session_store(self):
        s = self.settings

        def build():
            kw = dict(num_challenges=s.LIVENESS_NUM_CHALLENGES, session_ttl_sec=s.LIVENESS_SESSION_TTL_SEC,
                      max_attempts=s.LIVENESS_MAX_ATTEMPTS, retain_sec=s.LIVENESS_SESSION_RETAIN_SEC)
            if s.REDIS_URL:
                from liveness_service.pipelines.liveness.redis_session_store import RedisSessionStore

                return RedisSessionStore(self.redis, prefix=s.REDIS_KEY_PREFIX, **kw)
            if s.is_production:
                logger.warning("REDIS_URL is not set: sessions are per process and lost on restart")
            return InMemorySessionStore(**kw)
        return self._get("session_store", build)

    @property
    def idempotency(self):
        s = self.settings

        def build():
            if s.REDIS_URL:
                return RedisIdempotencyStore(self.redis, s.IDEMPOTENCY_TTL_SEC, prefix=s.REDIS_KEY_PREFIX + "idem:",
                                             lease_sec=s.FACE_MATCH_PROCESSING_LEASE_SEC)
            if s.is_production:
                raise RuntimeError("REDIS_URL is required for production face-match idempotency")
            return InMemoryIdempotencyStore(s.IDEMPOTENCY_TTL_SEC, lease_sec=s.FACE_MATCH_PROCESSING_LEASE_SEC)
        return self._get("idempotency", build)

    @property
    def registered_liveness(self) -> RegisteredLiveness:
        return self._get("registered_liveness", lambda: RegisteredLiveness(self.redis, self.settings))

    @property
    def session_token_verifier(self) -> SessionTokenVerifier:
        s = self.settings
        return self._get("session_token_verifier", lambda: SessionTokenVerifier(
            s.BACKEND_SESSION_ISSUER, s.BACKEND_SESSION_AUDIENCE, s.BACKEND_SESSION_JWKS_URL,
            s.BACKEND_SESSION_JWKS_PATH, s.REQUIRE_BACKEND_ATTESTATION, s.BACKEND_ATTESTATION_MAX_AGE_SEC,
        ))

    @property
    def liveness_callback_worker(self) -> LivenessCallbackWorker:
        s = self.settings
        return self._get("liveness_callback_worker", lambda: LivenessCallbackWorker(
            self.registered_liveness, self.signer, s.LIVENESS_RESULT_CALLBACK_URL,
            callback_key=s.LIVENESS_RESULT_CALLBACK_KEY.get_secret_value() or None,
        ))

    def face_match_inventory(self) -> dict:
        """Report configured and actually loaded versions without loading new models."""
        s = self.settings
        key = s.FACE_EMBEDDER_MODEL_KEY
        spec = self.registry.specs.get(key)
        with self._lock:
            pipeline = self._overrides.get("face_match", self._cache.get("face_match"))
            return {
                "model_key": key,
                "configured_model_version": spec.version if spec else None,
                "model_version": pipeline.model_version if pipeline is not None else None,
                "loaded": pipeline is not None,
                "release_model_version": s.FACE_MATCH_RELEASE_MODEL_VERSION or None,
                "threshold_version": s.FACE_MATCH_THRESHOLD_VERSION or None,
                "release_threshold": s.FACE_MATCH_RELEASE_THRESHOLD,
                "inconclusive_margin": s.FACE_MATCH_INCONCLUSIVE_MARGIN,
            }

    @property
    def session_results(self) -> SessionResultReporter:
        s = self.settings
        return self._get("session_results", lambda: SessionResultReporter(
            self.session_store, self.signer, s.LIVENESS_RESULT_CALLBACK_URL or None,
            s.LIVENESS_RESULT_CALLBACK_KEY.get_secret_value() or None, recorder=self.recorder))

    @property
    def cms_authenticator(self) -> ServiceKeyAuthenticator:
        return self._get("cms_authenticator", lambda: ServiceKeyAuthenticator(self.settings.cms_api_keys))

    @property
    def capture_audit(self) -> PredictionLogger:
        return self._get("capture_audit", lambda: PredictionLogger(self.settings.CAPTURE_AUDIT_LOG_PATH))

    @property
    def authenticator(self) -> ServiceKeyAuthenticator:
        s = self.settings
        return self._get("authenticator", lambda: ServiceKeyAuthenticator(
            s.service_api_keys, allow_unauthenticated=s.ALLOW_UNAUTHENTICATED_DEV and not s.is_production))

    @property
    def recorder(self) -> DecisionRecorder:
        return self._get("recorder", lambda: DecisionRecorder(PredictionLogger(self.settings.PREDICTION_LOG_PATH)))

    # Lifecycle
    def readiness(self) -> Dict[str, Dict[str, Any]]:
        """Report readiness for model-backed components."""
        out: Dict[str, Dict[str, Any]] = {}
        for name in ("frame_assessor", "occlusion_gate", "pad_model", "face_match"):
            try:
                component = getattr(self, name)
                out[name] = {"ready": True, "model_version": getattr(component, "model_version", None)}
            except Exception as exc:  # report, never crash the health check
                out[name] = {"ready": False, "error": str(exc)}
        return out

    def infrastructure(self) -> Dict[str, Dict[str, Any]]:
        """Check the storage, session and signing settings that captures depend on. Never raises."""
        import os
        import tempfile

        s = self.settings
        out: Dict[str, Dict[str, Any]] = {}
        try:
            store = self.capture_store
            if s.CAPTURE_STORE_BACKEND != "s3":
                root = s.CAPTURE_STORE_DIR
                root.mkdir(parents=True, exist_ok=True)
                fd, probe = tempfile.mkstemp(dir=root, prefix=".ready_")
                os.close(fd)
                os.unlink(probe)
            out["capture_store"] = {"ready": True, "backend": type(store).__name__}
        except Exception as exc:
            out["capture_store"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}
        if s.REDIS_URL:
            try:
                import redis

                client = redis.Redis.from_url(s.REDIS_URL, socket_timeout=2, socket_connect_timeout=2)
                try:
                    client.ping()
                finally:
                    client.close()
                out["session_store"] = {"ready": True, "backend": "redis"}
            except Exception as exc:
                out["session_store"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}
        else:
            out["session_store"] = {"ready": True, "backend": "memory",
                                    "warning": "REDIS_URL is not set: sessions are lost on restart"}
        try:
            signer = self.signer
            persistent = not signer.kid.endswith("-dev")
            out["result_signing"] = {"ready": persistent or not s.is_production, "persistent_key": persistent}
            if not persistent:
                out["result_signing"]["warning"] = "Throwaway signing key: signatures change on every restart"
        except Exception as exc:
            out["result_signing"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}
        return out

    def warmup(self) -> Dict[str, float]:
        """Load and run each model once; log failures without aborting startup."""
        import time

        import numpy as np
        from PIL import Image

        from liveness_service.core.types import FaceBox

        blank = Image.new("RGB", (640, 480), (128, 128, 128))
        rgb = np.asarray(blank)
        steps = {
            "frame_assessor": lambda: self.frame_assessor.analyze(blank),
            "evidence_builder": lambda: [m.measure(blank) for m in list(self.evidence_builder._pool.queue)],
            "occlusion_gate": lambda: self.occlusion_gate.analyze_frame(rgb, face_box=FaceBox(220, 140, 200, 200)),
            "pad_model": lambda: self.pad_model.evaluate_frame(rgb, face_box=FaceBox(220, 140, 200, 200)),
            "face_match": lambda: self.face_match_service,
            "liveness_service": lambda: self.liveness_service,
        }
        timings: Dict[str, float] = {}
        for name, step in steps.items():
            t0 = time.perf_counter()
            try:
                step()
                timings[name] = round((time.perf_counter() - t0) * 1000, 1)
            except Exception as exc:  # a missing model must not stop the service from starting
                logger.warning("warmup.%s failed: %s", name, exc)
        logger.info("warmup done %s", timings)
        return timings

    def close(self) -> None:
        with self._lock:
            for name, component in list(self._cache.items()):
                close = getattr(component, "close", None)
                if callable(close) and name in {"face_detector", "face_landmarker", "pad_model", "evidence_builder",
                                                "session_results", "liveness_callback_worker", "redis"}:
                    try:
                        close()
                    except Exception:
                        logger.exception("container.close_failed", extra={"component": name})
            self._cache.clear()
