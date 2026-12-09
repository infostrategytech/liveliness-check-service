"""Base classes for every model wrapper.

A wrapper owns one loaded model, exposes its version, and knows how to build itself from the registry.
Pipelines depend on wrappers, never on onnxruntime or mediapipe directly.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Optional, Sequence

import numpy as np

from liveness_service.registry.model_registry import ModelRegistry, ModelSpec


class InferenceModel:
    """Common identity for loaded models."""

    def __init__(self, path: Path, version: str):
        self.path = Path(path)
        self.version = version

    @property
    def model_version(self) -> str:  # kept for API responses that report model_version
        return self.version

    def close(self) -> None:
        """Release native resources. No-op by default."""

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class OnnxModel(InferenceModel):
    """A single ONNX Runtime session with one image input."""

    def __init__(self, path: Path, version: str, providers: Optional[Sequence[str]] = None,
                 intra_op_threads: int = 0):
        import onnxruntime as ort

        super().__init__(path, version)
        opts = ort.SessionOptions()
        if intra_op_threads:
            opts.intra_op_num_threads = intra_op_threads
        self.session = ort.InferenceSession(str(self.path), sess_options=opts,
                                            providers=list(providers or ["CPUExecutionProvider"]))
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = list(inp.shape)
        self.output_name = self.session.get_outputs()[0].name

    def run(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: tensor})[0]

    @staticmethod
    def resolve(registry: ModelRegistry, key: str, production: bool) -> tuple[ModelSpec, Path]:
        return registry.resolve(key, production=production)


class MediaPipeModel(InferenceModel):
    """A MediaPipe Tasks model in IMAGE mode. Task objects are not thread-safe; callers serialise access."""

    def __init__(self, path: Path, version: str):
        import mediapipe as mp

        super().__init__(path, version)
        self._mp = mp
        self._task = None
        self._lock = Lock()  # serialises calls; one model instance can be shared across pipelines

    def _infer(self, rgb: np.ndarray):
        with self._lock:
            return self._task.detect(self._image(rgb))

    def _image(self, rgb: np.ndarray):
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    def close(self) -> None:
        if self._task is not None:
            self._task.close()
            self._task = None
