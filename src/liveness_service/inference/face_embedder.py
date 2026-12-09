"""Face recognition embedding models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, Sequence

import numpy as np

from liveness_service.inference.base import OnnxModel


class FaceEmbedder(Protocol):
    """Anything that turns aligned 112x112 RGB faces into L2-normalised vectors."""

    model_version: str

    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray: ...

    def embed_many(self, faces: Sequence[np.ndarray]) -> list[np.ndarray]: ...


@dataclass(frozen=True)
class EmbedderPreprocess:
    color: str = "RGB"  # channel order the model expects
    mean: float = 127.5
    std: float = 127.5
    flip_tta: bool = False  # average with the horizontally flipped face (doubles cost)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError("Embedding has zero or invalid norm")
    return vec / norm


class OnnxFaceEmbedder(OnnxModel):
    """ArcFace/CosFace/AdaFace-style ONNX backbone with a single 112x112 image input."""

    def __init__(self, path: Path, version: str, preprocess: EmbedderPreprocess = EmbedderPreprocess(),
                 providers: Optional[Sequence[str]] = None, intra_op_threads: int = 0):
        super().__init__(path, version, providers, intra_op_threads)
        self._nhwc = len(self.input_shape) == 4 and self.input_shape[-1] == 3
        self._pre = preprocess

    def _to_tensor(self, faces: np.ndarray) -> np.ndarray:
        arr = faces.astype(np.float32)
        if self._pre.color == "BGR":
            arr = arr[..., ::-1]
        arr = (arr - self._pre.mean) / self._pre.std
        if not self._nhwc:
            arr = np.transpose(arr, (0, 3, 1, 2))
        return np.ascontiguousarray(arr, dtype=np.float32)

    def embed_many(self, faces: Sequence[np.ndarray]) -> list[np.ndarray]:
        batch = list(faces)
        if self._pre.flip_tta:
            batch += [f[:, ::-1, :] for f in faces]
        out = self.session.run(None, {self.input_name: self._to_tensor(np.stack(batch))})[0]
        out = out.reshape(len(batch), -1)
        n = len(faces)
        return [l2_normalize(out[i] + out[i + n] if self._pre.flip_tta else out[i]) for i in range(n)]

    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray:
        return self.embed_many([aligned_rgb])[0]
