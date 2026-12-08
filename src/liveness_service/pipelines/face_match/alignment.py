"""Five-point similarity alignment to the standard ArcFace 112x112 template."""
from __future__ import annotations

import cv2
import numpy as np

ALIGNED_SIZE = 112

# Reference landmarks used by ArcFace-family embeddings.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (rotation, uniform scale, translation) mapping src to dst.

    Umeyama (1991). Returns a 2x3 matrix usable with cv2.warpAffine.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[1] != 2 or len(src) < 2:
        raise ValueError("src and dst must be matching (N, 2) arrays with N >= 2")

    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    src_var = (src_c**2).sum() / len(src)
    if src_var < 1e-12:
        raise ValueError("Degenerate source points")

    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    rot = u @ np.diag(d) @ vt
    scale = (s * d).sum() / src_var
    trans = dst_mean - scale * rot @ src_mean
    return np.hstack([scale * rot, trans[:, None]])


def align_face(rgb: np.ndarray, five_points: np.ndarray, size: int = ALIGNED_SIZE) -> np.ndarray:
    """Warp an RGB uint8 image so the five points land on the ArcFace template."""
    template = ARCFACE_TEMPLATE * (size / ALIGNED_SIZE)
    matrix = estimate_similarity(five_points, template)
    return cv2.warpAffine(rgb, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
