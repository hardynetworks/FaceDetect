"""ArcFace recogniser (w600k_r50 / w600k_mbf): 5-point alignment + batched embedding."""
from __future__ import annotations

import cv2
import numpy as np

from .runtime import make_session

ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def align_face(img_rgb: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """Warp the face so its 5 landmarks match the ArcFace template. Returns uint8 [size,size,3]."""
    dst = ARCFACE_DST * (size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(np.asarray(landmarks, np.float32).reshape(5, 2), dst, method=cv2.LMEDS)
    if M is None:
        # degenerate landmarks: fall back to a plain similarity from the eyes
        src = np.asarray(landmarks, np.float32).reshape(5, 2)
        M = cv2.getAffineTransform(src[[0, 1, 3]], dst[[0, 1, 3]])
    return cv2.warpAffine(img_rgb, M, (size, size), borderValue=0.0)


class Embedder:
    def __init__(self, model_path: str, device: str = "auto", max_batch: int = 64):
        self.session = make_session(str(model_path), device)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        b = self.session.get_inputs()[0].shape[0]
        self.max_batch = int(b) if isinstance(b, int) and b > 0 else max_batch

    def embed_aligned(self, faces: list[np.ndarray] | np.ndarray) -> np.ndarray:
        """faces: N aligned RGB uint8 112x112 crops. Returns float32[N,512], L2-normalised."""
        n = len(faces)
        if n == 0:
            return np.zeros((0, 512), np.float32)
        out = []
        for i in range(0, n, self.max_batch):
            chunk = np.asarray(faces[i:i + self.max_batch], dtype=np.float32)
            blob = ((chunk - 127.5) / 127.5).transpose(0, 3, 1, 2)
            out.append(self.session.run([self.output_name], {self.input_name: np.ascontiguousarray(blob)})[0])
        emb = np.concatenate(out).astype(np.float32)
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        return emb

    def embed(self, img_rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        return self.embed_aligned([align_face(img_rgb, lm) for lm in landmarks])
