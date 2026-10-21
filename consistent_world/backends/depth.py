"""Оценка метрической глубины по изображению"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class DepthEstimator(ABC):

    @abstractmethod
    def estimate(self, rgb: np.ndarray, K) -> np.ndarray: #rgb uint8 [H, W, 3] -> глубина float32 [H, W] (z-координата вдоль оптической оси, метры)"""


class DepthAnythingMetric(DepthEstimator):
    """Depth Anything V2 (метрическая версия) через transformers"""

    def __init__(self, model_id="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf", device="cuda", far=80.0):
        from transformers import pipeline
        import torch
        self.torch, self.far = torch, far
        self.pipe = pipeline("depth-estimation", model=model_id, device=0 if device == "cuda" else -1)

    def estimate(self, rgb, K):
        from PIL import Image
        out = self.pipe(Image.fromarray(rgb))
        d = as_nchw(out["predicted_depth"])
        d = self.torch.nn.functional.interpolate(d.float(), size=rgb.shape[:2], mode="bicubic", align_corners=False)[0, 0]
        return d.clamp(0.3, self.far).float().cpu().numpy()

"""Приводит тензор глубины к виду (N, C, H, W)"""
def as_nchw(d):
    if d.ndim == 2:
        return d[None, None] #(H, W) -> (1, 1, H, W)
    if d.ndim == 3:
        return d[None] #(C, H, W) -> (1, C, H, W)
    if d.ndim == 4:
        return d
    raise ValueError(f"неожиданная форма карты глубины: {tuple(d.shape)}")
