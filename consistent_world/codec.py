"""Кодек изображение <-> латент"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class Codec(ABC):
    """Интерфейс кодека: любая реализация должна уметь кодировать и декодировать изображения."""

    @abstractmethod
    def encode(self, img: np.ndarray) -> np.ndarray:
        """RGB uint8 [H, W, 3] -> латент"""

    @abstractmethod
    def decode(self, latent: np.ndarray) -> np.ndarray:
        """Латент -> RGB uint8 [H, W, 3]"""


class SDVAECodec(Codec):

    """vae — загруженный AutoencoderKL; device — где запускать; σ (scaling_factor) — масштабирующий коэффициент SD"""
    def __init__(self, vae, device: str = "cuda"):
        import torch
        self.torch, self.vae, self.device = torch, vae, device
        self.sigma = float(getattr(vae.config, "scaling_factor", 0.18215))

    def encode(self, img):
        t = self.torch
        #uint8 [H, W, 3] -> тензор [1, 3, H, W] в диапазоне [-1, 1]
        x = t.from_numpy(img).permute(2, 0, 1)[None].float().div(127.5).sub(1.0)
        x = x.to(self.device, dtype=self.vae.dtype)
        with t.no_grad():
            #среднее латентного распределения (детерминированно) масштабируется на σ
            z = self.vae.encode(x).latent_dist.mean * self.sigma
        return z[0].float().cpu().numpy().astype(np.float16) #на CPU в float16

    def decode(self, latent):
        t = self.torch
        z = t.from_numpy(latent.astype(np.float32))[None].to(self.device, dtype=self.vae.dtype) / self.sigma
        with t.no_grad():
            x = self.vae.decode(z).sample
        x = ((x[0].float().clamp(-1, 1) + 1) * 127.5).round().byte() #[-1, 1] -> [0, 255]
        return x.permute(1, 2, 0).cpu().numpy() #[3, H, W] -> [H, W, 3]
