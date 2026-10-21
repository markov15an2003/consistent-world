"""Сборка мира"""

from __future__ import annotations
from .config import Config
from .world import World


def build_world(cfg: Config | None = None, device: str | None = None,
                sd_model: str | None = None, depth_model: str | None = None) -> World:

    cfg = cfg or Config()
    for k, v in (("device", device), ("sd_model", sd_model), ("depth_model", depth_model)):
        if v is not None:
            setattr(cfg, k, v)
    from .backends.depth import DepthAnythingMetric
    from .backends.generator import SDInpainter
    from .codec import SDVAECodec
    gen = SDInpainter(cfg)
    
    if cfg.codec_vae_dtype == "float32" and cfg.sd_dtype == "float16" and cfg.device != "cpu":
        import torch
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(cfg.sd_model, subfolder="vae",
                                            torch_dtype=torch.float32).to(cfg.device)
    else:
        vae = gen.vae
    depth = DepthAnythingMetric(cfg.depth_model, cfg.device, cfg.depth_far)
    return World(cfg, gen, depth, SDVAECodec(vae, cfg.device))
