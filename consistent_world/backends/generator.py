"""Генеративная модель для инпейнтинга недостающих пикселей"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class Generator(ABC):

    @abstractmethod
    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str, seed: int,
                reference: np.ndarray | None = None) -> np.ndarray:
        """
        image uint8 [H, W, 3]; mask bool [H, W] -> uint8 [H, W, 3]
        reference — необязательное изображение-образец (текстура препятствия), если supports_reference = True
        """

    """Может ли генератор использовать reference"""
    @property
    def supports_reference(self) -> bool:
        return False

    @abstractmethod
    def seed_image(self, size, seed: int) -> np.ndarray:
        """Стартовый кадр размера size = (W, H) для первой позиции мира"""


class SDInpainter(Generator):

    def __init__(self, cfg):
        #Загрука модели SD inpainting (при первом запуске скачка весов) и перенос на устройство
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        self.cfg, self.torch = cfg, torch
        dtype = torch.float16 if (cfg.sd_dtype == "float16" and cfg.device != "cpu") else torch.float32
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            cfg.sd_model, torch_dtype=dtype, safety_checker=None).to(cfg.device)
        self.pipe.set_progress_bar_config(disable=True)
        if cfg.sd_attention_slicing:
            self.pipe.enable_attention_slicing() #экономия VRAM, меньше скорость
        self._orig_sched = self.pipe.scheduler
        self._sched_name = "default"
        self.ip_ready = False #загружен ли IP-Adapter
        self._load_ip_adapter()

    @property
    def supports_reference(self):
        return self.ip_ready

    """
    Подключает IP-Adapter: текстура препятствия подаётся как визуальное условие (cross-attention по признакам CLIP изображения),
    чтобы препятствие воспроизводилось с тем же внешним видом. При ошибке загрузки работает режим paste.
    """
    def _load_ip_adapter(self):
        c = self.cfg
        if not (c.obstacle_enabled and c.obstacle_texture_mode == "ip_adapter"):
            return
        try:
            self.pipe.load_ip_adapter(c.ip_adapter_repo, subfolder="models", weight_name=c.ip_adapter_weight)
            self.pipe.set_ip_adapter_scale(0.0)
            self.ip_ready = True
        except Exception as e:
            print(f"IP-Adapter не загружен ({type(e).__name__}: {e}); текстура препятствий будет вклеиваться напрямую (paste)",
                  flush=True)

    @property
    def vae(self):
        return self.pipe.vae


    """Подменяет планировщик диффузии, если в настройках другой"""
    def _sync_scheduler(self):
        name = self.cfg.sd_scheduler
        if name == self._sched_name:
            return
        if name == "default":
            self.pipe.scheduler = self._orig_sched
        else:
            import diffusers
            cls = {"euler_a": diffusers.EulerAncestralDiscreteScheduler,
                   "dpmpp_2m": diffusers.DPMSolverMultistepScheduler,
                   "ddim": diffusers.DDIMScheduler,
                   "unipc": diffusers.UniPCMultistepScheduler}[name]
            self.pipe.scheduler = cls.from_config(self._orig_sched.config)
        self._sched_name = name


    """Достраивает область mask изображения image по тексту prompt, reference - образец текстуры для IP-Adapter"""
    def inpaint(self, image, mask, prompt, seed, reference=None):
        from PIL import Image
        c = self.cfg
        self._sync_scheduler()
        H, W = mask.shape
        g = self.torch.Generator(device=c.device).manual_seed(int(seed))
        kw = dict(prompt=prompt + c.prompt_suffix, negative_prompt=c.negative_prompt,
                  image=Image.fromarray(image),
                  mask_image=Image.fromarray(mask.astype(np.uint8) * 255), #маска: 255 = генерировать
                  height=H, width=W, num_inference_steps=c.sd_steps,
                  guidance_scale=c.sd_guidance, strength=c.sd_strength, generator=g)
        if c.sd_padding_mask_crop: #перерисовка вокруг маски в полном разрешении
            kw["padding_mask_crop"] = int(c.sd_padding_mask_crop)
        if self.ip_ready:
            #С загруженным адаптером UNet требует изображение на каждом вызове
            #без референса подаётся серая заглушка с нулевой силой, то есть результат не меняется
            use = reference is not None
            ref = reference if use else np.full((224, 224, 3), 127, np.uint8)
            kw["ip_adapter_image"] = Image.fromarray(np.ascontiguousarray(ref))
            self.pipe.set_ip_adapter_scale(float(c.obstacle_ip_scale) if use else 0.0)
        return np.array(self.pipe(**kw).images[0])


    def seed_image(self, size, seed):
        full = np.ones((size[1], size[0]), bool) # маска на весь кадр
        return self.inpaint(np.zeros((size[1], size[0], 3), np.uint8), full, self.cfg.prompt, seed)
