"""Параметры метода и моделей"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Config:
    #world
    cell: float = 0.5 #Δ - шаг сетки позиций (мировые единицы)
    step: float = 0.5 #s - шаг перемещения; Δ <= s <= 2Δ
    n_sectors: int = 6 #n_φ - секторов на панораму; δφ = 360/n_φ
    sector_fov: float = 100.0 #угловой размер сектора, градусы (> δφ)
    view_hfov: float = 90.0 #горизонтальное поле зрения камеры игрока (<= sector_fov)
    sector_width: int = 512 #размер сектора, кратно 8
    sector_height: int = 384
    view_width: int = 640
    view_height: int = 480

    #memory
    memory_window: int | None = None #None = полная память, N = помнить N последних ячеек
    decode_cache: int = 64 #сколько декодированных секторов держать в кэше

    #neighbors
    check_length: float = 2.0 #CHECK_length - радиус поиска соседей
    max_sources: int = 3 #m - максимум соседних ячеек-источников
    min_source_coverage: float = 0.15 #источник с меньшей долей валидных пикселей пропускается
    hole_dilate_px: int = 12 #расширение маски дыр - полоса, перегенерируемая у стыка
    feather_px: int = 16 #размытие границы
    cover_margin_deg: float = 5.0 #запас у края сектора при проверке покрытия
    seam_color_match: float = 0.8 #выравнивание цвета сгенерированного по кольцу известных пикселей у стыка
    seam_color_sigma: float = 24.0 #масштаб сглаживания поправки, px
    seam_color_falloff: float = 48.0 #на какую глубину внутрь дыры действует поправка, px

    #warp
    stretch_limit: float | None = 2.0 #пиксели, растянутые сильнее, считаются дырами
    depth_edge_thresh: float | None = 0.25 #|Δ ln глубины| между соседями выше порога = граница
    depth_edge_dilate: int = 1 #расширение маски краёв глубины, px
    depth_guided_radius: int = 8 #радиус направляющего фильтра - подтягивает границы глубины к границам RGB
    depth_guided_eps: float = 1e-3 # меньше - сильнее привязка к границам RGB
    depth_scale: float = 1.0 #множитель метрической глубины
    remap_interp: str = "cubic" # linear | cubic | lanczos

    #generation
    prompt: str = "a lush green forest clearing, stylized 3D game, soft light"
    prompt_suffix: str = ", sharp focus, highly detailed"
    negative_prompt: str = "blurry, low quality, lowres, text, watermark, artifacts, jpeg artifacts"
    seed: int = 0
    seed_mode: str = "per_call" # per_call (разный seed на сектор) | fixed
    sd_steps: int = 30
    sd_guidance: float = 7.5
    sd_strength: float = 1.0
    sd_scheduler: str = "default" # default | euler_a | dpmpp_2m | ddim | unipc
    sd_padding_mask_crop: int | None = None # inpaint вокруг маски в большем разрешении (px отступа)
    context_sharpen: float = 0.0 #маска на известных пикселях перед inpainting (0 = выкл., 0.3–0.6)

    #models
    device: str = "cuda"
    sd_model: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    sd_dtype: str = "float16"
    sd_attention_slicing: bool = False
    codec_vae_dtype: str = "float32"
    depth_model: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    depth_far: float = 80.0

    # misc
    jpeg_quality: int = 88
    debug_dir: str | None = None



    @property
    """Размер сектора (ширина, высота) в пикселях"""
    def sector_size(self):
        return (self.sector_width, self.sector_height)

    @property
    """Размер кадра игрока (ширина, высота) в пикселях"""
    def view_size(self):
        return (self.view_width, self.view_height)

    @property
    """угловой шаг между центрами соседних секторов панорамы (градусы)"""
    def delta_phi(self) -> float:
        return 360.0 / self.n_sectors

    """Направление центра сектора номер i в градусах. Номера берутся по кругу."""
    def center(self, i: int) -> float:
        return (i % self.n_sectors) * self.delta_phi

    def validate(self) -> None:
        assert self.cell > 0 and self.cell <= self.step <= 2 * self.cell, "нарушено Δ <= s <= 2Δ"
        assert self.n_sectors >= 3
        assert self.sector_fov > 360.0 / self.n_sectors, "сектора не перекрываются (sector_fov <= δφ)"
        assert self.view_hfov <= self.sector_fov, "view_hfov больше sector_fov"
        assert self.check_length >= 2 * self.step, "следует check_length >= 2s"
        assert self.sector_width % 8 == 0 and self.sector_height % 8 == 0, "размер сектора кратен 8"
        assert self.remap_interp in ("linear", "cubic", "lanczos")
        assert self.seed_mode in ("per_call", "fixed")
        assert self.sd_scheduler in ("default", "euler_a", "dpmpp_2m", "ddim", "unipc")
        assert self.sd_dtype in ("float16", "float32") and self.codec_vae_dtype in ("float16", "float32")
        assert 0.0 <= self.sd_strength <= 1.0


# Разделы settings.json
SECTIONS = {
    "world": ["cell", "step", "n_sectors", "sector_fov", "view_hfov", "sector_width", "sector_height", "view_width", "view_height"],
    "memory": ["memory_window", "decode_cache"],
    "neighbors": ["check_length", "max_sources", "min_source_coverage", "hole_dilate_px", "feather_px",
                  "cover_margin_deg", "seam_color_match", "seam_color_sigma", "seam_color_falloff"],
    "warp": ["stretch_limit", "depth_edge_thresh", "depth_edge_dilate", "depth_guided_radius", "depth_guided_eps", "depth_scale", "remap_interp"],
    "generation": ["prompt", "prompt_suffix", "negative_prompt", "seed", "seed_mode", "sd_steps",
                   "sd_guidance", "sd_strength", "sd_scheduler", "sd_padding_mask_crop", "context_sharpen"],
    "models": ["device", "sd_model", "sd_dtype", "sd_attention_slicing", "codec_vae_dtype", "depth_model", "depth_far"],
    "misc": ["jpeg_quality", "debug_dir"],
}

# Параметры, определяющие устройство хранимых секторов
STRUCTURAL = {"cell", "n_sectors", "sector_fov", "sector_width", "sector_height"}
# Параметры загрузки моделей
RESTART = {"device", "sd_model", "sd_dtype", "sd_attention_slicing", "codec_vae_dtype", "depth_model"}
# Параметры, которые в JSON могут быть null
NULLABLE = {"memory_window": int, "stretch_limit": float, "depth_edge_thresh": float, "sd_padding_mask_crop": int, "debug_dir": str}
