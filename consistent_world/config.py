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
    fusion_mode: str = "nearest" # nearest | average - как сливать виды соседей, перекрывающие одни и те же пиксели
    fusion_seam_px: int = 6 #полуширина полосы сглаживания на границе между источниками (когда nearest)
    graphcut_downscale: int = 2 #во сколько раз уменьшается изображение при поиске разреза (1 = полное разрешение)
    graphcut_iters: int = 2 #число проходов алгоритма a-расширений
    graphcut_prior: float = 0.002 #предпочтение ближайшего источника (стоимость пикселя самого дальнего источника)
    graphcut_seam_px: int = 4 #полуширина маски шва M_seam для inpainting (0 = шов не перерисовывается)
    poisson_band_px: int = 24 #ширина полосы пуассоновского смешивания вокруг шва (0 = выкл)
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
    warp_resample: str = "remap" # remap | splat - как переносить цвет при сдвиге камеры: интерполяцией или копированием ближайшего пикселя

    #obstacles
    obstacle_enabled: bool = True #подсистема препятствий включена
    obstacle_depth: float = 3.0 #D_wall - ближе этой глубины объект считается препятствием (в единицах глубины после depth_scale)
    obstacle_strip_margin: float = 0.25 #доля кадра сверху и снизу, исключаемая из поиска
    obstacle_near_frac: float = 0.5 #столбец - препятствие, если доля близких пикселей полосы в нём не меньше этой
    obstacle_min_width_px: int = 16 #участки уже этого числа столбцов отбрасываются
    obstacle_depth_jump: float = 0.3 #|Δ ln глубины|: скачок глубины, разделяющий два объекта, допуск глубины внутри одного объекта
    obstacle_merge_dist: float = 0.75 #макс расстояние, на котором два наблюдения считаются одним ребром (мировые единицы)
    obstacle_merge_angle: float = 25.0 #макс угол между наблюдениями одного ребра, градусы
    obstacle_confirm_count: int = 2 #число разных ячеек, из которых ребро должно быть замечено, чтобы считаться подтверждённым
    obstacle_player_radius: float = 0.35 #ближе этого расстояния к подтверждённому ребру приближаться нельзя
    obstacle_texture_mode: str = "ip_adapter" # ip_adapter | paste | none - как воспроизводить текстуру препятствия
    obstacle_texture_px: int = 128 #сторона квадратного фрагмента, кодируемого в дескриптор L_wall, кратно 8
    obstacle_ip_scale: float = 0.6 #сила IP-Adapter (0..1)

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
    ip_adapter_repo: str = "h94/IP-Adapter" #репозиторий весов IP-Adapter (нужен при obstacle_texture_mode = ip_adapter)
    ip_adapter_weight: str = "ip-adapter_sd15.bin" #файл весов в подпапке models/ репозитория

    # misc
    jpeg_quality: int = 88
    debug_dir: str | None = None


    """Размер сектора (ширина, высота) в пикселях"""
    @property
    def sector_size(self):
        return (self.sector_width, self.sector_height)

    """Размер кадра игрока (ширина, высота) в пикселях"""
    @property
    def view_size(self):
        return (self.view_width, self.view_height)

    """угловой шаг между центрами соседних секторов панорамы (градусы)"""
    @property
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
        assert self.fusion_mode in ("graphcut", "nearest", "average"), "fusion_mode: graphcut | nearest | average"
        assert self.graphcut_downscale >= 1 and self.graphcut_iters >= 1, "graphcut_downscale и graphcut_iters должны быть >= 1"
        assert self.graphcut_prior >= 0.0, "graphcut_prior не может быть отрицательным"
        assert self.graphcut_seam_px >= 0 and self.poisson_band_px >= 0, "graphcut_seam_px и poisson_band_px не могут быть отрицательными"
        assert self.remap_interp in ("linear", "cubic", "lanczos")
        assert self.seed_mode in ("per_call", "fixed")
        assert self.sd_scheduler in ("default", "euler_a", "dpmpp_2m", "ddim", "unipc")
        assert self.sd_dtype in ("float16", "float32") and self.codec_vae_dtype in ("float16", "float32")
        assert 0.0 <= self.sd_strength <= 1.0
        assert 0.0 <= self.obstacle_strip_margin < 0.5, "obstacle_strip_margin должен быть в [0, 0.5)"
        assert 0.0 < self.obstacle_near_frac <= 1.0, "obstacle_near_frac должен быть в (0, 1]"
        assert self.obstacle_depth > 0 and self.obstacle_depth_jump > 0 and self.obstacle_merge_dist > 0, \
            "obstacle_depth, obstacle_depth_jump и obstacle_merge_dist должны быть > 0"
        assert self.obstacle_min_width_px >= 1 and self.obstacle_confirm_count >= 1, \
            "obstacle_min_width_px и obstacle_confirm_count должны быть >= 1"
        assert 0.0 <= self.obstacle_merge_angle < 90.0, "obstacle_merge_angle должен быть в [0, 90)"
        assert self.obstacle_player_radius >= 0.0, "obstacle_player_radius не может быть отрицательным"
        assert self.obstacle_texture_mode in ("ip_adapter", "paste", "none"), \
            "obstacle_texture_mode: ip_adapter | paste | none"
        assert self.obstacle_texture_px >= 16 and self.obstacle_texture_px % 8 == 0, \
            "obstacle_texture_px должен быть >= 16 и кратен 8"
        assert 0.0 <= self.obstacle_ip_scale <= 1.0, "obstacle_ip_scale должен быть в [0, 1]"


# Разделы settings.json
SECTIONS = {
    "world": ["cell", "step", "n_sectors", "sector_fov", "view_hfov", "sector_width", "sector_height", "view_width", "view_height"],
    "memory": ["memory_window", "decode_cache"],
    "neighbors": ["check_length", "max_sources", "min_source_coverage", "fusion_mode", "fusion_seam_px", "graphcut_downscale",
                  "graphcut_iters", "graphcut_prior", "graphcut_seam_px", "poisson_band_px", "hole_dilate_px", "feather_px",
                  "cover_margin_deg", "seam_color_match", "seam_color_sigma", "seam_color_falloff"],
    "warp": ["stretch_limit", "depth_edge_thresh", "depth_edge_dilate", "depth_guided_radius", "depth_guided_eps", "depth_scale", "remap_interp", "warp_resample"],
    "obstacles": ["obstacle_enabled", "obstacle_depth", "obstacle_strip_margin", "obstacle_near_frac", "obstacle_min_width_px",
                  "obstacle_depth_jump", "obstacle_merge_dist", "obstacle_merge_angle", "obstacle_confirm_count",
                  "obstacle_player_radius", "obstacle_texture_mode", "obstacle_texture_px", "obstacle_ip_scale"],
    "generation": ["prompt", "prompt_suffix", "negative_prompt", "seed", "seed_mode", "sd_steps",
                   "sd_guidance", "sd_strength", "sd_scheduler", "sd_padding_mask_crop", "context_sharpen"],
    "models": ["device", "sd_model", "sd_dtype", "sd_attention_slicing", "codec_vae_dtype", "depth_model", "depth_far",
               "ip_adapter_repo", "ip_adapter_weight"],
    "misc": ["jpeg_quality", "debug_dir"],
}

# Параметры, определяющие устройство хранимых секторов
STRUCTURAL = {"cell", "n_sectors", "sector_fov", "sector_width", "sector_height"}
# Параметры загрузки моделей
RESTART = {"device", "sd_model", "sd_dtype", "sd_attention_slicing", "codec_vae_dtype", "depth_model",
           "ip_adapter_repo", "ip_adapter_weight"}
# Параметры, которые в JSON могут быть null
NULLABLE = {"memory_window": int, "stretch_limit": float, "depth_edge_thresh": float, "sd_padding_mask_crop": int, "debug_dir": str}

# Параметры с фиксированным набором значений (в клиенте показываются выпадающим списком)
CHOICES = {
    "fusion_mode": ["graphcut", "nearest", "average"],
    "remap_interp": ["linear", "cubic", "lanczos"],
    "warp_resample": ["remap", "splat"],
    "seed_mode": ["per_call", "fixed"],
    "sd_scheduler": ["default", "euler_a", "dpmpp_2m", "ddim", "unipc"],
    "sd_dtype": ["float16", "float32"],
    "codec_vae_dtype": ["float16", "float32"],
    "device": ["cuda", "cpu"],
    "obstacle_texture_mode": ["ip_adapter", "paste", "none"],
}
