"""Постобработка карты глубины перед переносом пикселей"""

from __future__ import annotations
import cv2
import numpy as np

"""
Направляющий фильтр
I — яркость кадра; p — логарифм глубины; r — радиус окна в пикселях; eps — регуляризация
Границы глубины подтягиваются к границам объектов на картинке, чтобы ликвидировать разрывы в изображении
"""
def guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1) #размер окна
    box = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REPLICATE) #среднее в окне
    mI, mp = box(I), box(p) #локальные средние
    cov = box(I * p) - mI * mp #локальная ковариация I и p
    var = box(I * I) - mI * mI #локальная дисперсия I
    a = cov / (var + eps) #коэффициенты линейной модели p ≈ a*I + b
    b = mp - a * mI
    return box(a) * I + box(b) #усреднённая линейная модель


"""Масштабирует глубину в соответствии с RGB"""
def refine_depth(depth: np.ndarray, rgb: np.ndarray, cfg) -> np.ndarray:
    d = depth.astype(np.float32)
    if cfg.depth_scale != 1.0:
        d = d * cfg.depth_scale
    if cfg.depth_guided_radius > 0:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        ld = np.log(np.maximum(d, 1e-3)).astype(np.float32)
        d = np.exp(guided_filter(g, ld, int(cfg.depth_guided_radius), float(cfg.depth_guided_eps)))
    return d.astype(np.float32)
