"""Декодер представления: кадр под углом из сохранённых секторов панорамы"""

from __future__ import annotations
from collections import OrderedDict
import cv2
import numpy as np
from .geometry import wrap180, yaw_remap

_INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


"""Собирает изображения из сохранённых латентов, кэширует декодированные сектора и карты поворота"""
class PanoramaDecoder:

    """cfg — настройки; index — память с латентами; codec — превращает латент обратно в изображение"""
    def __init__(self, cfg, index, codec):
        self.cfg, self.index, self.codec = cfg, index, codec
        self._img: OrderedDict = OrderedDict()
        self._maps: dict = {}

    """Возвращает RGB-изображение сектора (key, i), декодированное из VAE, результат кэшируется"""
    def sector_image(self, key, i):
        k = (key, i)
        if k in self._img:
            self._img.move_to_end(k)
            return self._img[k]
        img = self.codec.decode(self.index.get(key, i))
        self._img[k] = img
        while len(self._img) > self.cfg.decode_cache:
            self._img.popitem(last=False)
        return img

    def forget(self, pairs):
        for p in pairs:
            self._img.pop(p, None)

    """Карта пересчёта пикселей для заданных размера кадра, FOV и относительного угла"""
    def _remap(self, size, hfov, rel):
        k = (size, round(hfov, 3), round(rel, 3))
        m = self._maps.get(k)
        if m is None:
            if len(self._maps) > 256:
                self._maps.clear()
            m = self._maps[k] = yaw_remap(size, hfov, self.cfg.sector_size, self.cfg.sector_fov, rel)
        return m

    """Строит кадр размером size с углом обзора hfov, смотрящий в направлении yaw из ячейки key"""
    def render(self, key, yaw: float, hfov: float, size):
        W, H = size
        num = np.zeros((H, W, 3), np.float32) #сумма (цвет * вес)
        den = np.zeros((H, W), np.float32) #сумма весов
        for i in self.index.sector_ids(key): #перебор все секторов ячейки
            rel = wrap180(yaw - self.cfg.center(i)) #угол между взглядом и центром сектора
            if abs(rel) >= (self.cfg.sector_fov + hfov) / 2: #сектор не пересекается с видом
                continue
            mx, my, valid, xs = self._remap(size, hfov, rel) #откуда брать пиксели в секторе
            if not valid.any():
                continue
            img = cv2.remap(self.sector_image(key, i), mx, my, _INTERP[self.cfg.remap_interp])
            #Вес пикселя: 1 в центре сектора, уменьшается к его краю
            w = np.where(valid, np.maximum(1.0 - np.abs(xs), 0.02), 0.0).astype(np.float32)
            num += img.astype(np.float32) * w[..., None]
            den += w
        valid = den > 0
        out = np.zeros((H, W, 3), np.uint8)
        out[valid] = np.rint(num[valid] / den[valid, None]).astype(np.uint8) #взвешенное среднее
        return out, valid
