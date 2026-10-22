"""Создание нового сектора панорамы (источники -> слияние -> inpainting дыр -> запись в память)"""

from __future__ import annotations
import math
import time
import cv2
import numpy as np
from .depthutil import refine_depth
from .geometry import forward_warp, intrinsics, world_to_cam


class SectorSynthesizer:
    
    def __init__(self, cfg, index, decoder, generator, depth, codec):
        self.cfg, self.index, self.decoder = cfg, index, decoder
        self.generator, self.depth, self.codec = generator, depth, codec
        self.n_generated = 0   #сколько секторов уже создано

    """Записывает готовое изображение как сектор без генерации (стартовый кадр мира)"""
    def put_seed(self, key, i, image):
        self.index.put(key, i, self.codec.encode(image))

    """Выравнивание цвета и яркости сгенерированного изображения по известным пикселям у границы дыры"""
    def _seam_match(self, fused, gen, mask):
        c = self.cfg
        if c.seam_color_match <= 0:
            return gen
        ring_w = max(6, int(c.seam_color_sigma // 2)) #ширина кольца известных пикселей
        k = 2 * ring_w + 1
        ring = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~mask
        if ring.sum() < 50:
            return gen
        w = ring.astype(np.float32)
        # разность цветов только на кольце
        d = (fused.astype(np.float32) - gen.astype(np.float32)) * w[..., None]
        sg = float(c.seam_color_sigma)
        num = cv2.GaussianBlur(d, (0, 0), sg) #сглаженная сумма разностей
        den = cv2.GaussianBlur(w, (0, 0), sg) #сглаженное число пикселей кольца
        # нормированная свёртка (средняя разность в окрестности каждого пикселя)
        corr = np.where(den[..., None] > 1e-3, num / np.maximum(den, 1e-3)[..., None], 0.0)
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) #расстояние внутрь дыры от границы
        fall = np.exp(-dist / max(float(c.seam_color_falloff), 1e-3)) #затухание поправки вглубь
        out = gen.astype(np.float32) + c.seam_color_match * corr * (fall * mask)[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)


    """
    Отладка - сохранение промежуточных изображений синтеза в cfg.debug_dir (если папка задана)
    
    1_fused — что подали в SD; 2_mask — маска дыр; 3_gen — ответ SD;
    3b_gen_matched — ответ после выравнивания цвета; 4_final — итог;
    sources.json — откуда взяты пиксели
    """
    def _dump(self, key, i, fused, mask, gen_raw, gen, final, srcs):
        d = self.cfg.debug_dir
        if not d:
            return
        import json, os
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, f"{self.n_generated:04d}_k{key[0]}_{key[1]}_s{i}")
        w = lambda name, im: cv2.imwrite(f"{base}_{name}.png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        w("1_fused", fused)
        if mask is not None:
            cv2.imwrite(f"{base}_2_mask.png", mask.astype(np.uint8) * 255)
            w("3_gen", gen_raw)
            w("3b_gen_matched", gen)
        w("4_final", final)
        json.dump(srcs, open(f"{base}_sources.json", "w"), indent=1)


    """
    Создание и запись в память сектора i ячейки key

        Шаги: (1) собрать то, что уже известно, из секторов этой ячейки и из соседних ячеек;
        (2) слить источники в одно изображение; (3) найти дыры и дорисовать их моделью;
        (4) выровнять цвет и аккуратно вклеить результат; (5) закодировать и записать.
    """
    def synthesize(self, key, i) -> dict:
        t0 = time.perf_counter()
        cfg = self.cfg
        size, fov, yaw = cfg.sector_size, cfg.sector_fov, cfg.center(i)
        W, H = size
        K = intrinsics(size, fov) #параметры камеры (фокус, главная точка)
        num = np.zeros((H, W, 3), np.float32) # накопитель - сумма (цвет * вес) по источникам
        den = np.zeros((H, W), np.float32) # накопитель - сумма весов
        srcs = [] # описание использованных источников

        # Источник 1: уже существующие сектора этой же ячейки (поворот к нужному направлению)
        cell_rgb, cell_valid = self.decoder.render(key, yaw, fov, size)
        if cell_valid.any():
            num[cell_valid] += cell_rgb[cell_valid]
            den[cell_valid] += 1.0 #вес 1 - свои сектора надёжнее всех остальных
            srcs.append({"type": "cell", "coverage": float(cell_valid.mean())})

        # Источник 2: соседние посещённые ячейки (перенос по глубине при сдвиге камеры)
        used = 0
        for nkey, dist in self.index.neighbors(key, cfg.check_length / cfg.cell): #ближайшие первыми
            if used >= cfg.max_sources: #берём не более m соседей
                break
            # Вид соседа в том же yaw и с теми же параметрами камеры, что у создаваемого сектора
            s_rgb, s_valid = self.decoder.render(nkey, yaw, fov, size)
            cov = float(s_valid.mean()) #какая доля кадра у соседа вообще известна
            if cov < cfg.min_source_coverage:
                continue
            # Метрическая глубина вида соседа, дополнительно уточнённая по краям объектов
            depth = refine_depth(self.depth.estimate(s_rgb, K), s_rgb, cfg)
            dx = (key[0] - nkey[0]) * cfg.cell #на сколько камера сместилась от соседа к нашей ячейке
            dy = (key[1] - nkey[1]) * cfg.cell
            # Перенос пикселей соседа в новую позицию камеры
            w_rgb, w_valid, _ = forward_warp(s_rgb, depth, K, world_to_cam(dx, dy, yaw), s_valid,
                                             stretch_limit=cfg.stretch_limit,
                                             edge_thresh=cfg.depth_edge_thresh,
                                             edge_dilate=cfg.depth_edge_dilate)
            w_valid &= ~cell_valid # там, где свои сектора, соседей не берём
            if not w_valid.any():
                continue
            alpha = math.exp(-dist) #вес соседа - чем ближе, тем больше доверие
            num[w_valid] += w_rgb[w_valid].astype(np.float32) * alpha
            den[w_valid] += alpha
            srcs.append({"type": "neighbor", "key": list(nkey), "dist_cells": dist,
                         "coverage": float(w_valid.mean())})
            used += 1

        #  Слияние (усреднение источников с их весами)
        known = den > 0 #пиксели, у которых хотя бы один источник
        fused = np.zeros((H, W, 3), np.uint8) #слитое изображение (в дырах чёрное)
        fused[known] = np.rint(num[known] / den[known, None]).astype(np.uint8)
        if cfg.context_sharpen > 0 and known.any():
            blur = cv2.GaussianBlur(fused, (0, 0), 1.2).astype(np.float32)
            sharp = np.clip(fused.astype(np.float32) + cfg.context_sharpen * (fused - blur), 0, 255)
            fused[known] = np.rint(sharp[known]).astype(np.uint8)

        # Дыры и inpainting
        hole = ~known #пиксели, которых не знает ни один источник
        gen = gen_raw = mask = None
        if hole.any():
            # Маска inpainting = дыры, расширенные на hole_dilate_px
            k = 2 * cfg.hole_dilate_px + 1
            mask = cv2.dilate(hole.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
            # Seed либо один и тот же, либо разный для каждого сектора (чтобы они не повторяли друг друга)
            if cfg.seed_mode == "fixed":
                seed = cfg.seed
            else:
                seed = cfg.seed + 7919 * self.n_generated + 31 * i
            gen_raw = self.generator.inpaint(fused, mask, cfg.prompt, seed) #вызов SD на сектор
            gen = self._seam_match(fused, gen_raw, mask) #выравнивание цвета на шве
            # Внутри маски берём результат модели, снаружи — известные пиксели, на границе — переход шириной feather_px
            fb = 2 * cfg.feather_px + 1
            soft = np.maximum(mask.astype(np.float32),
                              cv2.GaussianBlur(mask.astype(np.float32), (fb, fb), 0))
            final = np.rint(fused * (1 - soft[..., None]) + gen * soft[..., None]).astype(np.uint8)
        else:
            final = fused # дыр нет - сектор целиком собран из известного

        # Запись
        self._dump(key, i, fused, mask, gen_raw, gen, final, srcs)
        self.index.put(key, i, self.codec.encode(final))  #кодируем VAE и записываем
        self.n_generated += 1
        return {"key": list(key), "sector": i, "sources": srcs,
                "hole_frac": float(hole.mean()), "ms": (time.perf_counter() - t0) * 1000}
