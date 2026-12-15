"""Создание нового сектора панорамы (источники -> слияние -> inpainting дыр -> запись в память)"""

from __future__ import annotations
import math
import time
import cv2
import numpy as np
from .depthutil import refine_depth
from .decoder import _INTERP
from .geometry import forward_warp, intrinsics, world_to_cam
from .obstacles import detect_obstacles, paste_texture, wall_footprint
from .seam import available as graphcut_available, fuse_graphcut, poisson_seam_blend, seam_pixels


def smooth_seams(fused: np.ndarray, labels: np.ndarray, px: int) -> np.ndarray:
    """
    Сглаживает изображение вдоль границ между источниками (режим слияния nearest).

    labels — номер источника каждого пикселя (0 — пиксель не известен ни одному источнику).
    Граница — пиксели, рядом с которыми есть известный пиксель другого источника.
    В полосе шириной px по обе стороны от неё результат плавно переходит к размытому варианту.
    """
    if px <= 0:
        return fused
    k3 = np.ones((3, 3), np.uint8)
    known = labels > 0
    hi = cv2.dilate(labels, k3) #наибольший номер источника в окрестности (неизвестные = 0)
    lo = cv2.erode(np.where(known, labels, 255).astype(np.uint8), k3) #наименьший номер (неизвестные = 255)
    seam = known & (hi != lo) #рядом есть известный пиксель другого источника
    if not seam.any():
        return fused
    dist = cv2.distanceTransform((~seam).astype(np.uint8), cv2.DIST_L2, 3) #расстояние до границы
    w = np.clip(1.0 - dist / float(px), 0.0, 1.0)[..., None] * known[..., None] #1 на границе, 0 за её полосой
    sigma = max(1.0, px / 2.0)
    kf = known.astype(np.float32)
    num = cv2.GaussianBlur(fused.astype(np.float32) * kf[..., None], (0, 0), sigma)
    den = np.maximum(cv2.GaussianBlur(kf, (0, 0), sigma), 1e-3)[..., None]
    out = fused.astype(np.float32) * (1.0 - w) + (num / den) * w
    res = fused.copy()
    res[known] = np.clip(np.rint(out[known]), 0, 255).astype(np.uint8)
    return res

class SectorSynthesizer:
    
    def __init__(self, cfg, index, decoder, generator, depth, codec, obstacles):
        self.cfg, self.index, self.decoder = cfg, index, decoder
        self.generator, self.depth, self.codec = generator, depth, codec
        self.obstacles = obstacles #граф препятствий (obstacles.ObstacleGraph)
        self.n_generated = 0 #сколько секторов уже создано
        self._warned_ip = False #предупреждение об отсутствии IP-Adapter уже выводилось

    """Записывает готовое изображение как сектор без генерации (стартовый кадр мира)"""
    def put_seed(self, key, i, image):
        self.index.put(key, i, self.codec.encode(image))
        self._observe_obstacles(key, i, image) #препятствия в стартовом кадре тоже попадают в граф

    """Ищет препятствия в готовом секторе по карте глубины и вносит их в граф"""
    def _observe_obstacles(self, key, i, image) -> dict:
        cfg = self.cfg
        if not cfg.obstacle_enabled:
            return {}
        size, fov = cfg.sector_size, cfg.sector_fov
        K = intrinsics(size, fov)
        depth = refine_depth(self.depth.estimate(image, K), image, cfg) #та же глубина, что используется для переноса пикселей
        pos = (key[0] * cfg.cell, key[1] * cfg.cell) #камера сектора стоит в центре ячейки
        found = detect_obstacles(depth, image, K, pos, cfg.center(i), cfg)
        res = [self.obstacles.observe(o, key) for o in found]
        return {"found": len(found), "new": sum(r["new"] for r in res), "confirmed_now": sum(r["confirmed_now"] for r in res)}

    """
    Режим воспроизведения текстуры препятствий с учётом возможностей генератора
    ip_adapter без загруженного адаптера заменяется прямой вклейкой (paste)
    """
    def _texture_mode(self) -> str:
        mode = self.cfg.obstacle_texture_mode
        if mode == "ip_adapter" and not getattr(self.generator, "supports_reference", False):
            if not self._warned_ip:
                print("IP-Adapter недоступен: текстура препятствий вклеивается напрямую (paste)", flush=True)
                self._warned_ip = True
            return "paste"
        return mode

    """Режим слияния с учётом возможностей окружения (graphcut без PyMaxflow заменяется на nearest)"""
    def _fusion_mode(self) -> str:
        mode = self.cfg.fusion_mode
        if mode == "graphcut" and not graphcut_available():
            if not self._warned_gc:
                print("PyMaxflow не установлен: режим graphcut заменён на nearest (pip install PyMaxflow)", flush=True)
                self._warned_gc = True
            return "nearest"
        return mode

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
    def _dump(self, key, i, fused, mask, gen_raw, gen, final, srcs, wall=None, seam=None):
        d = self.cfg.debug_dir
        if not d:
            return
        import json, os
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, f"{self.n_generated:04d}_k{key[0]}_{key[1]}_s{i}")
        w = lambda name, im: cv2.imwrite(f"{base}_{name}.png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        w("1_fused", fused)
        if wall is not None:
            cv2.imwrite(f"{base}_2w_wall.png", wall.astype(np.uint8) * 255) #след препятствий, восстанавливаемых в секторе
        if seam is not None:
            cv2.imwrite(f"{base}_2s_seam.png", seam.astype(np.uint8) * 255) #маска шва M_seam (graph-cut)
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
        (4) выровнять цвет и аккуратно вклеить результат; (5) закодировать и записать;
        (6) найти препятствия в готовом секторе и внести их в граф.

        Если отрезок от создаваемой ячейки до соседа пересекает подтверждённое препятствие, вид соседа был бы
        получен сквозь стену. Тогда пиксели соседа в том месте, где в кадре должно быть препятствие, отбрасываются,
        а препятствие восстанавливается по сохранённым данным графа.
    """
    def synthesize(self, key, i) -> dict:
        t0 = time.perf_counter()
        cfg = self.cfg
        size, fov, yaw = cfg.sector_size, cfg.sector_fov, cfg.center(i)
        W, H = size
        K = intrinsics(size, fov) #параметры камеры (фокус, главная точка)
        num = np.zeros((H, W, 3), np.float32) # накопитель - сумма (цвет * вес) по источникам
        den = np.zeros((H, W), np.float32) # накопитель - сумма весов
        labels = np.zeros((H, W), np.uint8) # номер источника каждого пикселя (режим nearest), 1 - свои сектора, 2.. - соседи
        srcs = [] # описание использованных источников
        pos = (key[0] * cfg.cell, key[1] * cfg.cell) #позиция камеры создаваемого сектора
        walls = {} # id ребра -> (маска следа, четырёхугольник, (s0, s1)); препятствия, которые нужно восстановить
        fmode = self._fusion_mode()
        nearest, gcut = fmode == "nearest", fmode == "graphcut"
        gc_sources = [] # источники для graph-cut: rgb, valid, fixed (нельзя менять), rank (удалённость, 0 - ближайший)

        # Источник 1: уже существующие сектора этой же ячейки (поворот к нужному направлению)
        cell_rgb, cell_valid = self.decoder.render(key, yaw, fov, size)
        if cell_valid.any():
            num[cell_valid] += cell_rgb[cell_valid]
            den[cell_valid] += 1.0 #вес 1 - свои сектора надёжнее всех остальных
            labels[cell_valid] = 1
            gc_sources.append({"rgb": cell_rgb, "valid": cell_valid, "fixed": True, "rank": 0.0}) #пиксели своих секторов разрез не трогает
            srcs.append({"type": "cell", "coverage": float(cell_valid.mean())})

        # Источник 2: соседние посещённые ячейки (перенос по глубине при сдвиге камеры)
        used = 0
        max_dist = max(cfg.check_length / cfg.cell, 1e-6) #дальше этого расстояния соседей не ищем (в ячейках)
        for nkey, dist in self.index.neighbors(key, cfg.check_length / cfg.cell): #ближайшие первыми
            if used >= cfg.max_sources: #берём не более m соседей
                break
            if nearest and (den > 0).all(): #всё уже закрыто ближайшими источниками, остальные соседи ничего не добавят
                break
            if gcut and cell_valid.all(): #сектор целиком собран из своих секторов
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
            if cfg.obstacle_enabled:
                # Отбрасывание пикселей на месте подтверждённого препятствия
                npos = (nkey[0] * cfg.cell, nkey[1] * cfg.cell)
                for e in self.obstacles.crossing(pos, npos):
                    if e.id not in walls:
                        walls[e.id] = wall_footprint(self.obstacles, e, pos, yaw, K, size)
                    if walls[e.id] is not None:
                        w_valid &= ~walls[e.id][0]
            if not w_valid.any():
                continue
            if gcut:
                # Пиксели, видимые нескольким соседям, распределит разрез минимальной стоимости (ниже)
                gc_sources.append({"rgb": w_rgb, "valid": w_valid, "fixed": False, "rank": min(dist / max_dist, 1.0)})
                srcs.append({"type": "neighbor", "key": list(nkey), "dist_cells": dist, "coverage": float(w_valid.mean())})
            elif nearest:
                # Каждый пиксель берётся от ближайшего источника, у которого он есть
                take = w_valid & (den == 0)
                if not take.any():
                    continue
                num[take] += w_rgb[take].astype(np.float32)
                den[take] += 1.0
                labels[take] = used + 2
                srcs.append({"type": "neighbor", "key": list(nkey), "dist_cells": dist,
                             "coverage": float(take.mean()), "overlap_dropped": float((w_valid & ~take).mean())})
            else:
                alpha = math.exp(-dist) #вес соседа - чем ближе, тем больше доверие
                num[w_valid] += w_rgb[w_valid].astype(np.float32) * alpha
                den[w_valid] += alpha
                srcs.append({"type": "neighbor", "key": list(nkey), "dist_cells": dist, "coverage": float(w_valid.mean())})
            used += 1

        #  Слияние источников
        seam_band = None #маска шва M_seam (только graphcut)
        if gcut and gc_sources:
            # Этап 1: граница между источниками - минимальный разрез графа пикселей
            fused, gc_labels, gc_ext, gc_info = fuse_graphcut(gc_sources, cfg)
            known = gc_labels > 0 #пиксели, у которых хотя бы один источник
            srcs.append(gc_info)
            # Этап 3 (выполняется до inpainting, чтобы SD видел контекст без перепадов освещения): пуассоновское смешивание у швов
            if cfg.poisson_band_px > 0:
                fused = poisson_seam_blend(fused, gc_labels, gc_ext, cell_valid, cfg.poisson_band_px)
            # Этап 2: полоса вдоль шва - маска M_seam, которая будет перерисована inpainting-ом
            if cfg.graphcut_seam_px > 0:
                line = seam_pixels(gc_labels)
                if line.any():
                    k = 2 * cfg.graphcut_seam_px + 1
                    seam_band = cv2.dilate(line.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        else:
            # Усреднение источников с их весами
            known = den > 0 #пиксели, у которых хотя бы один источник
            fused = np.zeros((H, W, 3), np.uint8) #слитое изображение (в дырах чёрное)
            fused[known] = np.rint(num[known] / den[known, None]).astype(np.uint8)
            if nearest:
                fused = smooth_seams(fused, labels, cfg.fusion_seam_px) #смешивание только вдоль границ между источниками
        if cfg.context_sharpen > 0 and known.any():
            blur = cv2.GaussianBlur(fused, (0, 0), 1.2).astype(np.float32)
            sharp = np.clip(fused.astype(np.float32) + cfg.context_sharpen * (fused - blur), 0, 255)
            fused[known] = np.rint(sharp[known]).astype(np.uint8)

        # Восстановление препятствия
        wall_hole = np.zeros((H, W), bool)
        ref_img = None #образец текстуры для IP-Adapter
        ring = np.zeros((H, W), bool) #граница вклеенных текстур, SD должен сгладить шов
        if walls:
            mode, best_area = self._texture_mode(), 0
            for eid, fp in walls.items():
                if fp is None:
                    continue
                region = fp[0] & ~known
                if not region.any():
                    continue
                wall_hole |= region
                e = self.obstacles.edges[eid]
                tex = self.obstacles.texture_image(e) #D_VAE(L_wall)
                if tex is not None and mode == "paste":
                    paste_texture(fused, region, tex, fp[1], fp[2])
                    known |= region
                    ring |= cv2.morphologyEx(fp[0].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
                elif tex is not None and mode == "ip_adapter" and region.sum() > best_area:
                    ref_img, best_area = tex, int(region.sum())
                srcs.append({"type": "wall", "edge": eid, "cnt": e.cnt, "mode": mode if tex is not None else "geometry",
                             "coverage": float(region.mean())})

        # Дыры и inpainting
        hole = ~known | ring #пиксели, которых не знает ни один источник (и шов вклеенных препятствий)
        gen = gen_raw = mask = None
        # Маска inpainting = дыры, расширенные на hole_dilate_px, и полоса шва M_seam (graphcut)
        k = 2 * cfg.hole_dilate_px + 1
        full = cv2.dilate(hole.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) if hole.any() else np.zeros_like(hole)
        if seam_band is not None:
            full |= seam_band
        if full.any():
            mask = full
            # Seed либо один и тот же, либо разный для каждого сектора (чтобы они не повторяли друг друга)
            if cfg.seed_mode == "fixed":
                seed = cfg.seed
            else:
                seed = cfg.seed + 7919 * self.n_generated + 31 * i
            gen_raw = self.generator.inpaint(fused, mask, cfg.prompt, seed, reference=ref_img) #вызов SD на сектор
            gen = self._seam_match(fused, gen_raw, mask) #выравнивание цвета на шве
            # Внутри маски берём результат модели, снаружи - известные пиксели, на границе - переход шириной feather_px
            fb = 2 * cfg.feather_px + 1
            soft = np.maximum(mask.astype(np.float32),
                              cv2.GaussianBlur(mask.astype(np.float32), (fb, fb), 0))
            final = np.rint(fused * (1 - soft[..., None]) + gen * soft[..., None]).astype(np.uint8)
        else:
            final = fused # дыр нет - сектор целиком собран из известного

        # Запись
        self._dump(key, i, fused, mask, gen_raw, gen, final, srcs, wall_hole if walls else None, seam_band)
        self.index.put(key, i, self.codec.encode(final))  #кодируем VAE и записываем
        self.n_generated += 1

        # Препятствия в готовом секторе
        obs = self._observe_obstacles(key, i, final)
        return {"key": list(key), "sector": i, "sources": srcs, "obstacles": obs,
                "hole_frac": float(hole.mean()), "seam_frac": float(seam_band.mean()) if seam_band is not None else 0.0,
                "ms": (time.perf_counter() - t0) * 1000}
