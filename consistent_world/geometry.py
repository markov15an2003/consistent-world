"""
Геометрия (камера, поворот и сдвиг камеры)

мир: позиция (x, y) на плоскости пола; угол yaw φ в градусах отсчитывается от оси +y по часовой стрелке;
направление взгляда = (sin φ, cos φ)

камера: X вправо, Y вниз, Z вперёд (вдоль оптической оси)
"""

from __future__ import annotations
import math
import numpy as np
import cv2

"""Угол в градусах в диапазон [-180, 180)"""
def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


"""
Параметры камеры по размеру кадра (W, H) и горизонтальному углу обзора
Возвращает (f, cx, cy): фокусное расстояние в пикселях и главную точку (центр кадра)
"""
def intrinsics(size, hfov_deg: float):
    
    W, H = size
    f = (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return f, (W - 1) / 2.0, (H - 1) / 2.0


"""Переводит вектор смещения (dx, dy) из мировых осей в оси камеры. Возвращает её смещение"""
def world_to_cam(dx: float, dy: float, yaw_deg: float):
    a = math.radians(yaw_deg)
    return np.array([dx * math.cos(a) - dy * math.sin(a), 0.0,
                     dx * math.sin(a) + dy * math.cos(a)], np.float32)


"""Строит карту пересчёта пикселей при повороте камеры"""
def yaw_remap(dst_size, dst_hfov, src_size, src_hfov, rel_yaw_deg):
    Wd, Hd = dst_size
    Ws, Hs = src_size
    fd, cxd, cyd = intrinsics(dst_size, dst_hfov) #камера результата
    fs, cxs, cys = intrinsics(src_size, src_hfov) #камера источника
    u, v = np.meshgrid(np.arange(Wd, dtype=np.float32), np.arange(Hd, dtype=np.float32))
    x = (u - cxd) / fd
    y = (v - cyd) / fd
    a = math.radians(rel_yaw_deg)
    c, s = math.cos(a), math.sin(a)
    Xp = x * c + s
    Zp = -x * s + c
    ok = Zp > 1e-3
    Zs = np.where(ok, Zp, 1.0)
    us = fs * Xp / Zs + cxs
    vs = fs * y / Zs + cys
    # Точка валидна, если перед камерой и внутри границ исходного изображения
    valid = ok & (us >= 0) & (us <= Ws - 1) & (vs >= 0) & (vs <= Hs - 1)
    xs = (us - cxs) / (Ws / 2.0)
    return us.astype(np.float32), vs.astype(np.float32), valid, xs.astype(np.float32)


"""
Переносит изображение в новую позицию камеры, сдвинутую на t_cam

K - (f, cx, cy) камеры; t_cam - вектор сдвига камеры (t_x, t_y, t_z);
src_valid - валидные уже известные пиксели источника (остальные не переносятся);
stretch_limit - пиксели, растянутые сильно растянутые переносом, исключаются;
edge_thresh - пиксели на границах глубины, исключаются;
edge_dilate - на сколько пикселей расширить маску границ глубины
"""
def forward_warp(rgb, depth, K, t_cam, src_valid=None, min_z: float = 0.05,
                 stretch_limit=None, edge_thresh=None, edge_dilate: int = 1,
                 resample: str = "splat", interp: int = cv2.INTER_CUBIC):
    f, cx, cy = K
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float32) #координаты всех пикселей источника
    Z = depth.astype(np.float32)
    X = (u - cx) * Z / f
    Y = (v - cy) * Z / f
    Xn, Yn, Zn = X - t_cam[0], Y - t_cam[1], Z - t_cam[2]
    ok = Zn > min_z
    if src_valid is not None:
        ok &= src_valid

    #Фильтр растяжения (если соседние пиксели разъезжаются слишком сильно - растянутая область)
    if stretch_limit is not None:
        Zs = np.where(Zn > min_z, Zn, 1.0)
        unf, vnf = f * Xn / Zs + cx, f * Yn / Zs + cy #куда попал бы каждый пиксель
        gu = np.zeros_like(unf); gu[:, :-1] = np.abs(unf[:, 1:] - unf[:, :-1]); gu[:, -1] = gu[:, -2] #расстояние до правого соседа
        gv = np.zeros_like(vnf); gv[:-1, :] = np.abs(vnf[1:, :] - vnf[:-1, :]); gv[-1, :] = gv[-2, :] #расстояние до нижнего соседа
        ok &= np.maximum(gu, gv) <= stretch_limit #1 = без растяжения, N = растянут в N раз

    #Фильтр границ глубины (иксели на границах карты глубины)
    if edge_thresh is not None:
        ld = np.log(np.maximum(Z, 1e-3))
        e = np.zeros((H, W), bool) #маска границ
        dx = np.abs(np.diff(ld, axis=1)) > edge_thresh #скачок между горизонтальными соседями
        e[:, :-1] |= dx; e[:, 1:] |= dx
        dy = np.abs(np.diff(ld, axis=0)) > edge_thresh #скачок между вертикальными соседями
        e[:-1, :] |= dy; e[1:, :] |= dy
        if edge_dilate > 0:
            k = 2 * edge_dilate + 1
            e = cv2.dilate(e.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) #утолщение границы
        ok &= ~e

    #Проекция валидных точек в новую камеру
    idx = np.flatnonzero(ok.ravel()) #индексы переносимых пикселей источника
    Zi = Zn.ravel()[idx]
    un = f * Xn.ravel()[idx] / Zi + cx #координаты точек в новом кадре
    vn = f * Yn.ravel()[idx] / Zi + cy
    out = np.zeros_like(rgb) #результат
    valid = np.zeros((H, W), bool) #какие пиксели результата получили значение
    od = np.full((H, W), np.inf, np.float32) #глубина результата
    if idx.size == 0:
        return out, valid, od

    """cu, cv — целевые пиксели; cz — глубина; cs — индексы исходных пикселей"""
    def splat(cu, cv, cz, cs):
        inb = (cu >= 0) & (cu < W) & (cv >= 0) & (cv < H) # остаются попавшие в кадр
        cu, cv, cz, cs = cu[inb], cv[inb], cz[inb], cs[inb]
        lin = cv * W + cu # линейный индекс целевого пикселя
        free = ~valid.ravel()[lin] # ещё не занятые пиксели
        cu, cv, cz, cs, lin = cu[free], cv[free], cz[free], cs[free], lin[free]
        if lin.size == 0:
            return
        order = np.lexsort((cz, lin)) # сортировка по глубине
        ls = lin[order]
        win = order[np.r_[True, ls[1:] != ls[:-1]]] # ближайшая точка каждого пикселя
        out.reshape(-1, rgb.shape[2])[lin[win]] = rgb.reshape(-1, rgb.shape[2])[cs[win]]
        valid.ravel()[lin[win]] = True
        od.ravel()[lin[win]] = cz[win]

    # 1) каждая точка попадает в ближайший пиксель
    ur, vr = np.rint(un).astype(np.int64), np.rint(vn).astype(np.int64)
    splat(ur, vr, Zi, idx)
    # 2) каждая точка попадает в соседние пиксели 2x2 на оставшихся трещинах
    uf, vf = np.floor(un).astype(np.int64), np.floor(vn).astype(np.int64)
    splat(np.concatenate([uf, uf + 1, uf, uf + 1]), np.concatenate([vf, vf, vf + 1, vf + 1]),
          np.tile(Zi, 4), np.tile(idx, 4))

    if resample == "remap" and valid.any():
        # Цвет пересэмплируется с интерполяцией. Пиксель, скопированный методом ближайшего соседа, при дробном сдвиге получает значение соседнего пикселя источника.
        # Для каждого целевого пикселя по его глубине od вычисляется точка источника и цвет берётся из неё интерполяцией
        vt, ut = np.mgrid[0:H, 0:W].astype(np.float32)
        Zt = np.where(valid, od, 1.0).astype(np.float32)
        Zsrc = Zt + t_cam[2] #глубина той же точки в камере источника
        good_z = valid & (Zsrc > min_z)
        Zsrc = np.where(good_z, Zsrc, 1.0)
        mx = f * ((ut - cx) * Zt / f + t_cam[0]) / Zsrc + cx #координаты точки в источнике
        my = f * ((vt - cy) * Zt / f + t_cam[1]) / Zsrc + cy
        res = cv2.remap(rgb, mx, my, interp, borderMode=cv2.BORDER_REPLICATE)
        # Интерполяция допустима, только если в ней не участвуют отброшенные пиксели (края глубины, дыры источника, растянутые области)
        okf = cv2.remap(ok.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        use = good_z & (okf > 0.999)
        out[use] = res[use]
        
    return out, valid, od
