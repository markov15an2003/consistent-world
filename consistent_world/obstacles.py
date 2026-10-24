"""Подсистема обнаружения препятствий"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
import cv2
import numpy as np
from .geometry import world_to_cam

Z_NEAR = 0.3 #ближе этой глубины точка ребра при проекции в кадр отсекается
_COORD_LIM = 20000.0 #ограничение пиксельных координат при отрисовке многоугольника


#Геометрические вспомогательные функции

"""Единичный вектор"""
def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else v

"""Z-компонента векторного произведения двух векторов на плоскости"""
def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


"""Пересекаются ли отрезки ab и cd"""
def segments_intersect(a, b, c, d) -> bool:
    a, b, c, d = (np.asarray(p, np.float64) for p in (a, b, c, d))
    d1, d2 = _cross(b - a, c - a), _cross(b - a, d - a) #по какую сторону от ab лежат c и d
    d3, d4 = _cross(d - c, a - c), _cross(d - c, b - c) #по какую сторону от cd лежат a и b
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True
    #точка лежит на другом отрезке (коллинеарность/касание)
    def on_seg(p, q, r):
        return min(p[0], q[0]) - 1e-9 <= r[0] <= max(p[0], q[0]) + 1e-9 and min(p[1], q[1]) - 1e-9 <= r[1] <= max(p[1], q[1]) + 1e-9
    if abs(d1) < 1e-9 and on_seg(a, b, c): return True
    if abs(d2) < 1e-9 and on_seg(a, b, d): return True
    if abs(d3) < 1e-9 and on_seg(c, d, a): return True
    if abs(d4) < 1e-9 and on_seg(c, d, b): return True
    return False


"""Расстояние от точки p до отрезка ab"""
def point_segment_dist(p, a, b) -> float:
    p, a, b = (np.asarray(q, np.float64) for q in (p, a, b))
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        return float(np.hypot(*(p - a)))
    t = min(1.0, max(0.0, float((p - a) @ ab) / L2)) #проекция точки на отрезок, ограниченная его концами
    return float(np.hypot(*(p - (a + t * ab))))



# Обнаружение препятствий на карте глубины

@dataclass
class Observation:
    """Одно препятствие, найденное в кадре (ещё не внесённое в граф)"""
    p0: np.ndarray #левый конец ребра, мировые координаты
    p1: np.ndarray #правый конец ребра
    h_top: float #верхняя граница препятствия (координата Y камеры, вниз положительна)
    h_bot: float #нижняя граница препятствия
    observer: tuple #позиция наблюдателя (x, y)
    crop: np.ndarray #фрагмент кадра с препятствием, RGB uint8
    box: tuple = field(default=())  #(u_L, u_R, v_top, v_bot)


"""Скользящая медиана окна k по одномерному массиву, края дополняются повторением"""
def _median1d(x: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, k), axis=1)


"""
Разбивает булев массив по столбцам на участки [u_L, u_R].
Участок разрывается, где логарифм глубины между соседними столбцами больше jump: это уже два разных объекта.
"""
def _runs(flag: np.ndarray, ln_depth: np.ndarray, jump: float) -> list:
    out, start = [], None
    for u in range(len(flag)):
        if flag[u]:
            if start is None:
                start = u
            elif abs(ln_depth[u] - ln_depth[u - 1]) > jump:
                out.append((start, u - 1))
                start = u
        elif start is not None:
            out.append((start, u - 1))
            start = None
    if start is not None:
        out.append((start, len(flag) - 1))
    return out


"""
Ищет препятствия на карте глубины сектора

Столбец u, где доля пикселей >= obstacle_near_frac, считается принадлежащим препятствию.
Соседние такие столбцы объединяются в участок [u_L, u_R], D_med - медианная глубина полосы на участке.
Углы краёв θ_L, θ_R и D_med дают мировые координаты концов ребра w0, w1.
Вертикальные параметры H_top, H_bot берутся по строкам, где глубина близка к D_med.
"""
def detect_obstacles(depth: np.ndarray, rgb: np.ndarray, K, pos, yaw_deg: float, cfg) -> list:
    f, cx, cy = K
    H, W = depth.shape
    r0 = int(round(H * cfg.obstacle_strip_margin)) #отсекаются верхняя и нижняя доли кадра
    r1 = H - r0
    if r1 - r0 < 4:
        return []
    strip = depth[r0:r1]
    near_frac = (strip < cfg.obstacle_depth).mean(axis=0)
    flag = near_frac >= cfg.obstacle_near_frac
    #закрываем дырки шириной в 1–2 столбца (шум карты глубины), чтобы один объект не распадался на два
    flag = cv2.morphologyEx(flag[None].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))[0].astype(bool)
    col_med = _median1d(np.median(strip, axis=0).astype(np.float32), 5) #медианная глубина каждого столбца полосы
    ln = np.log(np.maximum(col_med, 1e-3))

    a = math.radians(yaw_deg)
    pos = np.asarray(pos, np.float64)
    out = []
    for uL, uR in _runs(flag, ln, cfg.obstacle_depth_jump):
        if uR - uL + 1 < cfg.obstacle_min_width_px:
            continue
        d_med = float(np.median(strip[:, uL:uR + 1])) #D_med
        if not (Z_NEAR <= d_med < cfg.obstacle_depth * 1.5):
            continue 

        #углы левого и правого краёв участка относительно оптической оси
        thL = math.atan2((uL - 0.5) - cx, f)
        thR = math.atan2((uR + 0.5) - cx, f)
        ends = []
        for th in (thL, thR):
            r = d_med / math.cos(th) #длина луча при глубине Z = D_med
            ends.append(pos + r * np.array([math.sin(a + th), math.cos(a + th)]))
        if np.hypot(*(ends[1] - ends[0])) < 1e-3:
            continue

        #высота препятствия - строки полного кадра, где в столбцах участка глубина близка к D_med
        band = np.abs(np.log(np.maximum(depth[:, uL:uR + 1], 1e-3) / d_med)) < cfg.obstacle_depth_jump
        rows = band.mean(axis=1) >= 0.5
        c = H // 2
        if rows[c]:
            t = c
            while t > 0 and rows[t - 1]:
                t -= 1
            b = c
            while b < H - 1 and rows[b + 1]:
                b += 1
            v_top, v_bot = t, b + 1
        else:
            v_top, v_bot = r0, r1
        h_top = d_med * (v_top - cy) / f
        h_bot = d_med * (v_bot - cy) / f

        crop = rgb[v_top:v_bot, uL:uR + 1]
        if crop.shape[0] < 4 or crop.shape[1] < 4:
            continue
        px = int(cfg.obstacle_texture_px)
        crop = cv2.resize(crop, (px, px), interpolation=cv2.INTER_AREA)
        out.append(Observation(ends[0], ends[1], h_top, h_bot, (float(pos[0]), float(pos[1])), crop, (uL, uR, v_top, v_bot)))
    return out


#Граф препятствий

@dataclass
class Edge:
    id: int
    v0: int
    v1: int
    h_top: float
    h_bot: float
    normal: np.ndarray #единичная нормаль, направленная в сторону первого наблюдателя
    observers: set = field(default_factory=set) #ячейки, из которых препятствие наблюдалось
    texture: np.ndarray | None = None #L_wall - латент текстуры
    tex_img: np.ndarray | None = None #кэш декодированной текстуры

    @property
    def cnt(self) -> int:
        """Счётчик подтверждений"""
        return len(self.observers)


class ObstacleGraph:
    """Граф препятствий G_w = (V_w, E_w)"""

    def __init__(self, cfg, codec) -> None:
        self.cfg, self.codec = cfg, codec
        self.vertices: dict = {} #id -> np.ndarray(2)
        self.edges: dict = {} #id -> Edge
        self._next_v = self._next_e = 0

    #доступ

    def endpoints(self, e: Edge):
        return self.vertices[e.v0], self.vertices[e.v1]

    def is_confirmed(self, e: Edge) -> bool:
        return e.cnt >= self.cfg.obstacle_confirm_count

    def confirmed(self) -> list:
        return [e for e in self.edges.values() if self.is_confirmed(e)]

    def texture_image(self, e: Edge) -> np.ndarray | None:
        if e.texture is None:
            return None
        if e.tex_img is None:
            e.tex_img = self.codec.decode(e.texture)
        return e.tex_img

    def export(self) -> list:
        out = []
        for e in self.edges.values():
            p0, p1 = self.endpoints(e)
            out.append([round(float(p0[0]), 3), round(float(p0[1]), 3), round(float(p1[0]), 3), round(float(p1[1]), 3),
                        int(self.is_confirmed(e))])
        return out

    # внесение наблюдения

    """
    Вносит найденное препятствие в граф.
    Сливает с подходящим ребром или создаёт новое, обновляет cnt и, когда ребро подтвердилось, кодирует дескриптор L_wall.
    """
    def observe(self, obs: Observation, observer_key) -> dict:
        e = self._find_match(obs)
        if e is None:
            e, mirrored, new = self._add(obs), False, True
        else:
            e, mirrored, new = e, self._merge(e, obs), False
        e.observers.add(tuple(observer_key))
        became = False
        if e.texture is None and self.is_confirmed(e):
            #если наблюдатель смотрел на ребро с обратной стороны относительно направления ребра, фрагмент зеркалится
            tex = obs.crop[:, ::-1] if mirrored else obs.crop
            e.texture = self.codec.encode(np.ascontiguousarray(tex))
            e.tex_img = None
            became = True
        return {"edge": e.id, "new": new, "cnt": e.cnt, "confirmed_now": became}

    """Ищет ребро, которое является тем же препятствием (почти параллельно, близко и перекрывается)"""
    def _find_match(self, obs: Observation) -> Edge | None:
        c = self.cfg
        d_o = _unit(obs.p1 - obs.p0)
        best, best_dist = None, None
        for e in self.edges.values():
            e0, e1 = self.endpoints(e)
            L = float(np.hypot(*(e1 - e0)))
            d_e = _unit(e1 - e0)
            ang = math.degrees(math.acos(min(1.0, abs(float(d_e @ d_o))))) #угол между прямыми
            if ang > c.obstacle_merge_angle:
                continue
            #среднее расстояние концов наблюдения до прямой ребра
            perp = 0.5 * (abs(_cross(d_e, obs.p0 - e0)) + abs(_cross(d_e, obs.p1 - e0)))
            if perp > c.obstacle_merge_dist:
                continue
            #зазор вдоль прямой между отрезками
            t = sorted((float((obs.p0 - e0) @ d_e), float((obs.p1 - e0) @ d_e)))
            gap = max(0.0, t[0] - L, -t[1])
            if gap > c.obstacle_merge_dist:
                continue
            if best is None or perp < best_dist:
                best, best_dist = e, perp
        return best

    """Вершина в точке p - существующая, если рядом есть вершина, иначе новая"""
    def _vertex(self, p: np.ndarray, exclude: int | None = None) -> int:
        snap = self.cfg.obstacle_merge_dist / 2
        best, best_d = None, snap
        for vid, q in self.vertices.items():
            if vid == exclude:
                continue
            d = float(np.hypot(*(q - p)))
            if d <= best_d:
                best, best_d = vid, d
        if best is not None:
            return best
        vid = self._next_v
        self._next_v += 1
        self.vertices[vid] = np.asarray(p, np.float64).copy()
        return vid

    """Создаёт новое ребро по наблюдению"""
    def _add(self, obs: Observation) -> Edge:
        v0 = self._vertex(obs.p0)
        v1 = self._vertex(obs.p1, exclude=v0)
        d = _unit(obs.p1 - obs.p0)
        n = np.array([-d[1], d[0]])
        if float(n @ (np.asarray(obs.observer) - 0.5 * (obs.p0 + obs.p1))) < 0:
            n = -n #нормаль направлена к наблюдателю
        e = Edge(self._next_e, v0, v1, obs.h_top, obs.h_bot, n)
        self._next_e += 1
        self.edges[e.id] = e
        return e

    """Уточняет ребро повторным наблюдением"""
    def _merge(self, e: Edge, obs: Observation) -> bool:
        e0, e1 = self.endpoints(e)
        p0, p1 = obs.p0, obs.p1
        d_e, d_o = _unit(e1 - e0), _unit(p1 - p0)
        mirrored = float(d_e @ d_o) < 0
        if mirrored:
            p0, p1, d_o = p1, p0, -d_o
        w_e = float(max(e.cnt, 1)) #вес накопленной оценки, вес нового наблюдения - 1
        center = (w_e * 0.5 * (e0 + e1) + 0.5 * (p0 + p1)) / (w_e + 1.0)
        d = _unit(w_e * d_e + d_o)
        ts = [float((q - center) @ d) for q in (e0, e1, p0, p1)]
        self.vertices[e.v0] = center + d * min(ts)
        self.vertices[e.v1] = center + d * max(ts)
        e.h_top = (w_e * e.h_top + obs.h_top) / (w_e + 1.0)
        e.h_bot = (w_e * e.h_bot + obs.h_bot) / (w_e + 1.0)
        n = np.array([-d[1], d[0]])
        if float(n @ e.normal) >= 0:
            e.normal = n
        else:
            e.normal = -n
        return mirrored

    # запросы

    """Подтверждённые рёбра, которые пересекает отрезок pa -> pb"""
    def crossing(self, pa, pb) -> list:
        return [e for e in self.confirmed() if segments_intersect(pa, pb, *self.endpoints(e))]

    """Ребро, которое не даёт игроку переместиться из p_old в p_new"""
    def blocking_edge(self, p_old, p_new) -> Edge | None:
        r = self.cfg.obstacle_player_radius
        for e in self.confirmed():
            a, b = self.endpoints(e)
            if segments_intersect(p_old, p_new, a, b):
                return e
            d_new = point_segment_dist(p_new, a, b)
            if d_new < r and d_new < point_segment_dist(p_old, a, b) - 1e-9:
                return e
        return None


# Проекция ребра в кадр сектора и вклейка текстуры (коррекция вида, 2.6.2)

"""
Четырёхугольник, в который ребро проецируется в кадр камеры в pos и yaw_deg
Возвращает (quad [4, 2]: верх-лево-конец, верх-право-конец, низ-право-конец, низ-лево-конец, (s0, s1))
"""
def edge_quad(graph: ObstacleGraph, e: Edge, pos, yaw_deg: float, K):
    f, cx, cy = K
    pos = np.asarray(pos, np.float64)
    pts = []
    for p in graph.endpoints(e):
        X, _, Z = world_to_cam(float(p[0] - pos[0]), float(p[1] - pos[1]), yaw_deg)
        pts.append((float(X), float(Z)))
    (X0, Z0), (X1, Z1) = pts
    s0, s1 = 0.0, 1.0
    if Z0 < Z_NEAR and Z1 < Z_NEAR:
        return None #ребро целиком за камерой
    #отсечение по плоскости Z_NEAR, сдвиг зашедшего за камеру конца вдоль ребра
    if Z0 < Z_NEAR:
        s0 = (Z_NEAR - Z0) / (Z1 - Z0)
        X0, Z0 = X0 + s0 * (X1 - X0), Z_NEAR
    elif Z1 < Z_NEAR:
        s1 = (Z0 - Z_NEAR) / (Z0 - Z1)
        X1, Z1 = X0 + s1 * (X1 - X0), Z_NEAR
    quad = np.array([[f * X0 / Z0 + cx, cy + f * e.h_top / Z0],
                     [f * X1 / Z1 + cx, cy + f * e.h_top / Z1],
                     [f * X1 / Z1 + cx, cy + f * e.h_bot / Z1],
                     [f * X0 / Z0 + cx, cy + f * e.h_bot / Z0]], np.float64)
    return np.clip(quad, -_COORD_LIM, _COORD_LIM), (s0, s1)


"""Булева маска [H, W] пикселей внутри четырёхугольника"""
def quad_mask(quad: np.ndarray, size) -> np.ndarray:
    W, H = size
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.rint(quad).astype(np.int32)], 1)
    return m.astype(bool)


"""След ребра e в кадре сектора (маска, четырёхугольник, (s0, s1))"""
def wall_footprint(graph: ObstacleGraph, e: Edge, pos, yaw_deg: float, K, size):
    r = edge_quad(graph, e, pos, yaw_deg, K)
    if r is None:
        return None
    quad, s = r
    if abs(quad[1, 0] - quad[0, 0]) < 1.0:
        return None
    mask = quad_mask(quad, size)
    return (mask, quad, s) if mask.any() else None

"""Вклеивает текстуру в четырёхугольник"""
def paste_texture(dst: np.ndarray, region: np.ndarray, tex: np.ndarray, quad: np.ndarray, s) -> None:
    s0, s1 = s
    if abs(s1 - s0) < 1e-3:
        return
    T = tex.shape[1]
    src = np.array([[s0 * T, 0], [s1 * T, 0], [s1 * T, T], [s0 * T, T]], np.float32)
    M = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    H, W = dst.shape[:2]
    warped = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dst[region] = warped[region]
