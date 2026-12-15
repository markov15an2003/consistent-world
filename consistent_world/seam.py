"""
Сшивка сектора из фрагментов разных источников в три этапа:
1. fuse_graphcut - граница между источниками как минимальный разрез графа пикселей
2. seam_pixels - линия шва, из которой в synth.py строится маска M_seam для inpainting
3. poisson_seam_blend - пуассоновское смешивание, убирающее перепады яркости/цвета у швов
"""

from __future__ import annotations
import time
import cv2
import numpy as np

try:
    import maxflow
except ImportError:
    maxflow = None

BIG = 1e4  # стоимость метки, которой в пикселе нет (невалидный источник)


def available() -> bool:
    return maxflow is not None

"""Цвета источника, доопределённые на невалидные пиксели цветом ближайшего валидного (float32, 0..255)"""
def extend_nearest(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return np.zeros(img.shape, np.float32)
    if valid.all():
        return img.astype(np.float32)
    _, lab = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(valid)
    return img[ys[lab - 1], xs[lab - 1]].astype(np.float32)


"""
V_pq(a, b) для массивов рёбер (p, q - плоские индексы пикселей; la, lb - номера источников)
Ef - [L, N, 3], цвета в долях от 255
"""
def _pair_cost(Ef: np.ndarray, la, lb, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    d1 = Ef[la, p] - Ef[lb, p]
    d2 = Ef[la, q] - Ef[lb, q]
    return np.sqrt((d1 * d1).sum(-1)) + np.sqrt((d2 * d2).sum(-1))


"""
Разбивает пиксели на три класса
lab[y, x] - номер источника для пикселей с фиксированной меткой (-1 для остальных)
free - пиксели, участвующие в разрезе (не принадлежат фиксированному источнику и видны >= 2 обычным источникам)
"""
def _classify(valid: np.ndarray, fixed: list):
    L = valid.shape[0]
    nf = np.array([not f for f in fixed])[:, None, None]
    lab = np.full(valid.shape[1:], -1, np.int32)
    for i in range(L):
        if fixed[i]:
            lab[valid[i]] = i
    vn = valid & nf
    cnt = vn.sum(0)
    single = (lab < 0) & (cnt == 1)
    if single.any():
        lab[single] = np.argmax(vn, axis=0)[single]
    free = (lab < 0) & (cnt >= 2)
    return lab, free


# Этап 1: graph-cut

"""
Ef [L, N, 3] - цвета источников (0..1); valid [L, N]; lab [N] - метки (-1 - пиксель неизвестен);
free [N] - пиксели графа; prior [L] - добавка D_p(l)

Возвращает (число изменённых пикселей, стоимость последнего разреза).
"""
def _expansion(Ef, valid, lab, free, prior, shape, iters):
    h, w = shape
    L, N = valid.shape
    fixed = (lab >= 0) & ~free
    idx = np.arange(N).reshape(h, w)

    # Рёбра между соседними пикселями (вправо и вниз)
    Pl, Ql, fixn, fixf = [], [], [], []
    for dy, dx in ((0, 1), (1, 0)):
        p = idx[:h - dy, :w - dx].ravel()
        q = idx[dy:, dx:].ravel()
        fp, fq = free[p], free[q]
        m = fp & fq  # оба в графе
        Pl.append(p[m]); Ql.append(q[m])
        m = fp & fixed[q]  # p в графе, q с фиксированной меткой
        fixn.append(p[m]); fixf.append(q[m])
        m = fq & fixed[p]
        fixn.append(q[m]); fixf.append(p[m])
    P, Q = np.concatenate(Pl), np.concatenate(Ql)
    fn, ff = np.concatenate(fixn), np.concatenate(fixf)

    # Унарные стоимости: D_p(l) (метки, которых нет в пикселе, запрещены) + шов с фиксированными соседями
    U = np.where(valid, np.asarray(prior, np.float64)[:, None], BIG)
    if fn.size:
        fl = lab[ff]
        for l in range(L):
            U[l] += np.bincount(fn, weights=_pair_cost(Ef, l, fl, fn, ff), minlength=N)

    free_idx = np.flatnonzero(free)
    n = free_idx.size
    if n == 0:
        return 0, 0.0
    lab[free_idx] = U[:, free_idx].argmin(0)
    node_of = np.full(N, -1, np.int64)
    node_of[free_idx] = np.arange(n)
    cands = [l for l in range(L) if valid[l, free_idx].any()]

    changed_total, flow = 0, 0.0
    for _ in range(iters):
        changed = 0
        for a in cands:
            cur = lab[free_idx]
            if (cur == a).all():
                continue
            lp, lq = lab[P], lab[Q]
            g = maxflow.Graph[float](n, max(1, 2 * P.size))
            ids = g.add_nodes(n)
            # узел в стороне стока = метка меняется на a; в стороне истока = остаётся прежней
            g.add_grid_tedges(ids, U[a, free_idx], U[cur, free_idx])

            same = lp == lq
            m = same & (lp != a)  # соседи с одной меткой - шов возникнет, если один сменит метку, а другой нет
            if m.any():
                v = _pair_cost(Ef, lp[m], a, P[m], Q[m])
                g.add_edges(node_of[P[m]], node_of[Q[m]], v, v)
            m = ~same  # соседи с разными метками - вспомогательный узел на ребре
            if m.any():
                pm, qm, la, lb = P[m], Q[m], lp[m], lq[m]
                v_pa = _pair_cost(Ef, la, a, pm, qm)
                v_aq = _pair_cost(Ef, a, lb, pm, qm)
                v_pq = np.minimum(_pair_cost(Ef, la, lb, pm, qm), v_pa + v_aq)
                aux = g.add_nodes(pm.size)
                g.add_edges(node_of[pm], aux, v_pa, v_pa)
                g.add_edges(aux, node_of[qm], v_aq, v_aq)
                g.add_grid_tedges(aux, np.zeros(pm.size), v_pq)
            flow = g.maxflow()
            to_a = g.get_grid_segments(ids) & valid[a, free_idx]
            changed += int((cur[to_a] != a).sum())
            lab[free_idx[to_a]] = a
        changed_total += changed
        if changed == 0:
            break
    return changed_total, float(flow)


"""
Слияние источников разрезом минимальной стоимости

sources - список словарей {rgb: uint8 [H, W, 3], valid: bool [H, W], fixed: bool, rank: float 0..1}
fixed = True у источника, чьи пиксели нельзя менять (собственные сектора ячейки);
rank - удалённость источника (0 - ближайший), входит в D_p(l)

Возвращает (fused, labels, ext, info): fused uint8 [H, W, 3] (в неизвестных пикселях чёрное), labels uint8 [H, W]
(0 - пиксель неизвестен, k - взят из sources[k-1]), ext - доопределённые цвета источников float32 [L, H, W, 3]
(используются пуассоновским смешиванием), info - сведения для отладки.
"""
def fuse_graphcut(sources: list, cfg):
    if not available():
        raise RuntimeError("для graph-cut нужна библиотека PyMaxflow (pip install PyMaxflow)")
    t0 = time.perf_counter()
    L = len(sources)
    H, W = sources[0]["valid"].shape
    valid = np.stack([s["valid"] for s in sources])
    fixed = [bool(s["fixed"]) for s in sources]
    rank = np.array([float(s["rank"]) for s in sources])
    ext = np.stack([extend_nearest(s["rgb"], s["valid"]) for s in sources])

    lab, free = _classify(valid, fixed)
    info = {"type": "graphcut", "free_px": int(free.sum()), "changed": 0, "flow": 0.0}

    if free.any():
        s = max(1, int(cfg.graphcut_downscale))
        if s > 1:  # разрез считается на уменьшенных копиях, метки затем увеличиваются
            hs, ws = max(1, int(round(H / s))), max(1, int(round(W / s)))
            vs = np.stack([cv2.resize(v.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA) >= 0.5 for v in valid])
            Es = np.stack([cv2.resize(e, (ws, hs), interpolation=cv2.INTER_AREA) for e in ext])
        else:
            hs, ws, vs, Es = H, W, valid, ext
        lab_s, free_s = _classify(vs, fixed)
        # пока метки на малом масштабе, prior умножается на s, чтобы соотношение "площадь / длина шва" не менялось
        changed, flow = _expansion((Es / 255.0).reshape(L, hs * ws, 3), vs.reshape(L, -1), lab_s.reshape(-1),
                                        free_s.reshape(-1), cfg.graphcut_prior * s * rank, (hs, ws),
                                        max(1, int(cfg.graphcut_iters)))
        info["changed"], info["flow"] = changed, flow
        if s > 1:
            up = cv2.resize(lab_s.astype(np.int16), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        else:
            up = lab_s
        # метка из малого масштаба может оказаться неверной на границе покрытия, тогда берём ближайший из доступных
        nf = np.array([not f for f in fixed])[:, None, None]
        best = np.where(valid & nf, rank[:, None, None], np.inf).argmin(0)
        ok = (up >= 0) & np.take_along_axis(valid, np.clip(up, 0, L - 1)[None], 0)[0]
        lab[free] = np.where(ok, up, best)[free]

    labels = (lab + 1).astype(np.uint8)  # -1 -> 0 (неизвестно)
    fused = np.zeros((H, W, 3), np.uint8)
    for i, src in enumerate(sources):
        m = lab == i
        fused[m] = src["rgb"][m]
    info["ms"] = (time.perf_counter() - t0) * 1000
    return fused, labels, ext, info


# Этап 2: линия шва
"""
Пиксели шва: известные пиксели, рядом (по 4-связности) с которыми есть известный пиксель другого источника
Из них synth.py строит маску M_seam
"""
def seam_pixels(labels: np.ndarray) -> np.ndarray:
    known = labels > 0
    seam = np.zeros(labels.shape, bool)
    dx = known[:, 1:] & known[:, :-1] & (labels[:, 1:] != labels[:, :-1])
    seam[:, 1:] |= dx; seam[:, :-1] |= dx
    dy = known[1:] & known[:-1] & (labels[1:] != labels[:-1])
    seam[1:] |= dy; seam[:-1] |= dy
    return seam


# Этап 3: пуассоновское смешивание
"""
Пуассоновское смешивание вдоль швов, убирает низкочастотные перепады цвета.

Неизвестные f - цвета пикселей полосы шириной band_px вокруг швов (кроме пикселей lock - собственных секторов ячейки, они не меняются)
Поле градиентов задают сами источники:
    внутри фрагмента - градиент его источника,
    поперёк шва между двумя фрагментами - среднее градиентов обоих источников;
    Значения на границе полосы - Дирихле (текущие цвета),
    у дыр и края кадра - условие Неймана
sum_q (f_p - f_q) = sum_q v_pq   по известным соседям q пикселя p
labels [H, W] - как из fuse_graphcut (0 - неизвестно), ext [L, H, W, 3] - цвета источников.
"""
def poisson_seam_blend(fused: np.ndarray, labels: np.ndarray, ext: np.ndarray, lock: np.ndarray, band_px: int, reg: float = 1e-3) -> np.ndarray:
    from scipy import sparse
    from scipy.sparse.linalg import splu

    if band_px <= 0:
        return fused
    H, W = labels.shape
    known = labels > 0
    seam = seam_pixels(labels)
    if not seam.any():
        return fused
    dist = cv2.distanceTransform((~seam).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    omega = known & ~lock & (dist <= band_px)
    if not omega.any():
        return fused

    oy, ox = np.nonzero(omega)
    n = oy.size
    omi = np.full((H, W), -1, np.int64)
    omi[oy, ox] = np.arange(n)
    lp = labels[oy, ox].astype(np.int64) - 1
    F = fused.astype(np.float64)
    diag = np.zeros(n)
    rhs = np.zeros((n, 3))
    rows, cols = [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        qy, qx = oy + dy, ox + dx
        inb = (qy >= 0) & (qy < H) & (qx >= 0) & (qx < W)
        sel = np.flatnonzero(inb)
        sel = sel[known[qy[sel], qx[sel]]]
        py, px, qy, qx, l_p = oy[sel], ox[sel], qy[sel], qx[sel], lp[sel]
        v = ext[l_p, py, px].astype(np.float64) - ext[l_p, qy, qx]
        inside = omega[qy, qx]
        l_q = labels[qy, qx].astype(np.int64) - 1
        cross = inside & (l_q != l_p)
        if cross.any():
            v_q = ext[l_q[cross], py[cross], px[cross]].astype(np.float64) - ext[l_q[cross], qy[cross], qx[cross]]
            v[cross] = 0.5 * (v[cross] + v_q)
        diag[sel] += 1.0
        rhs[sel] += v
        out = ~inside  # сосед вне полосы или из собственных секторов - известное значение
        rhs[sel[out]] += F[qy[out], qx[out]]
        rows.append(sel[inside]); cols.append(omi[qy[inside], qx[inside]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = sparse.coo_matrix((-np.ones(rows.size), (rows, cols)), shape=(n, n)).tocsr()
    A = A + sparse.diags(diag + reg)
    rhs += reg * F[oy, ox] 
    sol = splu(A.tocsc()).solve(rhs)
    res = fused.copy()
    res[oy, ox] = np.clip(np.rint(sol), 0, 255).astype(np.uint8)
    return res
