"""Пространственный индекс M: ячейка -> {номер сектора -> латент}"""

from __future__ import annotations
import math
import numpy as np

Key = tuple  #ключ ячейки (ix, iy)

"""Переводит float координаты игрока в ключ ячейки"""
def key_of(x: float, y: float, cell: float) -> Key:
    return (int(round(x / cell)), int(round(y / cell)))


"""Хранилище секторов панорам (ключ ячейки, номер сектора)"""
class SpatialIndex:

    def __init__(self) -> None:
        self._m: dict = {}

    def has(self, key: Key, i: int) -> bool:
        return i in self._m.get(key, {})

    def put(self, key: Key, i: int, latent: np.ndarray) -> None:
        d = self._m.setdefault(key, {})
        if i in d:
            raise ValueError("сектор уже записан")
        d[i] = latent

    def get(self, key: Key, i: int) -> np.ndarray:
        return self._m[key][i]

    def sector_ids(self, key: Key) -> list:
        return sorted(self._m.get(key, {}))

    def keys(self) -> list:
        return list(self._m)

    """Посещённые ячейки в радиусе radius_cells (исключая саму ячейку)"""
    def neighbors(self, key: Key, radius_cells: float) -> list:
        r = int(math.floor(radius_cells))
        out = []
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                d = math.hypot(dx, dy)
                k = (key[0] + dx, key[1] + dy)
                if d <= radius_cells and k in self._m:
                    out.append((k, d))
        out.sort(key=lambda t: t[1])
        return out

    def drop_cell(self, key: Key) -> list:
        return [(key, i) for i in self._m.pop(key, {})]

    def nbytes(self) -> int:
        return sum(a.nbytes for d in self._m.values() for a in d.values())

    def n_sectors_total(self) -> int:
        return sum(len(d) for d in self._m.values())
