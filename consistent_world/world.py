"""Мир - состояние игрока, политика памяти и генерация недостающих секторов по востребованию"""

from __future__ import annotations
import math
import time
import numpy as np
from .config import Config
from .decoder import PanoramaDecoder
from .geometry import wrap180
from .index import SpatialIndex, key_of
from .synth import SectorSynthesizer


class World:

    def __init__(self, cfg: Config, generator, depth, codec):
        cfg.validate()
        self.cfg, self.generator, self.depth, self.codec = cfg, generator, depth, codec
        self.reset()


    def reset(self, seed_image=None):
        """Начинает сессию с нуля: стирает память, ставит игрока в (0, 0) и создаёт первый сектор.

        Порядок: пустой индекс -> декодер и синтезатор (они держат ссылку на индекс) -> поза игрока ->
        стартовое изображение (по промпту или переданное) -> запись его в индекс как сектор 0 ->
        отметка о посещении первой ячейки. Вызывается при создании мира, по команде «сброс» от клиента
        и при изменении геометрии панорамы в настройках (старые сектора перестают подходить).
        """
        c = self.cfg
        self.index = SpatialIndex() #память мира: ячейка -> {сектор -> латент}
        self.decoder = PanoramaDecoder(c, self.index, self.codec) #собирает кадры из секторов
        self.synth = SectorSynthesizer(c, self.index, self.decoder, self.generator, self.depth, self.codec) #создаёт новые сектора
        self.x = self.y = 0.0 #позиция игрока на плоскости (мировые единицы)
        self.yaw = 0.0 #направление взгляда, градусы
        self.visits: list = [] #посещённые ячейки по давности (последняя — текущая)
        if seed_image is not None:
            img = seed_image 
        else:
            self.generator.seed_image(c.sector_size, c.seed)
        self.synth.put_seed(self.key, 0, img)
        self._touch()

    @property
    """координаты игрока, округлённые до сетки с шагом Δ"""
    def key(self):
        return key_of(self.x, self.y, self.cfg.cell)

    #действия
    """forward = +1 — вперёд, -1 — назад; right = +1 — вправо, -1 — влево"""
    def move(self, forward: float = 0.0, right: float = 0.0):
        a = math.radians(self.yaw)
        s = self.cfg.step
        self.x += s * (forward * math.sin(a) + right * math.cos(a))
        self.y += s * (forward * math.cos(a) - right * math.sin(a))

    """положительный — по часовой стрелке"""
    def turn(self, deg: float):
        self.yaw = (self.yaw + deg) % 360.0

    #память
    """Отмечает текущую ячейку как последнюю посещённую и, если включено, вытесняет старые"""
    def _touch(self):
        k = self.key
        if k in self.visits:
            self.visits.remove(k)
        self.visits.append(k)
        n = self.cfg.memory_window
        if n is not None: 
            while len(self.visits) > n:
                old = self.visits.pop(0)
                self.decoder.forget(self.index.drop_cell(old))

    """Возвращает номера секторов, которых не хватает, чтобы закрыть текущее поле зрения"""
    def missing_sectors(self) -> list:
        c = self.cfg
        key = self.key
        have = self.index.sector_ids(key)
        half = c.sector_fov / 2 - c.cover_margin_deg 
        need = set()
        for th in self.yaw + np.linspace(-c.view_hfov / 2, c.view_hfov / 2, 19):
            if not any(abs(wrap180(th - c.center(j))) < half for j in have):
                need.add(int(round(th / c.delta_phi)) % c.n_sectors)
        return sorted(need, key=lambda i: abs(wrap180(c.center(i) - self.yaw)))

    """Создаёт недостающие сектора для текущего вида"""
    def ensure_view(self) -> list:
        self._touch()
        out = []
        for _ in range(self.cfg.n_sectors):
            todo = [i for i in self.missing_sectors() if not self.index.has(self.key, i)]
            if not todo:
                break
            out.append(self.synth.synthesize(self.key, todo[0]))
        return out

    """Собирает кадр игрока для текущей позы из сохранённых секторов (без генераций)"""
    def render(self) -> np.ndarray:
        c = self.cfg
        rgb, valid = self.decoder.render(self.key, self.yaw, c.view_hfov, c.view_size)
        if not valid.all():
            rgb[~valid] = (255, 0, 255)
        return rgb

    """Одно действие игры целиком: подвинуться/повернуться -> дозаполнить мир -> собрать кадр"""
    def step(self, forward=0.0, right=0.0, turn=0.0):
        t0 = time.perf_counter()
        if forward or right:
            self.move(forward, right)
        if turn:
            self.turn(turn)
        gen = self.ensure_view()
        frame = self.render()
        info = {"x": self.x, "y": self.y, "yaw": self.yaw, "key": list(self.key),
                "generated": gen, "ms_total": (time.perf_counter() - t0) * 1000,
                "index_kib": self.index.nbytes() / 1024, "sectors": self.index.n_sectors_total(),
                "cells": len(self.index.keys()), "have": self.index.sector_ids(self.key)}
        return frame, info
