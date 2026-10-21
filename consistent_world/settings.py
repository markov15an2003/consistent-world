from __future__ import annotations
import dataclasses, difflib, json, os
from .config import Config, SECTIONS, STRUCTURAL, RESTART, NULLABLE, DEPRECATED


def _coerce(name: str, default, v):
    if name in NULLABLE:
        return None if v is None else NULLABLE[name](v)
    if isinstance(default, bool):
        return bool(v)
    if isinstance(default, int):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v


def from_dict(d: dict, base: Config | None = None) -> Config:
    cfg = dataclasses.replace(base) if base else Config()
    valid = {k: sec for sec, keys in SECTIONS.items() for k in keys}
    defaults = Config()
    for sec, items in d.items():
        if sec.startswith("_"):
            continue
        if sec not in SECTIONS:
            raise ValueError(f"неизвестный раздел '{sec}'. Допустимы: {list(SECTIONS)}")
        for k, v in items.items():
            if k.startswith("_"):
                continue
            if k not in SECTIONS[sec]:
                near = difflib.get_close_matches(k, valid, 1)
                hint = f" Возможно, вы имели в виду '{near[0]}' (раздел '{valid[near[0]]}')." if near else ""
                raise ValueError(f"неизвестный параметр '{k}' в разделе '{sec}'.{hint}")
            setattr(cfg, k, _coerce(k, getattr(defaults, k), v))
    return cfg


def load(path: str) -> Config:
    if not os.path.exists(path):
        raise FileNotFoundError(f"файл настроек не найден: {path}. Укажите путь через --settings "
                                f"или положите settings.json из репозитория в текущую папку.")
    with open(path, encoding="utf-8") as f:
        cfg = from_dict(json.load(f))
    cfg.validate()
    return cfg


class SettingsWatcher:

    def __init__(self, path: str, cfg: Config):
        self.path, self.cfg = path, cfg
        self.mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0

    def poll(self, world=None) -> list:
        if not os.path.exists(self.path):
            return []
        m = os.path.getmtime(self.path)
        if m == self.mtime:
            return []
        self.mtime = m
        try:
            new = load(self.path)
        except Exception as e:
            msg = f"settings.json не применён: {type(e).__name__}: {e}"
            print(msg, flush=True)
            return [msg]
        
        changed = [f.name for f in dataclasses.fields(Config) if getattr(new, f.name) != getattr(self.cfg, f.name)]
        if not changed:
            return []
        for k in changed:
            setattr(self.cfg, k, getattr(new, k))
        notes = [f"настройки обновлены: {', '.join(changed)}"]
        if STRUCTURAL & set(changed) and world is not None:
            world.reset()
            notes.append("изменена геометрия панорамы - мир сброшен")
        if RESTART & set(changed):
            notes.append("параметры моделей применятся после перезапуска сервера: "
                         + ", ".join(sorted(RESTART & set(changed))))
        print("; ".join(notes), flush=True)
        return notes
