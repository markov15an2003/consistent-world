from __future__ import annotations
import dataclasses, difflib, json, os, re
from pathlib import Path
from .config import Config, SECTIONS, STRUCTURAL, RESTART, NULLABLE, CHOICES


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

"""Сообщения пользователю о применённых изменениях"""
def _notes(changed: list, reset_done: bool = False) -> list:
    notes = [f"настройки обновлены: {', '.join(changed)}"]
    if reset_done:
        notes.append("изменена геометрия панорамы - мир сброшен")
    if RESTART & set(changed):
        notes.append("параметры моделей применятся после перезапуска сервера: " + ", ".join(sorted(RESTART & set(changed))))
    return notes

# Редактирование настроек из клиента

_DESC_CACHE: dict | None = None


def descriptions() -> dict:
    global _DESC_CACHE
    if _DESC_CACHE is None:
        out = {}
        try:
            text = (Path(__file__).resolve().parent.parent / "SETTINGS.md").read_text(encoding="utf-8")
            for line in text.splitlines():
                if not line.startswith("|"):
                    continue
                cells = line.strip().strip("|").split("|", 2)
                m = re.match(r"\s*`(\w+)`", cells[0]) if len(cells) == 3 else None
                if m:
                    out[m.group(1)] = cells[2].strip().replace("\\|", "|").replace("`", "")
        except OSError:
            pass
        _DESC_CACHE = out
    return _DESC_CACHE


"""Тип параметра для клиента"""
def _param_type(name: str) -> str: 
    if name in CHOICES:
        return "choice"
    if name in NULLABLE:
        return {int: "int", float: "float", str: "str"}[NULLABLE[name]]
    d = getattr(Config(), name)
    return "bool" if isinstance(d, bool) else "int" if isinstance(d, int) else "float" if isinstance(d, float) else "str"


"""Описание всех параметров с текущими значениями"""
def schema(cfg: Config) -> dict:
    defaults, desc = Config(), descriptions()
    sections = []
    for sec, names in SECTIONS.items():
        params = [{"name": n, "type": _param_type(n), "value": getattr(cfg, n), "default": getattr(defaults, n),
                   "nullable": n in NULLABLE, "choices": CHOICES.get(n), "desc": desc.get(n, ""),
                   "reset": n in STRUCTURAL, "restart": n in RESTART} for n in names]
        sections.append({"name": sec, "params": params})
    return {"sections": sections}


"""Приводит значение из клиента к типу параметра"""
def _coerce_strict(name: str, v):
    if v is None:
        if name in NULLABLE:
            return None
        raise ValueError("значение не может быть пустым")
    t = _param_type(name)
    if t == "bool":
        if not isinstance(v, bool):
            raise ValueError("ожидается true/false")
        return v
    if t == "int":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not v.is_integer()):
            raise ValueError("ожидается целое число")
        return int(v)
    if t == "float":
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("ожидается число")
        return float(v)
    if not isinstance(v, str):
        raise ValueError("ожидается строка")
    if t == "choice" and v not in CHOICES[name]:
        raise ValueError(f"допустимы: {', '.join(CHOICES[name])}")
    return v


def apply_changes(cfg: Config, changes: dict) -> list:
    if not isinstance(changes, dict):
        raise ValueError("changes должен быть объектом {параметр: значение}")
    valid = {k for keys in SECTIONS.values() for k in keys}
    cand = dataclasses.replace(cfg)
    for k, v in changes.items():
        if k not in valid:
            raise ValueError(f"неизвестный параметр '{k}'")
        try:
            setattr(cand, k, _coerce_strict(k, v))
        except ValueError as e:
            raise ValueError(f"параметр '{k}': {e}") from None
    try:
        cand.validate()
    except AssertionError as e:
        raise ValueError(str(e) or "недопустимое сочетание значений") from None
    changed = [k for k in changes if getattr(cand, k) != getattr(cfg, k)]
    for k in changed:
        setattr(cfg, k, getattr(cand, k))
    return changed


SEED_MAX = 2**32 - 1
PROMPT_MAX = 1000

"""Проверяет и применяет промпт и сид нового мира. Возвращает список изменившихся параметров (может быть пустым)"""
def apply_world_params(cfg: Config, prompt, seed) -> list:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("промпт не может быть пустым")
    prompt = prompt.strip()
    if len(prompt) > PROMPT_MAX:
        raise ValueError(f"промпт длиннее {PROMPT_MAX} символов")
    if isinstance(seed, bool) or not isinstance(seed, (int, float)) or (isinstance(seed, float) and not seed.is_integer()):
        raise ValueError("сид должен быть целым числом")
    seed = int(seed)
    if not 0 <= seed <= SEED_MAX:
        raise ValueError(f"сид должен быть от 0 до {SEED_MAX}")
    return apply_changes(cfg, {"prompt": prompt, "seed": seed})


def save_changes(path: str, cfg: Config, changed: list) -> None:
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    section_of = {k: sec for sec, keys in SECTIONS.items() for k in keys}
    for k in changed:
        data.setdefault(section_of[k], {})[k] = getattr(cfg, k)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)

# Наблюдатель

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
        reset = bool(STRUCTURAL & set(changed)) and world is not None
        if reset:
            world.reset()
        notes = _notes(changed, reset)
        print("; ".join(notes), flush=True)
        return notes
