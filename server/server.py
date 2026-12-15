"""
WebSocket-сервер: принимает команды клиента (Godot) и возвращает кадр вместе со служебной информацией.

Запуск: python -m server.server --settings settings.json

клиент -> сервер:
    {"cmd": "hello"} — первое сообщение после подключения (вернуть текущий кадр)
    {"cmd": "move", "forward": 1, "right": 0} — шаг (forward: +1 вперёд, -1 назад; right: +1 вправо, -1 влево)
    {"cmd": "turn", "deg": 15} — поворот на deg градусов
    {"cmd": "reset"} — начать мир заново (с теми же промптом и сидом)
    {"cmd": "new_world", "prompt": "...", "seed": 123, "save": false} — новый мир с другими промптом и сидом
        (save = true запишет их в файл настроек сервера); мир на сервере один, он сбрасывается для всех клиентов
    {"cmd": "get_settings"} / {"cmd": "set_settings", "changes": {...}, "save": true} — просмотр/изменение настроек
сервер -> клиент:
    текст {"status": "working"} — команда принята, идёт обработка
    текст {"error": "..."} — при обработке произошла ошибка
    бинарный пакет: <uint32 LE: длина JSON> <JSON с информацией> <JPEG-кадр>
    
    prompt, seed — текущие промпт и сид мира; protocol — версия протокола (2: есть new_world);
    blocked — шаг остановлен препятствием; walls — рёбра графа препятствий
    [[x0, y0, x1, y1, подтверждено(0/1)], ...]; walls_confirmed — число подтверждённых препятствий.
"""

from __future__ import annotations
import argparse, asyncio, json, os, struct
import cv2
import websockets
from consistent_world.factory import build_world
from consistent_world.settings import SettingsWatcher, _notes, apply_changes, load, save_changes, schema, apply_world_params
from consistent_world.config import STRUCTURAL

PROTOCOL = 2 #версия протокола: 2 - команда new_world, в информации о кадре есть prompt, seed и protocol


"""
Упаковывает ответ клиенту в один бинарный пакет: <длина JSON (4 байта)> <JSON> <JPEG>.
frame — кадр RGB; info — словарь с информацией о позиции и состоянии памяти; quality — качество JPEG.
"""
def pack(frame, info, quality: int = 88) -> bytes:
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    meta = json.dumps(info).encode()
    return struct.pack("<I", len(meta)) + meta + jpg.tobytes()



"""
Обработчик соединений для готового мира.
settings_path — файл настроек, cfg — общий объект настроек мира
"""
def make_handler(world, cfg, settings_path: str):
    watcher = SettingsWatcher(settings_path, cfg)
    lock = asyncio.Lock()

    """Дополняет информацию: посещённые ячейки, число секторов, размер ячейки, промпт и сид мира"""
    def visited_info(info):
        info["visited"] = [list(k) for k in world.index.keys()]
        info["n_sectors"] = world.cfg.n_sectors
        info["cell"] = world.cfg.cell
        info["prompt"] = cfg.prompt
        info["seed"] = cfg.seed
        info["protocol"] = PROTOCOL
        return info

    async def handler(ws):
        try:
            await serve_client(ws)
        except websockets.exceptions.ConnectionClosed:
            print("клиент отключился", flush=True)

    """Цикл обслуживания (приём команды - обработка - отправка кадра)"""
    async def serve_client(ws):
        async for raw in ws:
            msg = json.loads(raw)
            async with lock:
                notes = watcher.poll(world)

                #Команда клиента в аргументы World.step()
                cmd = msg.get("cmd")
                if cmd == "reset":
                    await asyncio.to_thread(world.reset)
                    kw = {}
                elif cmd == "new_world":
                    old = (cfg.prompt, cfg.seed)
                    try:
                        changed = apply_world_params(cfg, msg.get("prompt"), msg.get("seed"))
                    except ValueError as e:
                        await ws.send(json.dumps({"error": f"мир не создан: {e}"}))
                        continue
                    await ws.send(json.dumps({"status": "working"}))

                    def rebuild():
                        # Сначала стартовое изображение
                        img = world.generator.seed_image(cfg.sector_size, cfg.seed)
                        world.reset(seed_image=img)
                    try:
                        await asyncio.to_thread(rebuild)
                    except Exception as e:
                        import traceback; traceback.print_exc()
                        cfg.prompt, cfg.seed = old
                        await ws.send(json.dumps({"error": f"мир не создан: {type(e).__name__}: {e}"}))
                        continue
                    notes = list(notes) + [f"новый мир: seed={cfg.seed}, промпт: {cfg.prompt}"]
                    print(notes[-1], flush=True)
                    if msg.get("save", False) and changed:
                        try:
                            save_changes(settings_path, cfg, changed)
                            watcher.mtime = os.path.getmtime(settings_path)
                        except (OSError, ValueError) as e:
                            notes.append(f"в {settings_path} сохранить не удалось: {e}")
                    kw = {}
                elif cmd == "move":
                    kw = {"forward": float(msg.get("forward", 0)), "right": float(msg.get("right", 0))}
                elif cmd == "turn":
                    kw = {"turn": float(msg.get("deg", 0))}
                elif cmd == "get_settings":
                    await ws.send(json.dumps({"settings": schema(cfg), "frame_follows": False}))
                    continue
                elif cmd == "set_settings":
                    try:
                        changed = apply_changes(cfg, msg.get("changes", {}))
                    except ValueError as e:
                        await ws.send(json.dumps({"error": f"настройки не применены: {e}"}))
                        continue
                    if changed:
                        notes = list(notes) + _notes(changed, bool(STRUCTURAL & set(changed)))
                        print("; ".join(notes), flush=True)
                        if msg.get("save", True):
                            try:
                                save_changes(settings_path, cfg, changed)
                                watcher.mtime = os.path.getmtime(settings_path)
                            except (OSError, ValueError) as e:
                                notes.append(f"в {settings_path} сохранить не удалось: {e}")
                        if STRUCTURAL & set(changed):
                            await asyncio.to_thread(world.reset)
                    await ws.send(json.dumps({"settings": schema(cfg), "frame_follows": True}))
                    kw = {}
                else:
                    kw = {}
                await ws.send(json.dumps({"status": "working"}))
                try:
                    frame, info = await asyncio.to_thread(world.step, **kw)
                except Exception as e:
                    import traceback; traceback.print_exc()
                    await ws.send(json.dumps({"error": f"{type(e).__name__}: {e}"}))
                    continue
                info["notes"] = notes
                payload = pack(frame, visited_info(info), cfg.jpeg_quality)
                print(f"frame {len(payload)/1024:.0f} KiB, {info['ms_total']:.0f} ms, "
                      f"generated={len(info['generated'])}, walls={info['walls_confirmed']}"
                      + (", BLOCKED" if info["blocked"] else ""), flush=True)
                await ws.send(payload)

    return handler


"""Загружаются/создаются настройки, загружаются модели и создаётся мир, запускается сервер"""
async def main_async(a):
    cfg = load(a.settings)
    world = build_world(cfg, device=a.device, sd_model=a.sd_model, depth_model=a.depth_model)
    handler = make_handler(world, cfg, a.settings)

    async with websockets.serve(handler, a.host, a.port, max_size=None, ping_interval=None):
        print(f"consistent-world server: ws://{a.host}:{a.port}  "
              f"(модели: {cfg.sd_model}, {cfg.depth_model}, device={cfg.device})", flush=True)
        await asyncio.Future()


def main():
    ap = argparse.ArgumentParser(description="consistent-world: сервер генерируемого игрового пространства")
    ap.add_argument("--host", default="127.0.0.1", help="адрес, на котором слушает сервер (0.0.0.0 - принимать подключения с других машин)")
    ap.add_argument("--port", type=int, default=8765, help="порт сервера")
    ap.add_argument("--settings", default="settings.json", help="единый файл настроек (создаётся, если его нет)")
    ap.add_argument("--device", default=None, help="переопределяет models.device (cuda или cpu)")
    ap.add_argument("--sd-model", default=None, help="переопределяет models.sd_model (id inpainting-модели)")
    ap.add_argument("--depth-model", default=None, help="переопределяет models.depth_model (id модели глубины)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
