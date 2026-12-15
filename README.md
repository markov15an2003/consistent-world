# consistent-world

Внешняя панорамная память для консистентности генерируемого игрового пространства.

## Запуск

Нужна видеокарта NVIDIA и CUDA-сборка PyTorch

```bash
pip install -r requirements.txt
python -m server.server --settings settings.json 
# затем открыть godot_client/ в Godot и запустить сцену
```

Управление в клиенте: **W/S/A/D** — шаг вперёд/назад/влево/вправо, **Q/E** или стрелки — поворот на 15°, **R** — начать мир заново.

На миникарте красные отрезки — подтверждённые препятствия, серые — предварительные. Если шаг заблокирован препятствием, об этом сообщает строка состояния.

Режим текстуры препятствий `ip_adapter` (по умолчанию) при первом запуске скачивает IP-Adapter и CLIP-энкодер (2.5 ГБ). Без него — `obstacle_texture_mode: "paste"` или `"none"`, либо `obstacle_enabled: false`, чтобы отключить подсистему полностью.

## Настройки

Параметры метода, ресемплинга и Stable Diffusion лежат в **`settings.json`** (описание каждого — в[`SETTINGS.md`](SETTINGS.md)).

## Структура

| Путь | Назначение |
|---|---|
| `server/server.py` | WebSocket-сервер: принимает команды, возвращает кадр |
| `consistent_world/world.py` | состояние игрока, политика памяти, один шаг игры |
| `consistent_world/synth.py` | создание нового сектора: источники, слияние, inpainting, запись |
| `consistent_world/seam.py` | сшивка источников: graph-cut шов, маска шва M_seam, пуассоновское смешивание |
| `consistent_world/decoder.py` | кадр под любым углом из сохранённых секторов |
| `consistent_world/index.py` | память: ячейка → {сектор → латент} |
| `consistent_world/geometry.py` | поворот и перенос при сдвиге камеры |
| `consistent_world/obstacles.py` | препятствия: поиск по карте глубины, граф, блокировка движения, проекция в кадр |
| `consistent_world/depthutil.py` | постобработка глубины |
| `consistent_world/codec.py`, `backends/` | VAE-кодек, Stable Diffusion, Depth Anything |
| `consistent_world/config.py`, `settings.py` | все параметры, `settings.json`, перезагрузка |
| `godot_client/` | клиент на Godot 4.7 |
| `settings.json`, `SETTINGS.md` | файл настроек и описание каждого параметра |

## Отладка

При включении `misc.debug_dir` для каждого созданного сектора сохраняются `fused` (что подано в SD), `mask`, `gen` (ответ SD), `gen_matched` (после выравнивания цвета) и `final`. В консоли сервера для каждого кадра печатается размер, время и число созданных секторов (`generated=0` — кадр прочитан из памяти; `walls` — число подтверждённых препятствий; `BLOCKED` — шаг заблокирован). Для восстановленных препятствий в `debug_dir` пишется `2w_wall` — их след в кадре сектора.
