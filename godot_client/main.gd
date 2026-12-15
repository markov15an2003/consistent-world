extends Control

const TURN_STEP := 15.0 ## Угол поворота за одно нажатие, градусы
const DEFAULT_PORT := 8765 ## порт, который подставляется, если адрес введён без порта
const PREFS_PATH := "user://client.cfg" ## здесь запоминаются недавние серверы
const MAX_RECENT := 8 ## сколько недавних серверов помнить
const CONNECT_TIMEOUT := 10.0 ## через сколько секунд сдаёмся, если сервер не отвечает
const SEED_MAX := 4294967295 ## верхняя граница сида (как на сервере)
const PROMPT_MAX := 1000 ## максимальная длина промпта (как на сервере)
const PROTOCOL_MIN := 2 ## с этой версии протокола сервер умеет создавать мир с новым промптом и сидом

var url := "" ## адрес, к которому подключены (или подключаемся)
var ws := WebSocketPeer.new() ## WebSocket-соединение
var tex_rect: TextureRect ## на нём показывается кадр
var info_label: Label ## строка состояния сверху
var minimap: Control ## миникарта посещённых ячеек
var connecting := false ## соединение устанавливается
var connect_time := 0.0 ## сколько секунд уже ждём
var connected := false ## соединение открыто (и "hello" отправлен)
var hello_done := false ## получен первый кадр: известны промпт и сид мира
var pending := "" ## на какую команду ждём кадр: "hello" или "new_world"
var busy := false ## ждём ответ на команду - новый ввод пока игнорируется
var info := {} ## последняя информация от сервера
var recent: Array = [] ## недавно использованные серверы

# Стартовое меню (выбор сервера, промпт и сид мира)
var menu_open := true ## меню открыто (при запуске открыто всегда)
var menu_panel: PanelContainer ## само меню на весь экран
var menu_server_edit: LineEdit ## адрес сервера
var menu_recent: OptionButton ## список недавних серверов
var menu_connect_btn: Button
var menu_status: Label ## ход подключения и ошибки
var menu_world_box: VBoxContainer ## блок с промптом и сидом (доступен после подключения)
var menu_prompt: TextEdit
var menu_seed: SpinBox
var menu_random_btn: Button
var menu_save_cb: CheckBox ## записать промпт и сид в settings.json на сервере
var menu_new_btn: Button
var menu_continue_btn: Button
var top_bar: HBoxContainer ## кнопки в правом верхнем углу
var menu_btn: Button

# Окно настроек (F1)
var settings_open := false ## окно открыто
var settings_panel: PanelContainer ## само окно
var settings_btn: Button ## кнопка открытия в углу
var settings_tabs: TabContainer ## по вкладке на раздел settings.json
var settings_desc: Label ## описание параметра под курсором
var settings_status: Label ## результат последней операции
var settings_save_cb: CheckBox ## записывать ли изменения в settings.json
var settings_editors := {} ## имя параметра -> {node, type, value, default, desc, nullable, choices}


func _ready() -> void:
	# Область для кадра
	tex_rect = TextureRect.new()
	tex_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
	tex_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	tex_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	add_child(tex_rect)

	# Миникарта
	minimap = Control.new()
	minimap.position = Vector2(12, 40)
	minimap.size = Vector2(160, 160)
	minimap.clip_contents = true ## препятствия вне карты не рисуются
	minimap.draw.connect(_draw_minimap)
	add_child(minimap)

	# Строка состояния
	info_label = Label.new()
	info_label.position = Vector2(12, 8)
	info_label.add_theme_color_override("font_outline_color", Color.BLACK)
	info_label.add_theme_constant_override("outline_size", 4)
	add_child(info_label)

	_build_settings_ui()
	_build_menu_ui() ## последним, чтобы лежать поверх остального
	_load_prefs()
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--url="):
			menu_server_edit.text = a.substr(6)
	_open_menu()
	menu_server_edit.grab_focus()


func _process(dt: float) -> void:
	if not (connecting or connected):
		return
	ws.poll()
	var st := ws.get_ready_state()
	if st == WebSocketPeer.STATE_CONNECTING:
		connect_time += dt
		if connect_time > CONNECT_TIMEOUT:
			ws.close()
			connecting = false
			_menu_message("Сервер %s не отвечает (таймаут %d с)" % [url, int(CONNECT_TIMEOUT)], true)
	elif st == WebSocketPeer.STATE_OPEN:
		if not connected:
			connected = true
			connecting = false
			pending = "hello"
			_menu_message("Соединение установлено, получаем состояние мира...")
			send_cmd({"cmd": "hello"})
		while ws.get_available_packet_count() > 0:
			var pkt := ws.get_packet()
			if ws.was_string_packet():
				_on_text(JSON.parse_string(pkt.get_string_from_utf8()))
			else:
				_on_frame(pkt)
	elif st == WebSocketPeer.STATE_CLOSED:
		_on_disconnected()


func send_cmd(d: Dictionary) -> void:
	busy = true
	ws.send_text(JSON.stringify(d))


## Обрабатывает текстовое сообщение сервера: настройки, ошибка или "команда принята"
func _on_text(m) -> void:
	if typeof(m) != TYPE_DICTIONARY:
		return
	if m.has("settings"):
		_fill_settings(m.settings)
		if m.get("frame_follows", false):
			settings_status.text = "Применено"
			info_label.text = "Генерация..."
		else:
			settings_status.text = "Значения получены с сервера"
			busy = false
	elif m.has("error"):
		info_label.text = "Ошибка сервера: " + str(m.error)
		settings_status.text = str(m.error)
		busy = false
		var was := pending
		pending = ""
		if menu_open:
			_menu_message("Ошибка сервера: " + str(m.error), true)
			if was == "new_world":
				_set_world_section(true) ## можно поправить промпт или сид и повторить
	else:
		info_label.text = "Генерация..."


## Соединение закрыто сервером, оборвалось или не удалось: возвращаемся в меню, чтобы выбрать сервер заново
func _on_disconnected() -> void:
	var was_connected := connected
	var code := ws.get_close_code()
	var reason := ws.get_close_reason()
	connecting = false
	connected = false
	hello_done = false
	pending = ""
	busy = false
	_set_world_section(false)
	var text := "Соединение с сервером потеряно" if was_connected else "Не удалось подключиться к " + url
	if code != -1:
		text += " (код %d %s)" % [code, reason]
	_open_menu()
	_menu_message(text, true)


## Разбирает бинарный ответ сервера: <uint32 длина JSON> <JSON с информацией> <JPEG-кадр>.
func _on_frame(pkt: PackedByteArray) -> void:
	var n := pkt.decode_u32(0)
	var parsed = JSON.parse_string(pkt.slice(4, 4 + n).get_string_from_utf8())
	if parsed == null:
		return
	info = parsed
	var img := Image.new()
	if img.load_jpg_from_buffer(pkt.slice(4 + n)) != OK:
		return
	tex_rect.texture = ImageTexture.create_from_image(img)
	busy = false

	# Строка состояния: поза, число ячеек и секторов, объём памяти, время ответа, сколько секторов создано
	var gen: Array = info.get("generated", [])
	info_label.text = "поз (%.0f, %.0f)  yaw %.0f°  ячеек %d  секторов %d  %.0f КиБ  | %d мс%s" % [
		info.x, info.y, info.yaw, info.cells, info.sectors, info.index_kib, info.ms_total,
		("  (+%d сект.)" % gen.size()) if gen.size() > 0 else ""]
	if info.get("blocked", false):
		info_label.text += "  [путь преграждает препятствие]"
	var notes: Array = info.get("notes", [])
	if notes.size() > 0:
		info_label.text += "\n" + " | ".join(notes)
	minimap.queue_redraw()

	if pending == "hello":
		pending = ""
		hello_done = true
		_on_hello_ready()
	elif pending == "new_world":
		pending = ""
		_close_menu() ## мир создан - начинаем игру


## Обрабатывает нажатия клавиш и превращает их в команды серверу
func _unhandled_input(event: InputEvent) -> void:
	if menu_open: ## в меню клавиши игры не работают; Esc возвращает в игру
		if event is InputEventKey and event.pressed and not event.echo and event.keycode == KEY_ESCAPE:
			if hello_done and pending == "":
				_close_menu()
		return
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F2:
			_open_menu_from_game()
			return
		if event.keycode == KEY_F1 or (settings_open and event.keycode == KEY_ESCAPE):
			_toggle_settings()
			return
	if settings_open: ## пока открыто окно настроек, клавиши не управляют игроком
		return
	if busy or not connected:
		return
	if event is InputEventKey and event.pressed:
		match event.keycode:
			KEY_W: send_cmd({"cmd": "move", "forward": 1})
			KEY_S: send_cmd({"cmd": "move", "forward": -1})
			KEY_A: send_cmd({"cmd": "move", "right": -1})
			KEY_D: send_cmd({"cmd": "move", "right": 1})
			KEY_Q, KEY_LEFT: send_cmd({"cmd": "turn", "deg": -TURN_STEP})
			KEY_E, KEY_RIGHT: send_cmd({"cmd": "turn", "deg": TURN_STEP})
			KEY_R: send_cmd({"cmd": "reset"})


# Стартовое меню

## Строит меню: адрес сервера, подключение, затем промпт и сид мира
func _build_menu_ui() -> void:
	menu_panel = PanelContainer.new()
	menu_panel.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	var bg := StyleBoxFlat.new()
	bg.bg_color = Color(0.05, 0.06, 0.08, 1.0) ## непрозрачный: сквозь него не должна просвечивать строка состояния
	menu_panel.add_theme_stylebox_override("panel", bg)
	add_child(menu_panel)

	var center := CenterContainer.new()
	menu_panel.add_child(center)
	var box := VBoxContainer.new()
	box.custom_minimum_size = Vector2(640, 0)
	box.add_theme_constant_override("separation", 8)
	center.add_child(box)

	var title := Label.new()
	title.text = "consistent-world"
	title.add_theme_font_size_override("font_size", 28)
	box.add_child(title)

	# Сервер
	box.add_child(_section_label("Сервер"))
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	box.add_child(row)
	menu_server_edit = LineEdit.new()
	menu_server_edit.placeholder_text = "адрес сервера, например 192.168.1.5:8765 или wss://example.com"
	menu_server_edit.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	menu_server_edit.text = "127.0.0.1:%d" % DEFAULT_PORT
	menu_server_edit.text_submitted.connect(func(_t: String): _on_connect_pressed())
	row.add_child(menu_server_edit)
	menu_connect_btn = Button.new()
	menu_connect_btn.text = "Подключиться"
	menu_connect_btn.pressed.connect(_on_connect_pressed)
	row.add_child(menu_connect_btn)

	menu_recent = OptionButton.new()
	menu_recent.item_selected.connect(_on_recent_selected)
	box.add_child(menu_recent)

	menu_status = Label.new()
	menu_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	menu_status.custom_minimum_size = Vector2(0, 44)
	box.add_child(menu_status)

	# Мир
	menu_world_box = VBoxContainer.new()
	menu_world_box.add_theme_constant_override("separation", 8)
	box.add_child(menu_world_box)
	menu_world_box.add_child(_section_label("Промпт мира (суффикс качества добавляется сам)"))
	menu_prompt = TextEdit.new()
	menu_prompt.custom_minimum_size = Vector2(0, 110)
	menu_prompt.wrap_mode = TextEdit.LINE_WRAPPING_BOUNDARY
	menu_prompt.placeholder_text = "например: a lush green forest clearing, stylized 3D game, soft light"
	menu_world_box.add_child(menu_prompt)

	var seed_row := HBoxContainer.new()
	seed_row.add_theme_constant_override("separation", 8)
	menu_world_box.add_child(seed_row)
	var seed_lbl := Label.new()
	seed_lbl.text = "Сид"
	seed_row.add_child(seed_lbl)
	menu_seed = SpinBox.new()
	menu_seed.min_value = 0
	menu_seed.max_value = SEED_MAX
	menu_seed.step = 1
	menu_seed.rounded = true
	menu_seed.update_on_text_changed = true ## чтобы введённое число не терялось при нажатии кнопки
	menu_seed.custom_minimum_size = Vector2(200, 0)
	seed_row.add_child(menu_seed)
	menu_random_btn = Button.new()
	menu_random_btn.text = "Случайный"
	menu_random_btn.pressed.connect(_on_random_seed)
	seed_row.add_child(menu_random_btn)

	menu_save_cb = CheckBox.new()
	menu_save_cb.text = "Записать промпт и сид в settings.json на сервере"
	menu_save_cb.focus_mode = Control.FOCUS_NONE
	menu_world_box.add_child(menu_save_cb)

	var hint := Label.new()
	hint.text = "[Создать мир] сбрасывает мир на сервере: всё сгенерированное будет потеряно. Один и тот же промпт и сид дают один и тот же стартовый мир."
	hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	hint.add_theme_color_override("font_color", Color(0.65, 0.7, 0.75))
	menu_world_box.add_child(hint)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 8)
	menu_world_box.add_child(btn_row)
	menu_new_btn = Button.new()
	menu_new_btn.text = "Создать мир"
	menu_new_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	menu_new_btn.pressed.connect(_on_new_world_pressed)
	btn_row.add_child(menu_new_btn)
	menu_continue_btn = Button.new()
	menu_continue_btn.text = "Продолжить текущий мир"
	menu_continue_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	menu_continue_btn.pressed.connect(_close_menu)
	btn_row.add_child(menu_continue_btn)

	_set_world_section(false)


func _section_label(text: String) -> Label:
	var l := Label.new()
	l.text = text
	l.add_theme_color_override("font_color", Color(0.8, 0.85, 0.9))
	return l


## Строка состояния меню; is_error подсвечивает ошибку
func _menu_message(text: String, is_error := false) -> void:
	menu_status.text = text
	menu_status.add_theme_color_override("font_color", Color(1.0, 0.55, 0.5) if is_error else Color(1.0, 0.9, 0.5))


## Блок промпта и сида доступен только при открытом соединении
func _set_world_section(enabled: bool) -> void:
	menu_prompt.editable = enabled
	menu_seed.editable = enabled
	menu_random_btn.disabled = not enabled
	menu_save_cb.disabled = not enabled
	menu_new_btn.disabled = not enabled
	menu_continue_btn.disabled = not enabled
	menu_world_box.modulate = Color(1, 1, 1, 1.0 if enabled else 0.45)


func _open_menu() -> void:
	if settings_open:
		_toggle_settings()
	menu_open = true
	menu_panel.visible = true
	top_bar.visible = false
	if hello_done and pending == "":
		_fill_world_fields_from_info()
		_set_world_section(true)


## Меню поверх игры: показывает текущий мир, можно создать новый или сменить сервер
func _open_menu_from_game() -> void:
	_open_menu()
	if hello_done:
		_menu_message("Подключено к %s" % url)


## Закрывает меню и возвращает в игру (только при установленном соединении)
func _close_menu() -> void:
	if not hello_done:
		return
	menu_open = false
	menu_panel.visible = false
	top_bar.visible = true
	get_viewport().gui_release_focus() ## чтобы поле ввода не перехватывало клавиши игры


func _fill_world_fields_from_info() -> void:
	menu_prompt.text = str(info.get("prompt", ""))
	menu_seed.value = clampi(int(info.get("seed", 0)), 0, SEED_MAX)


## Первый кадр после подключения получен: известны промпт и сид текущего мира
func _on_hello_ready() -> void:
	_fill_world_fields_from_info()
	_set_world_section(true)
	_remember_server(url)
	if int(info.get("protocol", 1)) < PROTOCOL_MIN:
		menu_prompt.editable = false
		menu_seed.editable = false
		menu_random_btn.disabled = true
		menu_new_btn.disabled = true
		_menu_message("Подключено к %s, но сервер устарел: создание мира с новым промптом недоступно. Обновите сервер или продолжите текущий мир." % url, true)
	else:
		_menu_message("Подключено к %s. Измените промпт и сид и создайте мир или продолжите текущий." % url)


func _on_connect_pressed() -> void:
	var u := _normalize_url(menu_server_edit.text)
	if u == "":
		_menu_message("Введите адрес сервера, например 192.168.1.5:8765 или ws://host:8765", true)
		return
	_close_connection()
	url = u
	menu_server_edit.text = u
	tex_rect.texture = null
	info = {}
	info_label.text = ""
	minimap.queue_redraw()
	ws = WebSocketPeer.new()
	ws.inbound_buffer_size = 16 * 1024 * 1024
	ws.outbound_buffer_size = 64 * 1024
	ws.max_queued_packets = 64
	var err := ws.connect_to_url(url)
	if err != OK:
		_menu_message("Не удалось начать подключение к %s (ошибка %d)" % [url, err], true)
		return
	connecting = true
	connect_time = 0.0
	_set_world_section(false)
	_menu_message("Подключение к %s ..." % url)


func _close_connection() -> void:
	if connecting or connected:
		ws.close()
	connecting = false
	connected = false
	hello_done = false
	pending = ""
	busy = false


func _on_new_world_pressed() -> void:
	var p := menu_prompt.text.strip_edges()
	if p == "":
		_menu_message("Промпт не может быть пустым", true)
		return
	if p.length() > PROMPT_MAX:
		_menu_message("Промпт длиннее %d символов" % PROMPT_MAX, true)
		return
	_set_world_section(false)
	pending = "new_world"
	_menu_message("Создаётся мир (генерация первого изображения, это может занять несколько секунд)...")
	send_cmd({"cmd": "new_world", "prompt": p, "seed": int(menu_seed.value), "save": menu_save_cb.button_pressed})


func _on_random_seed() -> void:
	menu_seed.value = randi() % (SEED_MAX + 1)


func _on_recent_selected(idx: int) -> void:
	if idx > 0 and idx - 1 < recent.size():
		menu_server_edit.text = recent[idx - 1]
	menu_recent.select(0)


## Приводит введённый адрес к виду ws://host:port
func _normalize_url(raw: String) -> String:
	var s := raw.strip_edges()
	var scheme := "ws"
	if s.begins_with("ws://") or s.begins_with("wss://"):
		scheme = s.substr(0, s.find("://"))
		s = s.substr(s.find("://") + 3)
	elif s.contains("://"):
		return "" ## другой протокол
	var host := s
	var path := ""
	var slash := s.find("/")
	if slash >= 0:
		host = s.substr(0, slash)
		path = s.substr(slash).rstrip("/")
	if host == "" or host.contains(" "):
		return ""
	var has_port := host.contains("]:") if host.begins_with("[") else host.contains(":") ## IPv6 пишется в [скобках]
	if not has_port and scheme == "ws":
		host += ":%d" % DEFAULT_PORT
	return "%s://%s%s" % [scheme, host, path]


# Недавние серверы

func _load_prefs() -> void:
	var cf := ConfigFile.new()
	if cf.load(PREFS_PATH) == OK:
		var r = cf.get_value("client", "recent", [])
		if r is Array:
			for s in r:
				if s is String and s != "" and recent.size() < MAX_RECENT:
					recent.append(s)
	if recent.size() > 0:
		menu_server_edit.text = recent[0]
	_refresh_recent()


func _remember_server(u: String) -> void:
	recent.erase(u)
	recent.push_front(u)
	while recent.size() > MAX_RECENT:
		recent.pop_back()
	var cf := ConfigFile.new()
	cf.set_value("client", "recent", recent)
	cf.save(PREFS_PATH)
	_refresh_recent()


func _refresh_recent() -> void:
	menu_recent.clear()
	menu_recent.add_item("Недавние серверы...")
	for u in recent:
		menu_recent.add_item(u)
	menu_recent.select(0)
	menu_recent.visible = recent.size() > 0


## Рисует миникарту
## зелёные квадраты — посещённые ячейки, белая точка — игрок, жёлтая линия — взгляд,
## красные отрезки — подтверждённые препятствия (блокируют движение), серые — предварительные
func _draw_minimap() -> void:
	minimap.draw_rect(Rect2(Vector2.ZERO, minimap.size), Color(0, 0, 0, 0.45))
	if info.is_empty():
		return
	var c := minimap.size / 2.0 
	var px := 12.0
	var cell: float = info.get("cell", 1.0) 
	var me := Vector2(info.x / cell, info.y / cell)
	for k in info.get("visited", []):
		var p := c + (Vector2(k[0], -k[1]) - Vector2(me.x, -me.y)) * px
		minimap.draw_rect(Rect2(p - Vector2(4, 4), Vector2(8, 8)), Color(0.3, 0.8, 0.4, 0.8))
	for w in info.get("walls", []):
		var p0: Vector2 = c + (Vector2(w[0] / cell, -w[1] / cell) - Vector2(me.x, -me.y)) * px
		var p1: Vector2 = c + (Vector2(w[2] / cell, -w[3] / cell) - Vector2(me.x, -me.y)) * px
		var col := Color(1.0, 0.25, 0.25) if w[4] == 1 else Color(0.7, 0.7, 0.7, 0.8)
		minimap.draw_line(p0, p1, col, 3.0)
	var a := deg_to_rad(info.yaw)
	var dir := Vector2(sin(a), -cos(a)) * 14.0
	minimap.draw_circle(c, 4, Color.WHITE)
	minimap.draw_line(c, c + dir, Color.YELLOW, 2.0)


# Окно настроек

## Строит окно настроек
func _build_settings_ui() -> void:
	settings_panel = PanelContainer.new()
	settings_panel.set_anchors_and_offsets_preset(Control.PRESET_RIGHT_WIDE)
	settings_panel.offset_left = -520
	settings_panel.visible = false
	var bg := StyleBoxFlat.new()
	bg.bg_color = Color(0.08, 0.09, 0.11, 0.96)
	bg.set_content_margin_all(10)
	settings_panel.add_theme_stylebox_override("panel", bg)
	add_child(settings_panel)

	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 6)
	settings_panel.add_child(box)

	var title := Label.new()
	title.text = "Настройки   (⟲ — сбросит мир, ⚠ — нужен перезапуск сервера)"
	box.add_child(title)

	settings_tabs = TabContainer.new()
	settings_tabs.size_flags_vertical = Control.SIZE_EXPAND_FILL
	box.add_child(settings_tabs)

	settings_desc = Label.new()
	settings_desc.text = "Наведите курсор на параметр, чтобы увидеть описание."
	settings_desc.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	settings_desc.custom_minimum_size = Vector2(0, 96)
	settings_desc.add_theme_color_override("font_color", Color(0.8, 0.85, 0.9))
	box.add_child(settings_desc)

	settings_status = Label.new()
	settings_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	settings_status.add_theme_color_override("font_color", Color(1.0, 0.9, 0.5))
	box.add_child(settings_status)

	settings_save_cb = CheckBox.new()
	settings_save_cb.text = "Сохранять в settings.json"
	settings_save_cb.button_pressed = true
	settings_save_cb.focus_mode = Control.FOCUS_NONE
	box.add_child(settings_save_cb)

	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)
	box.add_child(row)
	for spec in [["Применить", _apply_settings], ["Отменить правки", _revert_settings], ["Закрыть (F1)", _toggle_settings]]:
		var b := Button.new()
		b.text = spec[0]
		b.focus_mode = Control.FOCUS_NONE
		b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		b.pressed.connect(spec[1])
		row.add_child(b)

	# Кнопки в правом верхнем углу: меню (сервер, новый мир) и настройки
	top_bar = HBoxContainer.new()
	top_bar.add_theme_constant_override("separation", 6)
	menu_btn = Button.new()
	menu_btn.text = "Меню (F2)"
	menu_btn.focus_mode = Control.FOCUS_NONE
	menu_btn.pressed.connect(_open_menu_from_game)
	top_bar.add_child(menu_btn)
	settings_btn = Button.new()
	settings_btn.text = "Настройки (F1)"
	settings_btn.focus_mode = Control.FOCUS_NONE
	settings_btn.pressed.connect(_toggle_settings)
	top_bar.add_child(settings_btn)
	add_child(top_bar)
	top_bar.set_anchors_and_offsets_preset(Control.PRESET_TOP_RIGHT, Control.PRESET_MODE_MINSIZE, 8)
	top_bar.grow_horizontal = Control.GROW_DIRECTION_BEGIN
	top_bar.visible = false ## пока открыто стартовое меню


## Открывает/закрывает окно настроек
func _toggle_settings() -> void:
	settings_open = not settings_open
	settings_panel.visible = settings_open
	top_bar.visible = not settings_open and not menu_open
	if settings_open:
		settings_status.text = ""
		if connected:
			send_cmd({"cmd": "get_settings"})
	else:
		get_viewport().gui_release_focus() ## чтобы поле ввода не перехватывало клавиши игры


## Перестраивает вкладки
func _fill_settings(schema: Dictionary) -> void:
	var keep := settings_tabs.current_tab ## остаёмся на той же вкладке
	for c in settings_tabs.get_children():
		settings_tabs.remove_child(c)
		c.queue_free()
	settings_editors.clear()
	for sec in schema.sections:
		var scroll := ScrollContainer.new()
		scroll.name = sec.name
		scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
		var grid := GridContainer.new()
		grid.columns = 2
		grid.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		grid.add_theme_constant_override("h_separation", 10)
		scroll.add_child(grid)
		settings_tabs.add_child(scroll)
		for p in sec.params:
			var lbl := Label.new()
			lbl.text = p.name + (" ⟲" if p.reset else "") + (" ⚠" if p.restart else "")
			lbl.custom_minimum_size = Vector2(210, 0)
			lbl.mouse_filter = Control.MOUSE_FILTER_STOP
			lbl.mouse_entered.connect(_show_desc.bind(p.name))
			var ed := _make_editor(p)
			ed.mouse_entered.connect(_show_desc.bind(p.name))
			grid.add_child(lbl)
			grid.add_child(ed)
			settings_editors[p.name] = {"node": ed, "type": p.type, "value": p.value, "default": p.default,
				"desc": p.desc, "nullable": p.nullable, "choices": p.choices}
	if keep >= 0 and keep < settings_tabs.get_tab_count():
		settings_tabs.current_tab = keep


## Создаёт поле ввода под тип параметра
func _make_editor(p: Dictionary) -> Control:
	var ed: Control
	if p.type == "bool":
		var cb := CheckBox.new()
		cb.button_pressed = bool(p.value)
		ed = cb
	elif p.type == "choice":
		var ob := OptionButton.new()
		for i in p.choices.size():
			ob.add_item(p.choices[i])
			if p.choices[i] == p.value:
				ob.select(i)
		ed = ob
	elif p.type == "int" and not p.nullable:
		var sb := SpinBox.new()
		sb.min_value = -1000000000
		sb.max_value = 1000000000
		sb.step = 1
		sb.rounded = true
		sb.value = int(p.value)
		ed = sb
	else:
		var le := LineEdit.new()
		le.text = _fmt(p.type, p.value)
		le.placeholder_text = "null" if p.nullable else ""
		le.select_all_on_focus = false
		ed = le
	ed.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	return ed


## Значение параметра как текст для поля ввода
func _fmt(type: String, v) -> String:
	if v == null:
		return ""
	if type == "int":
		return str(int(v))
	return str(v)


## Показывает описание параметра и его значение по умолчанию
func _show_desc(pname: String) -> void:
	var e: Dictionary = settings_editors.get(pname, {})
	if e.is_empty():
		return
	settings_desc.text = "%s  (по умолчанию: %s)\n%s" % [pname, JSON.stringify(e.default), e.desc]


## Сравнивает значение из поля с полученным от сервера 
func _same(a, b) -> bool:
	if a == null or b == null:
		return a == null and b == null
	if typeof(a) in [TYPE_INT, TYPE_FLOAT] and typeof(b) in [TYPE_INT, TYPE_FLOAT]:
		return absf(float(a) - float(b)) < 1e-9
	return a == b


## Читает значения из полей
func _collect_changes() -> Array:
	var changes := {}
	for pname in settings_editors:
		var e: Dictionary = settings_editors[pname]
		var ed: Control = e.node
		var val = null
		if e.type == "bool":
			val = ed.button_pressed
		elif e.type == "choice":
			val = (ed as OptionButton).get_item_text((ed as OptionButton).selected)
		elif e.type == "int" and not e.nullable:
			val = int((ed as SpinBox).value)
		else:
			var raw: String = (ed as LineEdit).text
			var txt := raw.strip_edges()
			if txt == "" and e.nullable:
				val = null
			elif e.type == "int":
				if not txt.is_valid_int():
					return ["%s: ожидается целое число" % pname, {}]
				val = txt.to_int()
			elif e.type == "float":
				if not txt.is_valid_float():
					return ["%s: ожидается число" % pname, {}]
				val = txt.to_float()
			else:
				val = raw
		if not _same(val, e.value):
			changes[pname] = val
	return ["", changes]


## Отправляет изменённые параметры серверу
func _apply_settings() -> void:
	var res := _collect_changes()
	if res[0] != "":
		settings_status.text = res[0]
		return
	var changes: Dictionary = res[1]
	if changes.is_empty():
		settings_status.text = "Нет изменений"
		return
	settings_status.text = "Применяется: " + ", ".join(changes.keys())
	send_cmd({"cmd": "set_settings", "changes": changes, "save": settings_save_cb.button_pressed})


## Возвращает поля к значениям, полученным от сервера
func _revert_settings() -> void:
	for pname in settings_editors:
		var e: Dictionary = settings_editors[pname]
		var ed: Control = e.node
		if e.type == "bool":
			(ed as CheckBox).button_pressed = bool(e.value)
		elif e.type == "choice":
			(ed as OptionButton).select(e.choices.find(e.value))
		elif e.type == "int" and not e.nullable:
			(ed as SpinBox).value = int(e.value)
		else:
			(ed as LineEdit).text = _fmt(e.type, e.value)
	settings_status.text = "Правки отменены"
