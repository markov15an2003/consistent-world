extends Control

## Угол поворота за одно нажатие, градусы.
const TURN_STEP := 15.0

var url := "ws://127.0.0.1:8765" ## адрес сервера
var ws := WebSocketPeer.new() ## WebSocket-соединение
var tex_rect: TextureRect ## на нём показывается кадр
var info_label: Label ## строка состояния сверху
var minimap: Control ## миникарта посещённых ячеек
var connected := false ## соединение уже было открыто (и "hello" отправлен)
var busy := false ## ждём ответ на команду - новый ввод пока игнорируется
var info := {} ## последняя информация от сервера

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
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--url="):
			url = a.substr(6)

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
	info_label.text = "Подключение к " + url + " ..."


	_build_settings_ui()

	ws.inbound_buffer_size = 16 * 1024 * 1024
	ws.outbound_buffer_size = 64 * 1024
	ws.max_queued_packets = 64
	ws.connect_to_url(url)


func _process(_dt: float) -> void:
	ws.poll()
	var st := ws.get_ready_state()
	if st == WebSocketPeer.STATE_OPEN:
		if not connected:
			connected = true
			send_cmd({"cmd": "hello"})
		while ws.get_available_packet_count() > 0:
			var pkt := ws.get_packet()
			if ws.was_string_packet():
				var m = JSON.parse_string(pkt.get_string_from_utf8())
				if m != null and m.has("settings"):
					_fill_settings(m.settings)
					if m.get("frame_follows", false):
						settings_status.text = "Применено"
						info_label.text = "Генерация..."
					else:
						settings_status.text = "Значения получены с сервера"
						busy = false
				elif m != null and m.has("error"):
					info_label.text = "Ошибка сервера: " + str(m.error)
					settings_status.text = str(m.error)
					busy = false 
				else:
					info_label.text = "Генерация..."
			else:
				_on_frame(pkt)
	elif st == WebSocketPeer.STATE_CLOSED:
		info_label.text = "Нет соединения с сервером (%s), код %d %s" % [url, ws.get_close_code(), ws.get_close_reason()]


func send_cmd(d: Dictionary) -> void:
	busy = true
	ws.send_text(JSON.stringify(d))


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


## Обрабатывает нажатия клавиш и превращает их в команды серверу
func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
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

	settings_btn = Button.new()
	settings_btn.text = "Настройки (F1)"
	settings_btn.focus_mode = Control.FOCUS_NONE
	settings_btn.set_anchors_and_offsets_preset(Control.PRESET_TOP_RIGHT, Control.PRESET_MODE_MINSIZE, 8)
	settings_btn.pressed.connect(_toggle_settings)
	add_child(settings_btn)


## Открывает/закрывает окно настроек
func _toggle_settings() -> void:
	settings_open = not settings_open
	settings_panel.visible = settings_open
	settings_btn.visible = not settings_open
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
