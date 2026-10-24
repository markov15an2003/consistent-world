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
				if m != null and m.has("error"):
					info_label.text = "Ошибка сервера: " + str(m.error)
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
## Карта центрирована на игроке, север (+y мира) сверху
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
	# Препятствия: ребро [x0, y0, x1, y1, подтверждено] в мировых координатах
	for w in info.get("walls", []):
		var p0: Vector2 = c + (Vector2(w[0] / cell, -w[1] / cell) - Vector2(me.x, -me.y)) * px
		var p1: Vector2 = c + (Vector2(w[2] / cell, -w[3] / cell) - Vector2(me.x, -me.y)) * px
		var col := Color(1.0, 0.25, 0.25) if w[4] == 1 else Color(0.7, 0.7, 0.7, 0.8)
		minimap.draw_line(p0, p1, col, 3.0)
	var a := deg_to_rad(info.yaw)
	var dir := Vector2(sin(a), -cos(a)) * 14.0
	minimap.draw_circle(c, 4, Color.WHITE)
	minimap.draw_line(c, c + dir, Color.YELLOW, 2.0)
