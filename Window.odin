// BF_GPU/Window.odin
//
// SDL3 window + Vulkan surface ownership, plus the Input_Backend service that
// pumps SDL events for BF_Input to consume. BF_GPU owns the window lifetime:
// created during module_register (before the surface is queried), resized via
// SDL events, destroyed during module_unload.

package BF_GPU

import "core:c"
import "core:fmt"
import "core:log"
import "core:strings"
import "core:time"
import "base:runtime"
import sdl "vendor:sdl3"
import "../../Core"
import CoreUI "../../Core/UI"
import INPUT "../BF_Input"

// Window state + handle. The internal pointer is ^sdl.Window because this file
// owns the SDL lifecycle; the public Window_Handle wraps it as rawptr so the
// rest of the renderer never imports SDL.

// Rolling frame statistics for the title. The SDL pump runs once per engine
// run-loop iteration, so the gap between pump calls is the full frame time;
// samples older than TITLE_WINDOW are dropped for a true 3 second average.
@(private)
TITLE_WINDOW :: 3 * time.Second

// SDL_SetWindowTitle is an OS call; a few updates per second is plenty.
@(private)
TITLE_UPDATE_INTERVAL :: 250 * time.Millisecond

@(private)
TITLE_SAMPLE_CAP :: 2048

// WIN_INPUT_EVENT_CAPACITY bounds the SDL -> BF_Input event ring; the spare
// room absorbs bursts without allocating.
WIN_INPUT_EVENT_CAPACITY :: 1024
// UI events carry pointer, wheel, text and resize data in addition to keys.
// The pump produces on the engine main thread and BF_UI consumes from its
// .PreUpdate system: the same SPSC discipline as the input ring above.
WIN_UI_EVENT_CAPACITY :: 4096

@(private)
Frame_Samples :: struct {
	ns:              [TITLE_SAMPLE_CAP]u64,
	tick:            [TITLE_SAMPLE_CAP]time.Tick,
	head:            int, // next write slot
	tail:            int, // oldest live slot
	count:           int,
	last_tick:       time.Tick, // tick of the last presented frame sample
	last_title_tick: time.Tick,
	last_presented:  u64, // renderer presented_frames at last sample
	has_presented:   bool,
	has_title:       bool,
}

// Window_Popup is one torn-out UI panel. BF_UI owns the float rect; this
// module owns the OS window and remembers the panel's client-space position so
// popup mouse events can be translated into the main window's client space
// (where CalcUI hit-tests floats).
//
// The record is the opaque handle BF_UI holds, heap-allocated so its address
// stays valid while `popups` grows. `window` is nil until the pump creates the
// SDL window: BF_UI calls in from a DAG worker, and SDL/DWM must only be
// touched on the engine main thread, so creation, placement and destruction
// are deferred to win_popup_sync_pending.
Window_Popup :: struct {
	window:    ^sdl.Window, // nil until win_popup_sync_pending creates it
	window_id: u64,         // SDL window id, 0 until the window exists
	title:     string,      // owned; used by the pump when it creates the window

	logical_x, logical_y, logical_w, logical_h: f32,
	// placed is false until the first rect is applied, so a float at (0, 0)
	// is moved off the window manager's default position.
	placed: bool,

	// applied_x/applied_y is the rect the SDL window actually had when the
	// queued mouse events were generated; it can trail logical_x/logical_y by
	// one frame because placement is deferred to the pump. Event translation
	// must use it, not the desired rect.
	applied_x, applied_y: f32,

	// Work queued by the UI worker and applied by the platform pump.
	pending_create:  bool,
	pending_rect:    bool,
	pending_raise:   bool,
	pending_destroy: bool,

	// density is refreshed by the pump; the UI worker reads only this cached
	// value instead of calling SDL off the main thread.
	density: f32,
}

@(private)
Window_State :: struct {
	allocator:      runtime.Allocator,
	window:         ^sdl.Window, // SDL3 window; nil when headless
	window_id:      u64,          // SDL window id, for UI event routing
	base_title:     string, // owned; prefix for the stats title
	surface:        u64, // VkSurfaceKHR (opaque; backend fills)
	width:          u32,
	height:         u32,
	resize_pending: bool,
	// Per-frame window size snapshot. The pump samples the window once per drain
	// so the UI Resized event and the swapchain extent always describe the same
	// size; re-reading mid-frame during a live resize lets the two disagree.
	frame_pixel_w, frame_pixel_h:     u32,
	frame_logical_w, frame_logical_h: u32,
	// Stable DPI scale from the window's display. SDL's pixel density is
	// pixels/logical and flickers while the window manager resizes the window,
	// so it must not drive UI layout or its point-to-pixel scaling.
	display_scale:  f32,
	stats:          Frame_Samples,
	// Engine_State (via lib_context_query); BF_GPU owns the close-button
	// translation and sets engine_state.quit_requested from the pump.
	// BF_Input's DAG system may also see the same event; both paths are
	// idempotent.
	engine_state:   ^Core.Engine_State,
	input_backend:  ^INPUT.Input_Backend,
	lib_ctx:        ^Core.Lib_Context,

	// SDL keyboard / quit events translated by the pump into a fixed SPSC ring
	// that BF_Input pops. events_drained guards the fallback where no platform
	// pump is registered.
	input_events:      [WIN_INPUT_EVENT_CAPACITY]INPUT.Raw_Input_Event,
	input_event_read:  int,
	input_event_write: int,
	events_drained:    bool,

	// UI-specific event ring consumed by BF_UI through BF_GPU.UIInput.
	ui_events:         [WIN_UI_EVENT_CAPACITY]CoreUI.UI_Input_Event,
	ui_event_read:     int,
	ui_event_write:    int,

	// Published by BF_UI through the UIInput service: the UI is using the
	// pointer / keyboard, so the game should not receive those events.
	ui_capture_pointer:  bool,
	ui_capture_keyboard: bool,
	// Buttons whose down event reached BF_Input; their up event is released
	// even if pointer capture started in between, so game state cannot stick.
	game_mouse_buttons:  u32,

	// Cursors created lazily from the CalcUI Cursor enum.
	cursors:      [17]^sdl.Cursor,
	cursor_index: int,
	cursor_set:   bool,

	// Torn-out panel windows created through the UIInput service; entries are
	// heap-allocated so the opaque handle is stable across appends.
	popups:       [dynamic]^Window_Popup,

	// Native file-dialog queue; the lock covers worker requests and the SDL
	// completion callback (see File_Dialog.odin).
	file_dialogs: File_Dialog_State,

	initialized:    bool,
	// revealed is set once the first frame is ready to present. The window is
	// created hidden so the OS never shows an unrendered black surface while
	// device, pipeline and editor UI setup run.
	revealed:       bool,
}

@(private)
WINDOW_STATE_VALUE: Window_State = {}

// Window_Handle is the public type for anything in BF_GPU that needs the SDL
// window (swapchain, surface creation); rawptr keeps SDL types out of the
// rest of the renderer. width/height are drawable pixels.
Window_Handle :: struct {
	handle:    rawptr, // ^sdl.Window (opaque outside Window.odin)
	width:     u32,
	height:    u32,
}

// Public service name; another renderer or the editor may register its own
// window under this name to override BF_GPU's.
WINDOW_SERVICE_NAME :: "BF_GPU.Window"

//* Lifecycle
window_init :: proc(st: ^Window_State, title: cstring, w, h: u32, allocator := context.allocator) -> bool {
	st.allocator = allocator
	st.base_title = strings.clone(string(title), allocator)
	st.width  = w
	st.height = h
	st.input_event_read  = 0
	st.input_event_write = 0
	st.events_drained    = false
	st.ui_event_read     = 0
	st.ui_event_write    = 0
	st.frame_pixel_w     = 0
	st.frame_pixel_h     = 0
	st.frame_logical_w   = 0
	st.frame_logical_h   = 0
	st.display_scale     = 1
	st.stats.last_tick = time.tick_now()
	st.stats.last_presented = 0
	st.stats.has_presented  = false
	st.popups = make([dynamic]^Window_Popup, 0, 4, allocator)

	// Project.toml may omit the window size; fall back to a sane default.
	if st.width == 0 {
		st.width = 800
		log.info("Project settings does not list Window_State.width: ")
	}
	if st.height == 0 {
		st.height = 600
		log.info("Project settings does not list Window_State.height: ")
	}

	// SDL_Init is idempotent across repeated calls.
	if !sdl.Init({.VIDEO, .EVENTS, .GAMEPAD}) {
		log.errorf("[BF_GPU] SDL_Init failed: %s", sdl.GetError())
		return false
	}

	window_flags := sdl.WindowFlags(sdl.WINDOW_VULKAN | sdl.WINDOW_RESIZABLE | sdl.WINDOW_HIGH_PIXEL_DENSITY)
	when ODIN_OS == .Windows {
		// Keep the window unmapped until the first frame is ready (see
		// window_show_once); setup takes seconds on an integrated GPU and a
		// visible hollow window reads as a hang.
		window_flags |= sdl.WINDOW_HIDDEN
	}
	when #config(BF_GPU_WINDOW_ON_TOP, false) {
		window_flags |= sdl.WINDOW_ALWAYS_ON_TOP
	}
	st.window = sdl.CreateWindow(title, c.int(st.width), c.int(st.height), window_flags)
	if st.window == nil {
		log.errorf("[BF_GPU] SDL_CreateWindow failed: %s", sdl.GetError())
		sdl.QuitSubSystem({.VIDEO, .EVENTS, .GAMEPAD})
		return false
	}
	st.window_id = u64(sdl.GetWindowID(st.window))
	st.revealed = false

	// SDL3 delivers no SDL_EVENT_TEXT_INPUT until text input is started, which
	// would leave every CalcUI text field read-only. Start it for the lifetime
	// of the window; CalcUI uses the candidate area to position the IME.
	if !sdl.StartTextInput(st.window) {
		log.warnf("[BF_GPU] SDL_StartTextInput failed: %s", sdl.GetError())
	}

	// Surface creation is deferred until the Vulkan instance exists.
	st.surface = 0

	// Register the Input_Backend service so BF_Input can find it.
	st.input_backend = new(INPUT.Input_Backend, allocator)
	st.input_backend.name        = "BF_GPU.InputBackend"
	st.input_backend.poll_event  = sdl3_input_poll_event
	st.input_backend.query       = sdl3_input_query
	st.input_backend.connected   = sdl3_input_connected
	st.input_backend.shutdown    = sdl3_input_shutdown
	st.input_backend.set_relative_mouse = sdl3_input_set_relative_mouse
	st.input_backend.relative_mouse     = sdl3_input_relative_mouse

	if ctx := st.lib_ctx; ctx != nil {
		register_input_backend_service(ctx, st.input_backend)
		register_ui_input_service(ctx)
		register_file_dialog_service(ctx)
		// Cache the engine's shared Engine_State for the close-button pump.
		if raw := Core.lib_context_query(ctx, Core.CORE_LIB_INTERFACE_ENGINE_STATE, Core.ENGINE_STATE_API_VERSION); raw != nil {
			st.engine_state = cast(^Core.Engine_State)raw
		}
	}

	st.initialized = true

	// Snapshot the created window once; the UI seed and the initial swapchain
	// both read this snapshot.
	if scale := sdl.GetWindowDisplayScale(st.window); scale > 0 {
		st.display_scale = scale
	}
	if pw, ph, lw, lh, ok := win_sample_frame_size(st); ok {
		st.frame_pixel_w   = pw
		st.frame_pixel_h   = ph
		st.frame_logical_w = lw
		st.frame_logical_h = lh
	} else {
		st.frame_pixel_w   = st.width
		st.frame_pixel_h   = st.height
		st.frame_logical_w = st.width
		st.frame_logical_h = st.height
	}

	// Seed the UI input ring with the initial drawable size; BF_UI contexts
	// created during activation otherwise keep their default until a resize.
	win_ui_event_enqueue(CoreUI.UI_Input_Event {
		kind   = .Resized,
		width  = f32(st.frame_logical_w),
		height = f32(st.frame_logical_h),
	})

	// Close-button pump: runs once per frame on the engine main thread before
	// the DAG dispatches, so the quit flag is visible to engine_poll_quit on
	// the same frame. Route via engine_state.register_pump, NOT the SDK helper
	// Core.engine_register_platform_pump: the SDK helper writes to the DLL's
	// own (nil) GLOBAL_ENGINE_STATE, which engine.run never reads.
	if st.engine_state != nil && st.engine_state.register_pump != nil {
		if st.engine_state.register_pump("BF_GPU.SDLClose", sdl3_pump_sdl_events) {
			log.info("[BF_GPU] platform pump registered")
		}
	}

	log.infof("[BF_GPU] window created (%dx%d) + Input_Backend registered", st.width, st.height)
	return true
}

// window_show_once maps the window onto the desktop the first time it is
// called. On Windows the window is created hidden; the first frame calls this
// so the user sees the finished UI instead of a black surface while Vulkan
// pipelines and the editor tree are built.
window_show_once :: proc() {
	st := &WINDOW_STATE_VALUE
	if st.window == nil || st.revealed do return
	// Capture runs are off-screen verification; they must not pop a window.
	if capture_enabled() do return
	st.revealed = true
	_ = sdl.ShowWindow(st.window)
	_ = sdl.RaiseWindow(st.window)
}

// sdl3_pump_sdl_events is the engine platform pump: drains SDL once per frame
// on the engine main thread and translates window-level signals. Idempotent,
// so BF_Input's fallback drain simply sees an empty queue.
@(private = "file")
sdl3_pump_sdl_events :: proc() {
	st := &WINDOW_STATE_VALUE
	if !st.initialized do return

	// Draining SDL here (before the DAG) keeps every SDL call on the main
	// thread; BF_Input consumes the translated ring from its PollEvents step.
	st.events_drained = true
	win_drain_sdl_events()

	// BF_UI queues popup-window work from the .PreRender worker; apply it here,
	// on the main thread, before the DAG runs.
	win_popup_sync_pending()

	// Dialogs are queued from editor workers and must be started here too.
	file_dialog_sync_pending()

	// Frame stats in the title are a debug-build aid only.
	when ODIN_DEBUG {
		window_record_frame(st)
		window_update_title(st)
	}
}

// window_record_frame appends the wall time between actually presented frames
// to the rolling sample ring and drops samples that left the 3 second window.
// Pump iterations that skipped presentation (busy swapchain, occlusion) are
// not frames, so counting them would report a fake FPS while the editor lags.
@(private = "file")
window_record_frame :: proc(st: ^Window_State) {
	s := &st.stats
	presented := BF_GPU_STATE.module.presented_frames
	now := time.tick_now()
	if !s.has_presented {
		s.has_presented = true
		s.last_presented = presented
		s.last_tick = now
	} else if presented != s.last_presented {
		frames := i64(presented - s.last_presented)
		dt := time.tick_diff(s.last_tick, now)
		if frames > 1 do dt /= time.Duration(frames)
		if dt > 0 {
			s.ns[s.head]   = u64(dt)
			s.tick[s.head] = now
			s.head = (s.head + 1) % TITLE_SAMPLE_CAP
			if s.count == TITLE_SAMPLE_CAP {
				s.tail = (s.tail + 1) % TITLE_SAMPLE_CAP
			} else {
				s.count += 1
			}
		}
		s.last_tick = now
		s.last_presented = presented
	}

	for s.count > 0 && time.tick_since(s.tick[s.tail]) > TITLE_WINDOW {
		s.tail = (s.tail + 1) % TITLE_SAMPLE_CAP
		s.count -= 1
	}
}

// window_update_title averages the rolling window and rewrites the
// window title (throttled; SDL_SetWindowTitle hits the OS).
@(private = "file")
window_update_title :: proc(st: ^Window_State) {
	if st.window == nil do return
	s := &st.stats
	if s.count == 0 && !s.has_presented do return
	if s.has_title && time.tick_since(s.last_title_tick) < TITLE_UPDATE_INTERVAL do return
	s.last_title_tick = time.tick_now()
	s.has_title       = true

	sum: u64
	for i in 0 ..< s.count {
		sum += s.ns[(s.tail + i) % TITLE_SAMPLE_CAP]
	}
	avg_ms := f64(0)
	if s.count > 0 do avg_ms = f64(sum) / f64(s.count) / 1e6
	fps := f64(0)
	if avg_ms > 0 do fps = 1000.0 / avg_ms

	gpu := &BF_GPU_STATE.module.gpu
	buf: [192]u8
	title := fmt.bprintf(
		buf[:len(buf) - 1], "%s - %.1f FPS | %.2f ms | %d draws | %d instances",
		st.base_title, fps, avg_ms,
		gpu_scene_draw_call_count(gpu),
		gpu_scene_visible_instance_count(gpu),
	)
	buf[len(title)] = 0
	_ = sdl.SetWindowTitle(st.window, cstring(&buf[0]))
}

// window_destroy is called by module_unload after the run loop exits; the loop
// exits because BF_Input's quit provider reported a close-window or
// engine-shutdown event. BF_GPU never destroys the window in response to an
// SDL event itself.
window_destroy :: proc(st: ^Window_State) {
	if !st.initialized do return

	// Popups sit on Vulkan surfaces this module created; drop them before the
	// SDL video subsystem goes away.
	for p in st.popups {
		if p == nil do continue
		win_popup_destroy_and_free(st, p)
	}
	delete(st.popups)
	st.popups = nil

	if st.window != nil {
		_ = sdl.StopTextInput(st.window)
		sdl.DestroyWindow(st.window)
		st.window = nil
	}
	st.surface = 0
	delete(st.base_title, st.allocator)
	st.base_title = ""

	if st.input_backend != nil {
		if st.input_backend.shutdown != nil do st.input_backend.shutdown(st.input_backend)
		free(st.input_backend, st.allocator)
		st.input_backend = nil
	}

	// Release the subsystems but not SDL_Quit: other modules may still use SDL,
	// and QuitSubSystem lets the process re-init later.
	sdl.QuitSubSystem({.VIDEO, .EVENTS, .GAMEPAD})

	st.initialized = false
	log.info("[BF_GPU] window destroyed")
}

//* Accessors
// window_get_handle returns the window's per-frame pixel size snapshot. Sampling
// once per frame keeps the swapchain extent stable while the UI lays out from
// the same snapshot.
window_get_handle :: proc() -> Window_Handle {
	st := &WINDOW_STATE_VALUE
	width, height := st.frame_pixel_w, st.frame_pixel_h
	if width == 0 || height == 0 {
		width, height = st.width, st.height
	}
	return Window_Handle{
		handle = st.window,
		width  = width,
		height = height,
	}
}

// win_sample_frame_size reads the live window once: drawable pixels for the
// swapchain, and the logical size those pixels map to at the display scale.
@(private = "file")
win_sample_frame_size :: proc(st: ^Window_State) -> (pw, ph, lw, lh: u32, ok: bool) {
	if st == nil || st.window == nil do return 0, 0, 0, 0, false
	w, h: c.int
	if !sdl.GetWindowSizeInPixels(st.window, &w, &h) || w <= 0 || h <= 0 do return 0, 0, 0, 0, false
	scale := st.display_scale
	if !(scale > 0) do scale = 1
	pw, ph = u32(w), u32(h)
	lw = u32(max(i32(f32(pw) / scale + 0.5), 1))
	lh = u32(max(i32(f32(ph) / scale + 0.5), 1))
	return pw, ph, lw, lh, true
}

// win_refresh_frame_size publishes a new snapshot when the window changed,
// latching resize_pending and queueing one UI Resized event with the matching
// logical size.
@(private = "file")
win_refresh_frame_size :: proc(st: ^Window_State) {
	if st == nil || st.window == nil do return
	scale := sdl.GetWindowDisplayScale(st.window)
	if !(scale > 0) do scale = st.display_scale
	if !(scale > 0) do scale = 1
	if scale != st.display_scale {
		st.display_scale = scale
	}
	pw, ph, lw, lh, ok := win_sample_frame_size(st)
	if !ok do return
	pixel_changed := pw != st.frame_pixel_w || ph != st.frame_pixel_h
	if !pixel_changed && lw == st.frame_logical_w && lh == st.frame_logical_h do return
	st.frame_pixel_w   = pw
	st.frame_pixel_h   = ph
	st.frame_logical_w = lw
	st.frame_logical_h = lh
	if pixel_changed do st.resize_pending = true
	win_ui_event_enqueue(CoreUI.UI_Input_Event {
		kind      = .Resized,
		width     = f32(lw),
		height    = f32(lh),
		window_id = st.window_id,
	})
}

window_get_surface :: proc() -> u64 { return WINDOW_STATE_VALUE.surface }

window_set_surface :: proc(surface: u64) {
	WINDOW_STATE_VALUE.surface = surface
}

window_resize_pending :: proc() -> bool { return WINDOW_STATE_VALUE.resize_pending }
window_clear_resize :: proc() { WINDOW_STATE_VALUE.resize_pending = false }

// Requests a graceful engine shutdown from a fatal renderer error (device loss);
// the engine loop exits on its next frame boundary.
window_request_engine_quit :: proc() {
	if WINDOW_STATE_VALUE.engine_state != nil {
		WINDOW_STATE_VALUE.engine_state.quit_requested = true
	}
}

// window_is_occluded is true when the compositor has no visible surface for the
// window; presenting/acquiring then wedges Windows WSI for seconds, so the
// renderer skips the frame and keeps streaming assets instead.
window_is_occluded :: proc() -> bool {
	window := WINDOW_STATE_VALUE.window
	if window == nil do return false
	flags := sdl.GetWindowFlags(window)
	return .OCCLUDED in flags || .MINIMIZED in flags || .HIDDEN in flags
}

// Internal: SDL3 -> Raw_Input_Event translation.
//
// win_drain_sdl_events is the single SDL drain point: the platform pump calls
// it on the engine main thread before the DAG, and BF_Input's PollEvents step
// calls it only when no pump is registered.

@(private = "file")
win_input_enqueue :: proc(ev: INPUT.Raw_Input_Event) {
	st := &WINDOW_STATE_VALUE
	next := (st.input_event_write + 1) % WIN_INPUT_EVENT_CAPACITY
	if next == st.input_event_read do return
	st.input_events[st.input_event_write] = ev
	st.input_event_write = next
}

@(private = "file")
win_input_pop :: proc(out: ^INPUT.Raw_Input_Event) -> bool {
	st := &WINDOW_STATE_VALUE
	if st.input_event_read == st.input_event_write do return false
	out^ = st.input_events[st.input_event_read]
	st.input_event_read = (st.input_event_read + 1) % WIN_INPUT_EVENT_CAPACITY
	return true
}

@(private = "file")
win_ui_event_enqueue :: proc(ev: CoreUI.UI_Input_Event) {
	st := &WINDOW_STATE_VALUE
	e := ev
	// Stamp the main window id so BF_UI can route the event to the contexts
	// that belong to it. A caller that knows a different window may set it.
	if e.window_id == 0 do e.window_id = st.window_id
	next := (st.ui_event_write + 1) % WIN_UI_EVENT_CAPACITY
	if next == st.ui_event_read do return
	st.ui_events[st.ui_event_write] = e
	st.ui_event_write = next
}

// gpu_ui_input_poll_event is the BF_GPU.UIInput service entry point. BF_UI
// drains it at .PreUpdate and forwards each event to its CalcUI contexts.
gpu_ui_input_poll_event :: proc(instance: rawptr, out: ^CoreUI.UI_Input_Event) -> bool {
	st := cast(^Window_State)instance
	if st == nil || !st.initialized || out == nil do return false
	if st.ui_event_read == st.ui_event_write do return false
	out^ = st.ui_events[st.ui_event_read]
	st.ui_event_read = (st.ui_event_read + 1) % WIN_UI_EVENT_CAPACITY
	return true
}

// gpu_ui_input_set_capture stores the UI's capture state. The event pump reads
// it to withhold game pointer and keyboard input while the UI is using them.
gpu_ui_input_set_capture :: proc(instance: rawptr, wants_pointer, wants_keyboard: bool) {
	st := cast(^Window_State)instance
	if st == nil do return
	st.ui_capture_pointer  = wants_pointer
	st.ui_capture_keyboard = wants_keyboard
}

// gpu_ui_input_display_scale is the cached display DPI scale, stable across
// live resizes (see Window_State.display_scale).
gpu_ui_input_display_scale :: proc(instance: rawptr) -> f32 {
	st := cast(^Window_State)instance
	if st == nil || !(st.display_scale > 0) do return 1
	return st.display_scale
}

// gpu_ui_input_window_size is the logical client size in points, from the
// per-frame snapshot so it matches the swapchain extent the frame renders into.
gpu_ui_input_window_size :: proc(instance: rawptr, width, height: ^i32) -> bool {
	st := cast(^Window_State)instance
	if st == nil || width == nil || height == nil do return false
	if st.frame_logical_w > 0 && st.frame_logical_h > 0 {
		width^  = i32(st.frame_logical_w)
		height^ = i32(st.frame_logical_h)
		return true
	}
	if st.window == nil do return false
	w, h: c.int
	if !sdl.GetWindowSize(st.window, &w, &h) do return false
	width^  = i32(w)
	height^ = i32(h)
	return true
}

// The SDL system cursor for each CalcUI Cursor, in the same order.
@(private)
GPU_SYSTEM_CURSORS := [?]sdl.SystemCursor {
	.DEFAULT, .POINTER, .TEXT, .CROSSHAIR, .WAIT, .NOT_ALLOWED, .MOVE, .MOVE,
	.NS_RESIZE, .W_RESIZE, .E_RESIZE, .N_RESIZE, .S_RESIZE,
	.NW_RESIZE, .NE_RESIZE, .SW_RESIZE, .SE_RESIZE,
}

gpu_ui_input_set_cursor :: proc(instance: rawptr, cursor: u32) {
	st := cast(^Window_State)instance
	if st == nil || st.window == nil do return

	index := int(cursor)
	if index < 0 || index >= len(GPU_SYSTEM_CURSORS) do index = 0
	if st.cursor_set && st.cursor_index == index do return

	st.cursor_index = index
	st.cursor_set   = true
	if st.cursors[index] == nil {
		st.cursors[index] = sdl.CreateSystemCursor(GPU_SYSTEM_CURSORS[index])
	}
	if st.cursors[index] != nil {
		_ = sdl.SetCursor(st.cursors[index])
	}
}

// gpu_ui_input_get_clipboard copies the system clipboard into `out` and
// returns the full byte length (which may exceed `capacity` when truncated).
gpu_ui_input_get_clipboard :: proc(instance: rawptr, out: [^]u8, capacity: u32) -> u32 {
	_ = instance
	if !sdl.HasClipboardText() do return 0

	data := sdl.GetClipboardText()
	if data == nil do return 0
	defer sdl.free(cast(rawptr)data)

	text := string(cast(cstring)data)
	length := u32(len(text))
	if out != nil && capacity > 0 {
		n := min(length, capacity)
		copy(out[:n], data[:n])
	}
	return length
}

gpu_ui_input_set_clipboard :: proc(instance: rawptr, text: [^]u8, length: u32) {
	_ = instance
	if text == nil || length == 0 {
		_ = sdl.SetClipboardText("")
		return
	}
	cstring_text := strings.clone_to_cstring(string(text[:length]), context.temp_allocator)
	_ = sdl.SetClipboardText(cstring_text)
}

// gpu_ui_input_window_handle exposes the SDL window for CalcUI's native
// accessibility bridge.
gpu_ui_input_window_handle :: proc(instance: rawptr) -> rawptr {
	st := cast(^Window_State)instance
	if st == nil || st.window == nil do return nil
	return cast(rawptr)st.window
}

// gpu_ui_input_set_text_input_area positions the IME candidate window. A
// disabled area clears the previous rect.
gpu_ui_input_set_text_input_area :: proc(instance: rawptr, x, y, w, h: f32, enabled: bool) {
	st := cast(^Window_State)instance
	if st == nil || st.window == nil do return
	if !enabled {
		_ = sdl.SetTextInputArea(st.window, nil, 0)
		return
	}
	rect := sdl.Rect{x = c.int(x), y = c.int(y), w = c.int(w), h = c.int(h)}
	_ = sdl.SetTextInputArea(st.window, &rect, 0)
}

// gpu_ui_input_open_url hands a link to the OS default browser.
gpu_ui_input_open_url :: proc(instance: rawptr, text: [^]u8, length: u32) {
	_ = instance
	if text == nil || length == 0 do return
	url := strings.clone_to_cstring(string(text[:length]), context.temp_allocator)
	_ = sdl.OpenURL(url)
}

// gpu_ui_input_window_id is the main window id used for event routing.
gpu_ui_input_window_id :: proc(instance: rawptr) -> u64 {
	st := cast(^Window_State)instance
	if st == nil do return 0
	return st.window_id
}

// ---------------------------------------------------------------------------
//* Torn-out panel windows

// win_client_origin is the main window's client-area origin in screen
// coordinates; SDL3's GetWindowPosition already excludes the frame borders on
// Windows.
@(private = "file")
win_client_origin :: proc(st: ^Window_State) -> (x, y: f32) {
	if st == nil || st.window == nil do return 0, 0
	px, py: c.int
	if !sdl.GetWindowPosition(st.window, &px, &py) do return 0, 0
	return f32(px), f32(py)
}

@(private = "file")
win_popup_from_handle :: proc(st: ^Window_State, window: rawptr) -> ^Window_Popup {
	if st == nil || window == nil do return nil
	token := cast(^Window_Popup)window
	for p in st.popups {
		if p == token do return p
	}
	return nil
}

// win_popup_destroy_and_free releases a popup's Vulkan target, then its SDL
// window, then the record. Surface/swapchain must die before the window.
@(private = "file")
win_popup_destroy_and_free :: proc(st: ^Window_State, p: ^Window_Popup) {
	gpu_ui_target_destroy_window(cast(rawptr)p)
	if p.window != nil do sdl.DestroyWindow(p.window)
	delete(p.title, st.allocator)
	free(p, st.allocator)
}

// win_popup_sdl_window resolves the opaque popup handle to the SDL window the
// pump created for it (nil until then).
@(private)
win_popup_sdl_window :: proc(window: rawptr) -> ^sdl.Window {
	p := win_popup_from_handle(&WINDOW_STATE_VALUE, window)
	return p == nil ? nil : p.window
}

@(private = "file")
win_popup_from_window_id :: proc(st: ^Window_State, id: u64) -> ^Window_Popup {
	if st == nil || id == 0 do return nil
	for p in st.popups {
		if p != nil && p.window_id == id do return p
	}
	return nil
}

// win_popup_sync_pending applies queued popup work on the engine main thread,
// before the DAG, so every SDL/DWM call happens on the owning thread.
@(private = "file")
win_popup_sync_pending :: proc() {
	st := &WINDOW_STATE_VALUE
	if !st.initialized || st.popups == nil do return

	i := 0
	for i < len(st.popups) {
		p := st.popups[i]
		if p == nil {
			ordered_remove(&st.popups, i)
			continue
		}

		if p.pending_destroy {
			win_popup_destroy_and_free(st, p)
			ordered_remove(&st.popups, i)
			continue
		}

		if p.window == nil && p.pending_create {
			name: cstring = "Panel"
			if len(p.title) > 0 {
				name = strings.clone_to_cstring(p.title, context.temp_allocator)
			}
			w := c.int(max(p.logical_w, 1))
			h := c.int(max(p.logical_h, 1))
			window := sdl.CreateWindow(
				name,
				w,
				h,
				sdl.WindowFlags{.VULKAN, .BORDERLESS, .HIDDEN, .HIGH_PIXEL_DENSITY},
			)
			if window == nil {
				log.warnf("[BF_GPU] could not create a window for '%s': %s", name, sdl.GetError())
				// Keep the record so a later pump can retry.
				i += 1
				continue
			}
			if !sdl.SetWindowParent(window, st.window) {
				log.warnf("[BF_GPU] could not parent the window for '%s': %s", name, sdl.GetError())
			}
			win_popup_enable_blur(window)

			p.window         = window
			p.window_id      = u64(sdl.GetWindowID(window))
			p.pending_create = false
			p.pending_rect   = true
		}

		if p.window != nil && p.pending_rect {
			ox, oy := win_client_origin(st)
			_ = sdl.SetWindowPosition(p.window, c.int(ox + p.logical_x), c.int(oy + p.logical_y))
			_ = sdl.SetWindowSize(p.window, c.int(max(p.logical_w, 1)), c.int(max(p.logical_h, 1)))
			_ = sdl.ShowWindow(p.window)
			p.applied_x    = p.logical_x
			p.applied_y    = p.logical_y
			p.pending_rect = false
			p.placed       = true
			gpu_ui_target_mark_dirty(cast(rawptr)p)
		}

		if p.window != nil && p.pending_raise {
			_ = sdl.RaiseWindow(p.window)
			p.pending_raise = false
		}

		if p.window != nil {
			density := sdl.GetWindowDisplayScale(p.window)
			if density > 0 && density != p.density {
				p.density = density
				// Re-pack the float at the new density and repaint its window.
				gpu_ui_target_mark_dirty(cast(rawptr)p)
				win_ui_event_enqueue(CoreUI.UI_Input_Event {
					kind      = .Exposed,
					window_id = p.window_id,
				})
			}
		}

		i += 1
	}
}

// gpu_ui_input_window_create queues one borderless, Vulkan-capable popup window
// owned by the editor window (not OS-global always-on-top). Runs on the
// .PreRender worker, so it must not touch SDL; the pump creates the window.
gpu_ui_input_window_create :: proc(
	instance: rawptr,
	title: [^]u8,
	title_len: u32,
	x, y, w, h: f32,
) -> rawptr {
	st := cast(^Window_State)instance
	if st == nil || !st.initialized || st.window == nil do return nil

	p := new(Window_Popup, st.allocator)
	if p == nil do return nil
	p^ = Window_Popup {
		logical_x      = x,
		logical_y      = y,
		logical_w      = w,
		logical_h      = h,
		density        = 1,
		pending_create = true,
		pending_rect   = true,
		pending_raise  = true,
	}
	if title != nil && title_len > 0 {
		p.title = strings.clone(string(title[:title_len]), st.allocator)
	}
	append(&st.popups, p)
	return cast(rawptr)p
}

// gpu_ui_input_window_destroy queues a popup for teardown. The pump destroys
// the Vulkan target, the SDL window and the record on the main thread.
gpu_ui_input_window_destroy :: proc(instance: rawptr, window: rawptr) {
	st := cast(^Window_State)instance
	p := win_popup_from_handle(st, window)
	if p == nil do return
	p.pending_destroy = true
	p.pending_create  = false
}

// gpu_ui_input_window_set_rect records a new client-space rect for a popup.
// The pump applies it to the SDL window; an unchanged rect queues no work.
gpu_ui_input_window_set_rect :: proc(
	instance: rawptr,
	window: rawptr,
	x, y, w, h: f32,
	do_raise: bool,
) {
	st := cast(^Window_State)instance
	p := win_popup_from_handle(st, window)
	if p == nil || p.pending_destroy do return

	if !p.placed || x != p.logical_x || y != p.logical_y || w != p.logical_w || h != p.logical_h {
		p.logical_x    = x
		p.logical_y    = y
		p.logical_w    = w
		p.logical_h    = h
		p.pending_rect = true
	}
	if do_raise do p.pending_raise = true
	p.placed = true
}

// gpu_ui_input_window_pixel_density is a popup's cached density (refreshed by
// the pump, so this is safe on the UI worker).
gpu_ui_input_window_pixel_density :: proc(instance: rawptr, window: rawptr) -> f32 {
	st := cast(^Window_State)instance
	p := win_popup_from_handle(st, window)
	if p == nil || !(p.density > 0) do return 1
	return p.density
}

gpu_ui_input_window_id_of :: proc(instance: rawptr, window: rawptr) -> u64 {
	st := cast(^Window_State)instance
	p := win_popup_from_handle(st, window)
	if p == nil do return 0
	return p.window_id
}

// win_source_window resolves the window an SDL event came from. A popup is
// returned as its record; the main window (and unknown ids) return nil so the
// caller keeps the historical main-window behaviour.
@(private = "file")
win_source_window :: proc(st: ^Window_State, id: sdl.WindowID) -> (popup: ^Window_Popup, window_id: u64) {
	if id == 0 do return nil, st.window_id
	value := u64(id)
	if value == st.window_id do return nil, st.window_id
	if p := win_popup_from_window_id(st, value); p != nil do return p, value
	return nil, value
}

// win_event_pos converts a popup-local pointer position into the main window's
// client space (where CalcUI hit-tests), using the rect its window actually had
// when the event was generated (applied_*, not the queued rect).
@(private = "file")
win_event_pos :: proc(popup: ^Window_Popup, x, y: f32) -> (gx, gy: f32) {
	if popup == nil do return x, y
	return popup.applied_x + x, popup.applied_y + y
}

// win_game_mouse_withheld is true when UI pointer capture withholds game mouse
// input. Relative mouse mode is an explicit game capture (camera look), so it
// keeps receiving motion even when a control sits under the locked pointer.
@(private = "file")
win_game_mouse_withheld :: proc(st: ^Window_State) -> bool {
	if st == nil || !st.ui_capture_pointer do return false
	window := cast(^sdl.Window)st.window
	if window != nil && sdl.GetWindowRelativeMouseMode(window) do return false
	return true
}

// win_focus_is_ours is true while the keyboard focus is on the editor or one of
// its popups. Focus leaving both (alt-tab, another application) must end a
// pointer drag even if the matching button-up never arrives.
@(private = "file")
win_focus_is_ours :: proc(st: ^Window_State) -> bool {
	if st == nil do return false
	focus := sdl.GetKeyboardFocus()
	if focus == nil do return false
	id := u64(sdl.GetWindowID(focus))
	if id == st.window_id do return true
	return win_popup_from_window_id(st, id) != nil
}

@(private)
GPU_UI_INPUT_SERVICE: CoreUI.UI_Input_Source_ABI

@(private = "file")
register_ui_input_service :: proc(ctx: ^Core.Lib_Context) {
	api_raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_COMPONENT_REGISTRATION,
		Core.COMPONENT_REGISTRATION_API_VERSION,
	)
	if api_raw == nil {
		log.warn("[BF_GPU] component_registration unavailable; UI input source not registered")
		return
	}
	api := cast(^Core.Component_Registration_API)api_raw

	GPU_UI_INPUT_SERVICE = CoreUI.UI_Input_Source_ABI {
		instance      = cast(rawptr)&WINDOW_STATE_VALUE,
		destroy       = nil,
		poll_event    = gpu_ui_input_poll_event,
		set_capture   = gpu_ui_input_set_capture,
		display_scale = gpu_ui_input_display_scale,
		window_size   = gpu_ui_input_window_size,
		set_cursor    = gpu_ui_input_set_cursor,
		get_clipboard = gpu_ui_input_get_clipboard,
		set_clipboard = gpu_ui_input_set_clipboard,
		window_handle = gpu_ui_input_window_handle,
		window_id     = gpu_ui_input_window_id,
		set_text_input_area = gpu_ui_input_set_text_input_area,
		open_url      = gpu_ui_input_open_url,
		window_create   = gpu_ui_input_window_create,
		window_destroy  = gpu_ui_input_window_destroy,
		window_set_rect = gpu_ui_input_window_set_rect,
		window_id_of    = gpu_ui_input_window_id_of,
		window_pixel_density = gpu_ui_input_window_pixel_density,
		api_version   = CoreUI.UI_INPUT_SOURCE_SERVICE_VERSION,
	}
	if !api.add_service(ctx, Core.Service_Registration {
		name     = CoreUI.UI_INPUT_SOURCE_SERVICE_NAME,
		instance = cast(rawptr)&GPU_UI_INPUT_SERVICE,
		destroy  = nil,
	}) {
		log.warn("[BF_GPU] failed to register UI input source service")
	}
}

@(private = "file")
win_drain_sdl_events :: proc() {
	st := &WINDOW_STATE_VALUE
	if !st.initialized do return

	ev: sdl.Event
	for sdl.PollEvent(&ev) {
		#partial switch ev.type {
		case .QUIT:
			// Close button or OS shutdown: latch the engine flag and forward a
			// .Quit so BF_Input can latch its own.
			if st.engine_state != nil {
				st.engine_state.quit_requested = true
			}
			win_input_enqueue(INPUT.Raw_Input_Event{kind = .Quit})
			win_ui_event_enqueue(CoreUI.UI_Input_Event{kind = .Quit, window_id = st.window_id})
			log.info("[BF_GPU] SDL_EVENT_QUIT -> engine_state.quit_requested = true")
		case .WINDOW_RESIZED, .WINDOW_MAXIMIZED, .WINDOW_RESTORED,
		     .WINDOW_ENTER_FULLSCREEN, .WINDOW_LEAVE_FULLSCREEN,
		     .WINDOW_PIXEL_SIZE_CHANGED, .WINDOW_DISPLAY_SCALE_CHANGED:
			popup, _ := win_source_window(st, ev.window.windowID)
			if popup != nil {
				// A float's size follows CalcUI's float rect, so never resize the
				// main swapchain; a display-scale change does need its swapchain
				// rescaled, so mark the target dirty and repack at the new density.
				gpu_ui_target_mark_dirty(cast(rawptr)popup)
				if ev.type == .WINDOW_DISPLAY_SCALE_CHANGED {
					win_ui_event_enqueue(CoreUI.UI_Input_Event {
						kind      = .Exposed,
						window_id = popup.window_id,
					})
				}
				break
			}
			// Main-window size is sampled once after the whole queue drains, so
			// every resize signal in this frame publishes one consistent size.
			break
		case .WINDOW_FOCUS_LOST:
			popup, window_id := win_source_window(st, ev.window.windowID)
			// Focus moving between our own windows is not a drag end; only focus
			// that left all of them releases a capture.
			if win_focus_is_ours(st) do break
			st.game_mouse_buttons = 0
			_ = sdl.CaptureMouse(false)
			if popup != nil && popup.window != nil {
				_ = sdl.SetWindowMouseGrab(popup.window, false)
			} else if st.window != nil {
				_ = sdl.SetWindowRelativeMouseMode(cast(^sdl.Window)st.window, false)
			}
			win_ui_event_enqueue(CoreUI.UI_Input_Event{kind = .Focus_Lost, window_id = window_id})
			if popup == nil {
				win_input_enqueue(INPUT.Raw_Input_Event{kind = .Window_Focus_Lost})
			}
		case .WINDOW_FOCUS_GAINED:
			popup, _ := win_source_window(st, ev.window.windowID)
			if popup == nil {
				win_input_enqueue(INPUT.Raw_Input_Event{kind = .Window_Focus_Gained})
			}
		case .WINDOW_MOUSE_LEAVE:
			_, window_id := win_source_window(st, ev.window.windowID)
			win_ui_event_enqueue(CoreUI.UI_Input_Event{kind = .Mouse_Leave, window_id = window_id})
		case .WINDOW_EXPOSED:
			popup, window_id := win_source_window(st, ev.window.windowID)
			if popup != nil do gpu_ui_target_mark_dirty(cast(rawptr)popup)
			win_ui_event_enqueue(CoreUI.UI_Input_Event{kind = .Exposed, window_id = window_id})
		case .KEY_DOWN, .KEY_UP:
			kind := INPUT.Raw_Input_Event_Kind.Key_Up
			if ev.key.down do kind = .Key_Down

			popup, window_id := win_source_window(st, ev.key.windowID)
			ui_mods: u32
			if .LSHIFT in ev.key.mod || .RSHIFT in ev.key.mod do ui_mods |= 1
			if .LCTRL  in ev.key.mod || .RCTRL  in ev.key.mod do ui_mods |= 2
			if .LALT   in ev.key.mod || .RALT   in ev.key.mod do ui_mods |= 4
			ui_kind: CoreUI.UI_Input_Event_Kind = ev.key.down ? .Key_Down : .Key_Up
			// Repeats go to the UI (text editing needs them) but not to BF_Input,
			// which latches key levels.
			win_ui_event_enqueue(CoreUI.UI_Input_Event {
				kind      = ui_kind,
				key       = u32(ev.key.scancode),
				mods      = ui_mods,
				repeat    = ev.key.repeat,
				window_id = window_id,
			})
			// Always forward releases (even when the UI captured the keyboard
			// after the press) so a latched game key cannot stick.
			if popup == nil && !ev.key.repeat && (!st.ui_capture_keyboard || !ev.key.down) {
				win_input_enqueue(INPUT.Raw_Input_Event {
					kind    = kind,
					binding = INPUT.Raw_Input_Binding {
						source = .Keyboard_Key,
						id     = u32(ev.key.scancode),
					},
					value     = INPUT.Input_Action_Value{bool_value = ev.key.down},
					timestamp = f64(ev.key.timestamp),
				})
			}
		case .MOUSE_MOTION:
			popup, window_id := win_source_window(st, ev.motion.windowID)
			gx, gy := win_event_pos(popup, ev.motion.x, ev.motion.y)
			win_ui_event_enqueue(CoreUI.UI_Input_Event {
				kind      = .Mouse_Move,
				x         = ev.motion.x,
				y         = ev.motion.y,
				global_x  = gx,
				global_y  = gy,
				window_id = window_id,
			})
			// Relative motion feeds the editor camera; popup motion is UI-only.
			if popup == nil && !win_game_mouse_withheld(st) {
				win_input_enqueue(INPUT.Raw_Input_Event {
					kind      = .Mouse_Motion,
					binding   = INPUT.Raw_Input_Binding{source = .Mouse_Delta, id = 0},
					value     = INPUT.Input_Action_Value{vec2_value = {ev.motion.xrel, ev.motion.yrel}},
					timestamp = f64(ev.motion.timestamp),
					pointer   = {ev.motion.x, ev.motion.y},
				})
			}
		case .MOUSE_BUTTON_DOWN, .MOUSE_BUTTON_UP:
			// Capture while a button is held so a drag leaving the window still
			// receives motion and the button up.
			_ = sdl.CaptureMouse(ev.button.down)
			button := u32(ev.button.button)
			if button > 0 do button -= 1 // SDL buttons start at 1
			popup, window_id := win_source_window(st, ev.button.windowID)
			gx, gy := win_event_pos(popup, ev.button.x, ev.button.y)
			win_ui_event_enqueue(CoreUI.UI_Input_Event {
				kind      = ev.button.down ? .Mouse_Down : .Mouse_Up,
				x         = ev.button.x,
				y         = ev.button.y,
				global_x  = gx,
				global_y  = gy,
				button    = button,
				clicks    = i32(ev.button.clicks),
				window_id = window_id,
			})
			// A press on a pointer-handling control stays with the UI. A release
			// still goes through when its down reached the game, so a drag that
			// crossed into the UI cannot leave a button latched.
			if popup == nil {
				if button < 32 {
					bit := u32(1) << button
					if ev.button.down {
						if !win_game_mouse_withheld(st) {
							st.game_mouse_buttons |= bit
							win_input_enqueue(INPUT.Raw_Input_Event {
								kind    = .Mouse_Button_Down,
								binding = INPUT.Raw_Input_Binding{source = .Mouse_Button, id = button},
								value   = INPUT.Input_Action_Value{bool_value = true},
								timestamp = f64(ev.button.timestamp),
								pointer = {ev.button.x, ev.button.y},
							})
						}
					} else if (st.game_mouse_buttons & bit) != 0 {
						st.game_mouse_buttons &~= bit
						win_input_enqueue(INPUT.Raw_Input_Event {
							kind    = .Mouse_Button_Up,
							binding = INPUT.Raw_Input_Binding{source = .Mouse_Button, id = button},
							value   = INPUT.Input_Action_Value{bool_value = false},
							timestamp = f64(ev.button.timestamp),
							pointer = {ev.button.x, ev.button.y},
						})
					}
				} else if !ev.button.down && !win_game_mouse_withheld(st) {
					win_input_enqueue(INPUT.Raw_Input_Event {
						kind    = .Mouse_Button_Up,
						binding = INPUT.Raw_Input_Binding{source = .Mouse_Button, id = button},
						value   = INPUT.Input_Action_Value{bool_value = false},
						timestamp = f64(ev.button.timestamp),
					})
				}
			}
		case .MOUSE_WHEEL:
			popup, window_id := win_source_window(st, ev.wheel.windowID)
			gx, gy := win_event_pos(popup, ev.wheel.mouse_x, ev.wheel.mouse_y)
			win_ui_event_enqueue(CoreUI.UI_Input_Event {
				kind      = .Wheel,
				x         = ev.wheel.mouse_x,
				y         = ev.wheel.mouse_y,
				global_x  = gx,
				global_y  = gy,
				wheel     = ev.wheel.y,
				window_id = window_id,
			})
			if popup == nil && !win_game_mouse_withheld(st) {
				if ev.wheel.y != 0 {
					win_input_enqueue(INPUT.Raw_Input_Event {
						kind      = .Mouse_Wheel,
						binding   = INPUT.Raw_Input_Binding{source = .Mouse_Wheel, id = 0},
						value     = INPUT.Input_Action_Value{float_value = ev.wheel.y},
						timestamp = f64(ev.wheel.timestamp),
						pointer   = {ev.wheel.mouse_x, ev.wheel.mouse_y},
					})
				}
				if ev.wheel.x != 0 {
					win_input_enqueue(INPUT.Raw_Input_Event {
						kind      = .Mouse_Wheel,
						binding   = INPUT.Raw_Input_Binding{source = .Mouse_Wheel, id = 1},
						value     = INPUT.Input_Action_Value{float_value = ev.wheel.x},
						timestamp = f64(ev.wheel.timestamp),
					})
				}
			}
		case .TEXT_INPUT:
			if ev.text.text == nil do continue
			_, window_id := win_source_window(st, ev.text.windowID)
			text := string(ev.text.text)
			n := min(len(text), CoreUI.UI_INPUT_TEXT_MAX)
			e := CoreUI.UI_Input_Event {
				kind      = .Text_Input,
				text_len  = u32(n),
				window_id = window_id,
			}
			copy(e.text[:n], text[:n])
			win_ui_event_enqueue(e)
		case .TEXT_EDITING:
			if ev.edit.text == nil do continue
			_, window_id := win_source_window(st, ev.edit.windowID)
			text := string(ev.edit.text)
			n := min(len(text), CoreUI.UI_INPUT_TEXT_MAX)
			e := CoreUI.UI_Input_Event {
				kind        = .Ime_Editing,
				text_len    = u32(n),
				ime_start   = i32(ev.edit.start),
				ime_length  = i32(ev.edit.length),
				window_id   = window_id,
			}
			copy(e.text[:n], text[:n])
			win_ui_event_enqueue(e)
		}
	}
	win_refresh_frame_size(st)
}

@(private = "file")
sdl3_input_poll_event :: proc(backend: ^INPUT.Input_Backend, out: ^INPUT.Raw_Input_Event) -> bool {
	_ = backend
	if out == nil do return false

	// The platform pump normally drained SDL at the top of the frame; fall back
	// to draining here when no pump is registered.
	if !WINDOW_STATE_VALUE.events_drained {
		win_drain_sdl_events()
	}
	return win_input_pop(out)
}

@(private = "file")
sdl3_input_query :: proc(backend: ^INPUT.Input_Backend, binding: INPUT.Raw_Input_Binding) -> INPUT.Input_Action_Value {
	_ = backend
	// Stub: query SDL_GetKeyboardState / SDL_GetGamepadAxis etc.
	// and translate to Input_Action_Value.
	_ = binding
	return INPUT.Input_Action_Value{}
}

@(private = "file")
sdl3_input_set_relative_mouse :: proc(backend: ^INPUT.Input_Backend, enabled: bool) -> bool {
	_ = backend
	st := &WINDOW_STATE_VALUE
	if st.window == nil do return false
	window := cast(^sdl.Window)st.window
	if !sdl.SetWindowRelativeMouseMode(window, enabled) do return false
	if enabled {
		_ = sdl.CaptureMouse(true)
		_ = sdl.HideCursor()
	} else {
		_ = sdl.CaptureMouse(false)
		_ = sdl.ShowCursor()
	}
	return true
}

@(private = "file")
sdl3_input_relative_mouse :: proc(backend: ^INPUT.Input_Backend) -> bool {
	_ = backend
	st := &WINDOW_STATE_VALUE
	if st.window == nil do return false
	return sdl.GetWindowRelativeMouseMode(cast(^sdl.Window)st.window)
}

@(private = "file")
sdl3_input_connected :: proc(backend: ^INPUT.Input_Backend, binding: INPUT.Raw_Input_Binding) -> bool {
	_ = backend
	// Stub: SDL_GamepadConnected for gamepad sources; true for keyboard/mouse.
	_ = binding
	return true
}

@(private = "file")
sdl3_input_shutdown :: proc(backend: ^INPUT.Input_Backend) {
	_ = backend
	// window_destroy owns the QuitSubSystem call so the subsystems outlive the
	// input backend; SDL3 makes a redundant QuitSubSystem a no-op anyway.
}

//* Internal: lib-context plumbing (mirror of Renderer.odin's pattern).

@(private = "file")
WINDOW_LIB_CTX: struct {
	service_reg: ^Core.Service_Registry,
	ctx:         ^Core.Lib_Context,
}

window_set_lib_context :: proc(reg: ^Core.Service_Registry, ctx: ^Core.Lib_Context) {
	WINDOW_LIB_CTX.service_reg = reg
	WINDOW_LIB_CTX.ctx = ctx
	WINDOW_STATE_VALUE.lib_ctx = ctx
}

@(private = "file")
register_input_backend_service :: proc(ctx: ^Core.Lib_Context, backend: ^INPUT.Input_Backend) {
	api_raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_COMPONENT_REGISTRATION,
		Core.COMPONENT_REGISTRATION_API_VERSION,
	)
	if api_raw == nil {
		log.warn("[BF_GPU] component_registration unavailable; Input_Backend service not registered")
		return
	}
	api := cast(^Core.Component_Registration_API)api_raw

	sreg := Core.Service_Registration {
		name     = INPUT.INPUT_BACKEND_SERVICE_NAME,
		instance = cast(rawptr)backend,
		destroy  = nil, // owned by WINDOW_STATE
	}
	if !api.add_service(ctx, sreg) {
		log.warn("[BF_GPU] failed to register Input_Backend service")
	}
}

vulkan_create_surface :: proc() -> bool {
	window := window_get_handle()
	if window.handle == nil {
		log.error("[BF_GPU] window handle is null")
		return false
	}

	sdl_window := cast(^sdl.Window)window.handle
	if !sdl.Vulkan_CreateSurface(sdl_window, BF_GPU_STATE.vulkan.instance, nil, &BF_GPU_STATE.vulkan.surface) {
		log.errorf("[BF_GPU/Vulkan] SDL_Vulkan_CreateSurface failed: %s", sdl.GetError())
		return false
	}
	window_set_surface(cast(u64)BF_GPU_STATE.vulkan.surface)
	return true
}

window_vulkan_instance_extensions :: proc() -> []cstring {
	count: u32
	names := sdl.Vulkan_GetInstanceExtensions(&count)
	if names == nil || count == 0 {
		log.error("[BF_GPU/Vulkan] SDL returned no Vulkan instance extensions")
		return nil
	}
	result := make([]cstring, count)
	for i in 0..<count {result[i] = names[i]}
	return result
}