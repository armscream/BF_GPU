// BF_GPU/File_Dialog.odin
//
// Native file dialogs. SDL requires ShowOpen/SaveFileDialog on the main
// thread and keeps the filter strings alive until the callback runs, so
// requests are queued from workers and started by the platform pump here.
//
// Everything lives in fixed storage on Window_State: no request, result or
// filter allocates, so a stable userdata pointer outlives the dialog.
package BF_GPU

import "base:runtime"
import "core:c"
import "core:log"
import "core:sync"
import sdl "vendor:sdl3"
import "../../Core"

import CoreEditor "../../Core/Editor"
FILE_DIALOG_QUEUE_CAP    :: 4
FILE_DIALOG_RESULT_CAP   :: 8
FILE_DIALOG_MAX_FILTERS  :: 8
FILE_DIALOG_NAME_CAP     :: 64
FILE_DIALOG_PATTERN_CAP  :: 128
FILE_DIALOG_LOCATION_CAP :: 512

// GPU_File_Dialog_Slot is one queued / running dialog. The filter strings and
// the SDL filter array are copied here because SDL reads them until the
// callback fires; `started` stays true until then so only one dialog runs.
GPU_File_Dialog_Slot :: struct {
	in_use:     bool,
	started:    bool,
	kind:       CoreEditor.File_Dialog_Kind,
	completion: u64,
	filter_count:    int,
	filter_names:    [FILE_DIALOG_MAX_FILTERS][FILE_DIALOG_NAME_CAP]u8,
	filter_patterns: [FILE_DIALOG_MAX_FILTERS][FILE_DIALOG_PATTERN_CAP]u8,
	sdl_filters:     [FILE_DIALOG_MAX_FILTERS]sdl.DialogFileFilter,
	default_location: [FILE_DIALOG_LOCATION_CAP]u8,
	allow_multiple:   bool,
}

// File_Dialog_State is owned by Window_State. The lock covers the queue and
// the completion ring: requests and polls come from DAG workers, the pump and
// the SDL callback run on the main thread.
File_Dialog_State :: struct {
	lock:    sync.Mutex,
	slots:   [FILE_DIALOG_QUEUE_CAP]GPU_File_Dialog_Slot,
	results: [FILE_DIALOG_RESULT_CAP]CoreEditor.File_Dialog_Result,
	result_read:  int,
	result_write: int,
	result_count: int,
}

@(private)
GPU_FILE_DIALOG_SERVICE: CoreEditor.File_Dialog_Service_ABI

@(private)
register_file_dialog_service :: proc(ctx: ^Core.Lib_Context) {
	api_raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_COMPONENT_REGISTRATION,
		Core.COMPONENT_REGISTRATION_API_VERSION,
	)
	if api_raw == nil {
		log.warn("[BF_GPU] component_registration unavailable; file dialog service not registered")
		return
	}
	api := cast(^Core.Component_Registration_API)api_raw

	GPU_FILE_DIALOG_SERVICE = CoreEditor.File_Dialog_Service_ABI {
		instance    = cast(rawptr)&WINDOW_STATE_VALUE.file_dialogs,
		destroy     = nil,
		request     = file_dialog_request,
		poll        = file_dialog_poll,
		api_version = CoreEditor.FILE_DIALOG_SERVICE_VERSION,
	}
	if !api.add_service(ctx, Core.Service_Registration {
		name     = CoreEditor.FILE_DIALOG_SERVICE_NAME,
		instance = cast(rawptr)&GPU_FILE_DIALOG_SERVICE,
		destroy  = nil,
	}) {
		log.warn("[BF_GPU] failed to register the file dialog service")
	}
}

@(private)
file_dialog_copy :: proc(dst: []u8, src: cstring) {
	if src == nil || len(dst) == 0 do return
	s := string(src)
	copy(dst, s[:min(len(s), len(dst) - 1)])
}

@(private)
file_dialog_request :: proc(instance: rawptr, req: ^CoreEditor.File_Dialog_Request) -> bool {
	st := cast(^File_Dialog_State)instance
	if st == nil || req == nil do return false
	if !WINDOW_STATE_VALUE.initialized do return false
	if req.kind != .Open && req.kind != .Save do return false
	if req.filter_count > FILE_DIALOG_MAX_FILTERS do return false
	if req.filter_count > 0 && req.filters == nil do return false

	sync.mutex_lock(&st.lock)
	defer sync.mutex_unlock(&st.lock)

	slot: ^GPU_File_Dialog_Slot
	for &s in st.slots {
		if !s.in_use {
			slot = &s
			break
		}
	}
	if slot == nil do return false

	slot^ = {}
	slot.in_use     = true
	slot.kind       = req.kind
	slot.completion = req.completion
	slot.allow_multiple = req.allow_multiple
	slot.filter_count = int(req.filter_count)
	for i in 0 ..< slot.filter_count {
		file_dialog_copy(slot.filter_names[i][:], req.filters[i].name)
		file_dialog_copy(slot.filter_patterns[i][:], req.filters[i].pattern)
	}
	file_dialog_copy(slot.default_location[:], req.default_location)
	return true
}

// file_dialog_sync_pending starts the next queued dialog. Called once per
// frame from the platform pump, on the main thread, before the DAG runs.
@(private)
file_dialog_sync_pending :: proc() {
	st := &WINDOW_STATE_VALUE.file_dialogs
	if !WINDOW_STATE_VALUE.initialized do return

	sync.mutex_lock(&st.lock)
	slot: ^GPU_File_Dialog_Slot
	for &s in st.slots {
		if s.in_use && s.started {
			sync.mutex_unlock(&st.lock)
			return
		}
		if s.in_use && slot == nil do slot = &s
	}
	if slot == nil {
		sync.mutex_unlock(&st.lock)
		return
	}

	slot.started = true
	for i in 0 ..< slot.filter_count {
		slot.sdl_filters[i] = {
			name    = cstring(&slot.filter_names[i][0]),
			pattern = cstring(&slot.filter_patterns[i][0]),
		}
	}
	filters: [^]sdl.DialogFileFilter
	if slot.filter_count > 0 do filters = &slot.sdl_filters[0]
	nfilters := c.int(slot.filter_count)

	default_location: cstring
	if slot.default_location[0] != 0 do default_location = cstring(&slot.default_location[0])
	kind := slot.kind
	allow_multiple := slot.allow_multiple
	sync.mutex_unlock(&st.lock)

	switch kind {
	case .Open:
		sdl.ShowOpenFileDialog(
			file_dialog_callback,
			rawptr(slot),
			WINDOW_STATE_VALUE.window,
			filters,
			nfilters,
			default_location,
			allow_multiple,
		)
	case .Save:
		sdl.ShowSaveFileDialog(
			file_dialog_callback,
			rawptr(slot),
			WINDOW_STATE_VALUE.window,
			filters,
			nfilters,
			default_location,
		)
	}
}

@(private)
file_dialog_post_result :: proc(
	st: ^File_Dialog_State,
	completion: u64,
	filelist: [^]cstring,
) {
	if st.result_count == FILE_DIALOG_RESULT_CAP {
		st.result_read = (st.result_read + 1) % FILE_DIALOG_RESULT_CAP
		st.result_count -= 1
	}

	res := &st.results[st.result_write]
	res^ = {}
	res.completion = completion
	if filelist != nil {
		count := 0
		for count < CoreEditor.FILE_DIALOG_MAX_PATHS && filelist[count] != nil {
			s := string(filelist[count])
			if len(s) == 0 {
				break
			}
			n := min(len(s), CoreEditor.FILE_DIALOG_PATH_CAP - 1)
			copy(res.paths[count][:n], s)
			res.path_lengths[count] = u32(n)
			count += 1
		}
		res.path_count = u32(count)
	}
	st.result_write = (st.result_write + 1) % FILE_DIALOG_RESULT_CAP
	st.result_count += 1
}

// file_dialog_callback runs when a dialog closes. SDL may invoke it on a
// different thread than the pump, so the result ring is written under the
// lock; the slot is released only after the completion has been copied out.
@(private)
file_dialog_callback :: proc "c" (userdata: rawptr, filelist: [^]cstring, filter: c.int) {
	context = runtime.default_context()
	_ = filter
	slot := cast(^GPU_File_Dialog_Slot)userdata
	if slot == nil do return

	st := &WINDOW_STATE_VALUE.file_dialogs
	sync.mutex_lock(&st.lock)
	defer sync.mutex_unlock(&st.lock)

	file_dialog_post_result(st, slot.completion, filelist)

	slot.in_use  = false
	slot.started = false
}

@(private)
file_dialog_poll :: proc(instance: rawptr, out: ^CoreEditor.File_Dialog_Result) -> bool {
	st := cast(^File_Dialog_State)instance
	if st == nil || out == nil do return false

	sync.mutex_lock(&st.lock)
	defer sync.mutex_unlock(&st.lock)

	if st.result_count == 0 do return false
	out^ = st.results[st.result_read]
	st.result_read = (st.result_read + 1) % FILE_DIALOG_RESULT_CAP
	st.result_count -= 1
	return true
}
