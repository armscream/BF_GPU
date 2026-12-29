// BF_GPU/Aftermath.odin
//
// Optional Nsight Aftermath GPU crash-dump integration. Opt-in with
// BF_GPU_AFTERMATH=1 so normal and benchmark runs pay no diagnostics overhead.
//
// Vulkan crash capture is configured at device creation through
// VK_NV_device_diagnostics_config (plus VK_NV_device_diagnostic_checkpoints for
// automatic checkpoints and pass-name markers). The Aftermath DLL is loaded
// dynamically so the engine does not require the Nsight Graphics SDK to build or
// run; only dump collection needs it at runtime.

package BF_GPU

import "base:runtime"
import "core:dynlib"
import "core:fmt"
import "core:log"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:sync"
import "core:time"
import vk "vendor:vulkan"

@(private)
AFTERMATH_API_VERSION :: u32(0x21B) // GFSDK_Aftermath_Version_API (2.27)

@(private)
AFTERMATH_WATCHED_API_VULKAN :: u32(0x2)

@(private)
AFTERMATH_RESULT_SUCCESS :: u32(0x1)

// Defer shader debug-info callbacks until a crash dump actually references a
// shader; otherwise Aftermath invokes the callback for every compiled shader.
@(private)
AFTERMATH_CRASH_DUMP_FLAG_DEFER_SHADER_DEBUG_INFO :: u32(0x1)

@(private)
AFTERMATH_DESC_KEY_APPLICATION_NAME :: u32(0x1)

@(private)
AFTERMATH_DESC_KEY_APPLICATION_VERSION :: u32(0x2)

@(private)
AFTERMATH_DESC_KEY_USER_DEFINED :: u32(0x10000)

// Status values from GFSDK_Aftermath_CrashDump_Status.
@(private)
AFTERMATH_STATUS_COLLECTING :: u32(2)
@(private)
AFTERMATH_STATUS_COLLECTING_FAILED :: u32(3)
@(private)
AFTERMATH_STATUS_INVOKING_CALLBACK :: u32(4)
@(private)
AFTERMATH_STATUS_FINISHED :: u32(5)

@(private)
Aftermath_Shader_Debug_Info_Identifier :: struct {
	id: [2]u64,
}

@(private)
Aftermath_Gpu_Crash_Dump_Cb :: #type proc "c" (dump: rawptr, size: u32, user_data: rawptr)

@(private)
Aftermath_Shader_Debug_Info_Cb :: #type proc "c" (info: rawptr, size: u32, user_data: rawptr)

@(private)
Aftermath_Add_Description :: #type proc "c" (key: u32, value: cstring)

@(private)
Aftermath_Description_Cb :: #type proc "c" (add_value: Aftermath_Add_Description, user_data: rawptr)

@(private)
Aftermath_Resolve_Marker :: #type proc "c" (resolved_data: rawptr, resolved_size: u32)

@(private)
Aftermath_Resolve_Marker_Cb :: #type proc "c" (
	marker_data: rawptr,
	marker_size: u32,
	user_data:   rawptr,
	resolve:     Aftermath_Resolve_Marker,
)

@(private)
Aftermath_API :: struct {
	enable_gpu_crash_dumps:            proc "c" (
		version: u32,
		watched_apis: u32,
		flags: u32,
		gpu_crash_dump_cb: Aftermath_Gpu_Crash_Dump_Cb,
		shader_debug_info_cb: Aftermath_Shader_Debug_Info_Cb,
		description_cb: Aftermath_Description_Cb,
		resolve_marker_cb: Aftermath_Resolve_Marker_Cb,
		user_data: rawptr,
	) -> u32,
	disable_gpu_crash_dumps:           proc "c" () -> u32,
	get_crash_dump_status:             proc "c" (status: ^u32) -> u32,
	get_shader_debug_info_identifier:  proc "c" (
		version: u32,
		info: rawptr,
		info_size: u32,
		identifier: ^Aftermath_Shader_Debug_Info_Identifier,
	) -> u32,
}

@(private)
Aftermath_Marker :: struct {
	ptr:    rawptr,
	length: u32,
}

@(private)
AFTERMATH_MARKERS_CAP :: 128

@(private)
AFTERMATH_LIB:                     dynlib.Library
@(private)
AFTERMATH_API:                     Aftermath_API
@(private)
AFTERMATH_ACTIVE:                  bool
@(private)
AFTERMATH_DEVICE_DIAGNOSTICS:      bool
@(private)
AFTERMATH_CHECKPOINTS_ENABLED:     bool
@(private)
AFTERMATH_FILE_LOCK:               sync.Mutex
@(private)
AFTERMATH_MARKER_LOCK:             sync.Mutex
@(private)
AFTERMATH_DUMP_COUNTER:            u32
@(private)
AFTERMATH_DUMP_DIR_BUF:            [512]u8
@(private)
AFTERMATH_DUMP_DIR_LEN:            int
@(private)
AFTERMATH_MARKERS:                 [AFTERMATH_MARKERS_CAP]Aftermath_Marker
@(private)
AFTERMATH_MARKER_COUNT:            int

vulkan_aftermath_active :: proc() -> bool {
	return AFTERMATH_ACTIVE
}

vulkan_aftermath_checkpoints_enabled :: proc() -> bool {
	return AFTERMATH_ACTIVE && AFTERMATH_CHECKPOINTS_ENABLED
}

@(private)
aftermath_env_enabled :: proc(name: string) -> bool {
	value := os.get_env_alloc(name, context.temp_allocator)
	if len(value) == 0 do return false
	return !(value == "0" || value == "off" || value == "false" || value == "FALSE")
}

@(private)
aftermath_dump_dir_string :: proc() -> string {
	return string(AFTERMATH_DUMP_DIR_BUF[:AFTERMATH_DUMP_DIR_LEN])
}

@(private)
aftermath_set_dump_dir :: proc(dir: string) -> bool {
	if len(dir) == 0 || len(dir) >= len(AFTERMATH_DUMP_DIR_BUF) do return false
	copy(AFTERMATH_DUMP_DIR_BUF[:], transmute([]u8)dir)
	AFTERMATH_DUMP_DIR_LEN = len(dir)
	return true
}

@(private)
aftermath_load_dll_path :: proc() -> (path: string, ok: bool) {
	if override := os.get_env_alloc("BF_GPU_AFTERMATH_DLL", context.temp_allocator); len(override) > 0 {
		return override, true
	}

	if exe_dir, exe_err := os.get_executable_directory(context.temp_allocator); exe_err == nil {
		if candidate, join_err := filepath.join(
			{exe_dir, "GFSDK_Aftermath_Lib.x64.dll"},
			context.temp_allocator,
		); join_err == nil && os.exists(candidate) {
			return candidate, true
		}
	}

	program_files := os.get_env_alloc("ProgramFiles", context.temp_allocator)
	if len(program_files) == 0 do program_files = "C:/Program Files"

	patterns := [3]string {
		"%s/NVIDIA Corporation/Nsight Graphics */target/windows-desktop-nomad-x64/GFSDK_Aftermath_Lib.x64.dll",
		"%s/NVIDIA Corporation/Nsight Graphics */host/windows-desktop-nomad-x64/GFSDK_Aftermath_Lib.x64.dll",
		"%s/NVIDIA Corporation/Nsight Graphics */SDKs/NsightAftermathSDK/*/lib/x64/GFSDK_Aftermath_Lib.x64.dll",
	}
	for pattern in patterns {
		expanded := fmt.aprintf(pattern, program_files, allocator = context.temp_allocator)
		matches, glob_err := os.glob(expanded, context.temp_allocator)
		if glob_err == nil && len(matches) > 0 {
			slice.sort(matches)
			return matches[len(matches) - 1], true
		}
	}
	// Last resort: let the dynamic loader search PATH.
	return "GFSDK_Aftermath_Lib.x64.dll", true
}

@(private)
aftermath_load_symbol :: proc(lib: dynlib.Library, symbol: string, dst: rawptr) -> bool {
	address, found := dynlib.symbol_address(lib, symbol)
	if !found || address == nil do return false
	(^rawptr)(dst)^ = address
	return true
}

@(private)
aftermath_load_api :: proc(lib: dynlib.Library) -> bool {
	AFTERMATH_API = {}
	ok := true
	ok = aftermath_load_symbol(lib, "GFSDK_Aftermath_EnableGpuCrashDumps", &AFTERMATH_API.enable_gpu_crash_dumps) && ok
	ok = aftermath_load_symbol(lib, "GFSDK_Aftermath_DisableGpuCrashDumps", &AFTERMATH_API.disable_gpu_crash_dumps) && ok
	ok = aftermath_load_symbol(lib, "GFSDK_Aftermath_GetCrashDumpStatus", &AFTERMATH_API.get_crash_dump_status) && ok
	ok = aftermath_load_symbol(
		lib,
		"GFSDK_Aftermath_GetShaderDebugInfoIdentifier",
		&AFTERMATH_API.get_shader_debug_info_identifier,
	) && ok
	return ok
}

@(private)
aftermath_register_marker :: proc(label: cstring) -> bool {
	if label == nil do return false
	token := rawptr(label)
	sync.mutex_lock(&AFTERMATH_MARKER_LOCK)
	defer sync.mutex_unlock(&AFTERMATH_MARKER_LOCK)
	for i in 0 ..< AFTERMATH_MARKER_COUNT {
		if AFTERMATH_MARKERS[i].ptr == token do return true
	}
	if AFTERMATH_MARKER_COUNT >= len(AFTERMATH_MARKERS) do return false
	bytes := cast([^]u8)token
	length := 0
	for length < 128 && bytes[length] != 0 do length += 1
	AFTERMATH_MARKERS[AFTERMATH_MARKER_COUNT] = Aftermath_Marker{ptr = token, length = u32(length)}
	AFTERMATH_MARKER_COUNT += 1
	return true
}

// aftermath_note_checkpoint registers a pass-name marker and records a Vulkan
// Aftermath checkpoint for it. No-op unless the device has checkpoint capture.
vulkan_aftermath_checkpoint :: proc(command_buffer: vk.CommandBuffer, label: cstring) {
	if !vulkan_aftermath_checkpoints_enabled() || label == nil do return
	if cast(rawptr)vk.CmdSetCheckpointNV == nil do return
	_ = aftermath_register_marker(label)
	vk.CmdSetCheckpointNV(command_buffer, rawptr(label))
}

@(private)
aftermath_gpu_crash_dump_cb :: proc "c" (pGpuCrashDump: rawptr, gpuCrashDumpSize: u32, pUserData: rawptr) {
	context = runtime.default_context()
	_ = pUserData
	if pGpuCrashDump == nil || gpuCrashDumpSize == 0 do return
	if AFTERMATH_DUMP_DIR_LEN == 0 do return

	sync.mutex_lock(&AFTERMATH_FILE_LOCK)
	defer sync.mutex_unlock(&AFTERMATH_FILE_LOCK)

	AFTERMATH_DUMP_COUNTER += 1
	path_buf: [768]u8
	pid := os.get_pid()
	path := fmt.bprintf(
		path_buf[:],
		"%s/bf_crash_%d_%d.nv-gpudmp",
		aftermath_dump_dir_string(),
		pid,
		AFTERMATH_DUMP_COUNTER,
	)
	bytes := ([^]u8)(pGpuCrashDump)[:int(gpuCrashDumpSize)]
	_ = os.write_entire_file(path, bytes)
	fmt.printfln("[BF_GPU/Aftermath] Wrote GPU crash dump: %s", path)
}

@(private)
aftermath_shader_debug_info_cb :: proc "c" (pShaderDebugInfo: rawptr, shaderDebugInfoSize: u32, pUserData: rawptr) {
	context = runtime.default_context()
	_ = pUserData
	if pShaderDebugInfo == nil || shaderDebugInfoSize == 0 do return
	if AFTERMATH_DUMP_DIR_LEN == 0 do return
	if AFTERMATH_API.get_shader_debug_info_identifier == nil do return

	identifier: Aftermath_Shader_Debug_Info_Identifier
	if AFTERMATH_API.get_shader_debug_info_identifier(
		AFTERMATH_API_VERSION,
		pShaderDebugInfo,
		shaderDebugInfoSize,
		&identifier,
	) != AFTERMATH_RESULT_SUCCESS {
		return
	}

	sync.mutex_lock(&AFTERMATH_FILE_LOCK)
	defer sync.mutex_unlock(&AFTERMATH_FILE_LOCK)

	path_buf: [768]u8
	path := fmt.bprintf(
		path_buf[:],
		"%s/shader-%016x-%016x.nvdbg",
		aftermath_dump_dir_string(),
		identifier.id[0],
		identifier.id[1],
	)
	bytes := ([^]u8)(pShaderDebugInfo)[:int(shaderDebugInfoSize)]
	_ = os.write_entire_file(path, bytes)
}

@(private)
aftermath_description_cb :: proc "c" (add_value: Aftermath_Add_Description, pUserData: rawptr) {
	_ = pUserData
	if add_value == nil do return
	add_value(AFTERMATH_DESC_KEY_APPLICATION_NAME, "Bifrost Engine")
	add_value(AFTERMATH_DESC_KEY_APPLICATION_VERSION, "1.0")
	add_value(AFTERMATH_DESC_KEY_USER_DEFINED, "Bifrost Engine GPU crash dump")
}

@(private)
aftermath_resolve_marker_cb :: proc "c" (
	pMarkerData: rawptr,
	markerDataSize: u32,
	pUserData: rawptr,
	resolveMarker: Aftermath_Resolve_Marker,
) {
	_ = markerDataSize
	_ = pUserData
	if pMarkerData == nil || resolveMarker == nil do return

	resolved_ptr: rawptr
	resolved_len: u32
	// Only resolve tokens we registered as pass labels; unknown driver tokens
	// stay as-is instead of being dereferenced as strings.
	sync.mutex_lock(&AFTERMATH_MARKER_LOCK)
	for i in 0 ..< AFTERMATH_MARKER_COUNT {
		entry := AFTERMATH_MARKERS[i]
		if entry.ptr == pMarkerData {
			resolved_ptr = entry.ptr
			resolved_len = entry.length + 1
			break
		}
	}
	sync.mutex_unlock(&AFTERMATH_MARKER_LOCK)
	if resolved_ptr != nil {
		resolveMarker(resolved_ptr, resolved_len)
	}
}

// vulkan_aftermath_init is called before Vulkan instance/device creation so
// GFSDK_Aftermath_EnableGpuCrashDumps observes every device being created.
vulkan_aftermath_init :: proc() {
	if AFTERMATH_ACTIVE do return
	if !aftermath_env_enabled("BF_GPU_AFTERMATH") do return

	dir := os.get_env_alloc("BF_GPU_AFTERMATH_DUMP_DIR", context.temp_allocator)
	if len(dir) == 0 {
		exe_dir, exe_err := os.get_executable_directory(context.temp_allocator)
		if exe_err == nil {
			if joined, join_err := filepath.join(
				{exe_dir, "aftermath_dumps"},
				context.temp_allocator,
			); join_err == nil {
				dir = joined
			}
		}
	}
	if len(dir) == 0 do dir = "aftermath_dumps"
	if !aftermath_set_dump_dir(dir) {
		log.warn("[BF_GPU/Aftermath] dump directory path too long; Aftermath disabled")
		return
	}
	if mk_err := os.make_directory_all(aftermath_dump_dir_string()); mk_err != nil {
		log.warnf(
			"[BF_GPU/Aftermath] could not create dump directory %s: %v",
			aftermath_dump_dir_string(),
			mk_err,
		)
		return
	}

	dll_path, found := aftermath_load_dll_path()
	if !found {
		log.warn("[BF_GPU/Aftermath] GFSDK_Aftermath_Lib.x64.dll not found; Aftermath disabled")
		return
	}
	lib, loaded := dynlib.load_library(dll_path)
	if !loaded {
		log.warnf("[BF_GPU/Aftermath] could not load %s; Aftermath disabled", dll_path)
		return
	}
	if !aftermath_load_api(lib) {
		_ = dynlib.unload_library(lib)
		log.warnf("[BF_GPU/Aftermath] missing symbols in %s; Aftermath disabled", dll_path)
		return
	}
	AFTERMATH_LIB = lib

	result := AFTERMATH_API.enable_gpu_crash_dumps(
		AFTERMATH_API_VERSION,
		AFTERMATH_WATCHED_API_VULKAN,
		AFTERMATH_CRASH_DUMP_FLAG_DEFER_SHADER_DEBUG_INFO,
		aftermath_gpu_crash_dump_cb,
		aftermath_shader_debug_info_cb,
		aftermath_description_cb,
		aftermath_resolve_marker_cb,
		nil,
	)
	if result != AFTERMATH_RESULT_SUCCESS {
		_ = dynlib.unload_library(lib)
		AFTERMATH_LIB = nil
		AFTERMATH_API = {}
		log.warnf("[BF_GPU/Aftermath] EnableGpuCrashDumps failed (result=0x%X); Aftermath disabled", result)
		return
	}

	AFTERMATH_ACTIVE = true
	log.infof(
		"[BF_GPU/Aftermath] GPU crash dumps enabled (dll=%s, dir=%s)",
		dll_path,
		aftermath_dump_dir_string(),
	)
}

// vulkan_aftermath_on_device_created records whether the logical device
// actually received VK_NV_device_diagnostics_config/checkpoints.
vulkan_aftermath_on_device_created :: proc(diagnostics_enabled, checkpoints_enabled: bool) {
	AFTERMATH_DEVICE_DIAGNOSTICS = diagnostics_enabled
	AFTERMATH_CHECKPOINTS_ENABLED = diagnostics_enabled && checkpoints_enabled
	if !AFTERMATH_ACTIVE do return
	if diagnostics_enabled {
		log.infof(
			"[BF_GPU/Aftermath] Vulkan diagnostics config enabled (shader debug info, resource tracking, checkpoints=%v, error reporting)",
			AFTERMATH_CHECKPOINTS_ENABLED,
		)
	} else {
		log.warn("[BF_GPU/Aftermath] VK_NV_device_diagnostics_config unavailable; dump features limited")
	}
}

// vulkan_aftermath_wait_for_pending_dump gives the driver a short window to
// finish writing a crash dump before the device is destroyed on teardown or
// after a device-lost event.
vulkan_aftermath_wait_for_pending_dump :: proc() {
	if !AFTERMATH_ACTIVE || AFTERMATH_API.get_crash_dump_status == nil do return
	status: u32
	if AFTERMATH_API.get_crash_dump_status(&status) != AFTERMATH_RESULT_SUCCESS do return
	if status != AFTERMATH_STATUS_COLLECTING && status != AFTERMATH_STATUS_INVOKING_CALLBACK do return

	deadline := time.tick_now()
	for time.duration_seconds(time.tick_since(deadline)) < 3.0 {
		time.sleep(50 * time.Millisecond)
		if AFTERMATH_API.get_crash_dump_status(&status) != AFTERMATH_RESULT_SUCCESS do return
		if status == AFTERMATH_STATUS_FINISHED || status == AFTERMATH_STATUS_COLLECTING_FAILED {
			break
		}
	}
	log.infof("[BF_GPU/Aftermath] Crash dump wait finished (status=%d)", status)
}

vulkan_aftermath_shutdown :: proc() {
	if !AFTERMATH_ACTIVE && AFTERMATH_LIB == nil do return
	if AFTERMATH_ACTIVE && AFTERMATH_API.disable_gpu_crash_dumps != nil {
		_ = AFTERMATH_API.disable_gpu_crash_dumps()
	}
	if AFTERMATH_LIB != nil {
		_ = dynlib.unload_library(AFTERMATH_LIB)
	}
	AFTERMATH_LIB = nil
	AFTERMATH_API = {}
	AFTERMATH_ACTIVE = false
	AFTERMATH_DEVICE_DIAGNOSTICS = false
	AFTERMATH_CHECKPOINTS_ENABLED = false
	AFTERMATH_DUMP_DIR_LEN = 0
	AFTERMATH_MARKER_COUNT = 0
}
