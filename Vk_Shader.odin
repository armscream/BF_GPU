// BF_GPU/Vk_Shader.odin
//
// Shader compilation, SPIR-V caching, and VkShaderModule lifecycle. GLSL source
// is hashed, looked up in an in-memory cache, or compiled via glslangValidator.
// The on-disk SPIR-V cache lives under <project_root>/bin/shader_cache/, named by
// the FNV-1a hash of (canonical path + defines). A persisted VkPipelineCache in
// the same directory carries the driver-side pipeline blob between sessions.
// Extension shaders live outside the BF_GPU/Shaders root, so the resolver walks
// a known list of shader roots.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:mem"
import "core:os"
import "core:strings"
import vk "vendor:vulkan"

Shader_Stage :: enum u8 {
	Vertex,
	Fragment,
	Compute,
	Task,
	Mesh,
}

Shader_Stage_To_Extension_Map := [Shader_Stage]string {
	.Vertex   = "vert",
	.Fragment = "frag",
	.Compute  = "comp",
	.Task     = "task",
	.Mesh     = "mesh",
}

Shader_Handle :: distinct u64
SHADER_HANDLE_INVALID :: Shader_Handle(0)

Shader_Key :: struct {
	path_hash:   u64,
	define_hash: u64,
}

Vulkan_Shader :: struct {
	handle:    Shader_Handle,
	stage:     Shader_Stage,
	key:       Shader_Key,
	module:    vk.ShaderModule,
	canonical: string,
	defines:   string,
	refcount:  int,
}

Vulkan_Shader_Map :: map[Shader_Key]^Vulkan_Shader

@(private)
VULKAN_SHADER_MAP: Vulkan_Shader_Map

@(private)
VULKAN_SHADER_NEXT_ID: u64 = 1

@(private)
VULKAN_PIPELINE_CACHE: vk.PipelineCache

// Pipeline creation can run on several threads at once. Each worker creates its
// own cache (seeded from the persisted blob) so vkCreate*Pipelines never has to
// share an externally-synchronised cache object; the caches are merged back into
// VULKAN_PIPELINE_CACHE after the workers join. The TLS flag distinguishes
// "this thread owns a local cache" from "use the global cache", because a null
// VkPipelineCache is itself a valid cache handle.
@(private, thread_local)
VULKAN_PIPELINE_CACHE_TLS_SET: bool
@(private, thread_local)
VULKAN_PIPELINE_CACHE_TLS: vk.PipelineCache

@(private)
VULKAN_PIPELINE_CACHE_FILE: string = "bin/shader_cache/pipeline.cache"

// Lookup order for a caller-supplied non-absolute path. The BF_GPU root holds
// renderer-owned shaders; the extension root lets BF_GPU_Mesh hand its shaders
// over as relative paths.
@(private)
SHADER_ROOT_PATHS := []string {
	"Engine/src/Modules/BF_GPU/Shaders/",
	"Engine/src/Extensions/BF_GPU_Mesh/Shaders/",
}

// Lookup order for SPIR-V produced by `rune build`, joined with the executable
// directory at lookup time (not the process CWD).
@(private)
PRECOMPILED_ROOT_PATHS := []string {
	"shaders/Engine/src/Modules/BF_GPU/Shaders/",
	"shaders/Engine/src/Extensions/BF_GPU_Mesh/Shaders/",
}

// Manages the in-memory shader cache. The on-disk pipeline cache is created
// lazily on the first pipeline build and destroyed on shutdown after the device
// is idle.
vulkan_shader_cache_init :: proc() -> bool {
	if VULKAN_SHADER_MAP == nil {
		VULKAN_SHADER_MAP = make(Vulkan_Shader_Map, 32)
	}
	return true
}

vulkan_shader_cache_shutdown :: proc() {
	if VULKAN_SHADER_MAP == nil do return
	for _, entry in VULKAN_SHADER_MAP {
		if entry == nil do continue
		if entry.module != {} && VULKAN_STATE.device != nil {
			vk.DestroyShaderModule(VULKAN_STATE.device, entry.module, nil)
		}
		delete(entry.canonical)
		delete(entry.defines)
		free(entry)
	}
	clear(&VULKAN_SHADER_MAP)
	VULKAN_SHADER_NEXT_ID = 1
}

// Creates a fresh VkPipelineCache, seeding it with the persisted cache file
// from a previous run when present.
vulkan_pipeline_cache_init :: proc() -> bool {
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] pipeline_cache_init before device creation")
		return false
	}
	if VULKAN_PIPELINE_CACHE != {} do return true

	initial_data, initial_size := vulkan_load_pipeline_cache_file()

	create_info := vk.PipelineCacheCreateInfo {
		sType           = .PIPELINE_CACHE_CREATE_INFO,
		initialDataSize = initial_size,
		pInitialData    = raw_data(initial_data) if initial_size > 0 else nil,
		flags           = {},
	}

	result := vk.CreatePipelineCache(
		VULKAN_STATE.device,
		&create_info,
		nil,
		&VULKAN_PIPELINE_CACHE,
	)
	if initial_data != nil do delete(initial_data)

	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkCreatePipelineCache failed: %v", result)
		VULKAN_PIPELINE_CACHE = {}
		return false
	}
	return true
}

// Destroys the pipeline cache, serialising it to disk first when supported.
vulkan_pipeline_cache_shutdown :: proc() {
	if VULKAN_STATE.device == nil || VULKAN_PIPELINE_CACHE == {} do return

	data: []byte
	size: int = 0
	result := vk.GetPipelineCacheData(VULKAN_STATE.device, VULKAN_PIPELINE_CACHE, &size, nil)
	if result == .SUCCESS && size > 0 {
		data = make([]byte, size)
		result = vk.GetPipelineCacheData(VULKAN_STATE.device, VULKAN_PIPELINE_CACHE, &size, raw_data(data))
		if result != .SUCCESS {
			log.warnf("[BF_GPU/Vulkan] GetPipelineCacheData failed: %v", result)
			delete(data)
			data = nil
		}
	}
	if data != nil {
		vulkan_write_pipeline_cache_file(data)
		delete(data)
	}

	vk.DestroyPipelineCache(VULKAN_STATE.device, VULKAN_PIPELINE_CACHE, nil)
	VULKAN_PIPELINE_CACHE = {}
}

vulkan_pipeline_cache_get :: proc() -> vk.PipelineCache {
	if VULKAN_PIPELINE_CACHE_TLS_SET do return VULKAN_PIPELINE_CACHE_TLS
	return VULKAN_PIPELINE_CACHE
}

// vulkan_pipeline_cache_create_local builds a worker-private cache seeded from
// `initial_data` (the persisted blob). A null handle is valid: the worker then
// simply compiles without a cache instead of sharing the main one.
vulkan_pipeline_cache_create_local :: proc(initial_data: []byte) -> vk.PipelineCache {
	if VULKAN_STATE.device == nil do return {}

	create_info := vk.PipelineCacheCreateInfo {
		sType           = .PIPELINE_CACHE_CREATE_INFO,
		initialDataSize = len(initial_data),
		pInitialData    = raw_data(initial_data) if len(initial_data) > 0 else nil,
	}
	cache: vk.PipelineCache
	if vk.CreatePipelineCache(VULKAN_STATE.device, &create_info, nil, &cache) != .SUCCESS {
		return {}
	}
	return cache
}

// vulkan_pipeline_cache_merge_sources folds worker caches into the main cache
// and destroys them. Call after every worker has joined.
vulkan_pipeline_cache_merge_sources :: proc(sources: []vk.PipelineCache) {
	if VULKAN_STATE.device == nil do return

	live: [16]vk.PipelineCache
	count := 0
	for cache in sources {
		if cache == {} do continue
		if count >= len(live) do break
		live[count] = cache
		count += 1
	}
	if count > 0 && VULKAN_PIPELINE_CACHE != {} {
		_ = vk.MergePipelineCaches(VULKAN_STATE.device, VULKAN_PIPELINE_CACHE, u32(count), &live[0])
	}
	for i in 0 ..< count {
		vk.DestroyPipelineCache(VULKAN_STATE.device, live[i], nil)
	}
}

vulkan_load_pipeline_cache_file :: proc() -> ([]byte, int) {
	data, err := os.read_entire_file_from_path(VULKAN_PIPELINE_CACHE_FILE, context.allocator)
	if err != nil {
		return nil, 0
	}
	return data, len(data)
}

vulkan_write_pipeline_cache_file :: proc(data: []byte) {
	if len(data) == 0 do return

	dir := os.dir(VULKAN_PIPELINE_CACHE_FILE)
	if dir != "" && dir != "." && dir != "/" {
		os.make_directory_all(dir)
	}
	err := os.write_entire_file_from_bytes(VULKAN_PIPELINE_CACHE_FILE, data)
	if err != nil {
		log.warnf("[BF_GPU/Vulkan] failed to persist pipeline cache: %v", err)
	}
}


// Turns a renderer-supplied path into an absolute, canonical path the compiler
// can read. Absolute paths pass through. Relative paths are looked up under
// SHADER_ROOT_PATHS (CWD first, then next to the executable), then a matching
// pre-compiled .spv under PRECOMPILED_ROOT_PATHS is accepted so the runtime can
// run without the GLSL source present. The canonical key must stay stable
// across runs; returns ("", false) on miss.
vulkan_resolve_shader_path :: proc(requested: string) -> (string, bool) {
	if requested == "" do return "", false

	if os.is_absolute_path(requested) {
		canonical, err := filepath_to_canonical(requested)
		if err != nil {
			return "", false
		}
		return canonical, true
	}

	exe_dir, exe_err := os.get_executable_directory(context.temp_allocator)

	// Source lookup: CWD-relative first (in-repo dev), then executable-relative
	// (the normal run-from-Project case).
	for i in 0 ..< len(SHADER_ROOT_PATHS) {
		cwd_candidate, _ := os.join_path({SHADER_ROOT_PATHS[i], requested}, context.temp_allocator)
		if _, stat_err := os.stat(cwd_candidate, context.temp_allocator); stat_err == nil {
			canonical, err := filepath_to_canonical(cwd_candidate)
			if err != nil do continue
			return canonical, true
		}
		if exe_err != nil do continue
		exe_candidate, _ := os.join_path(
			{exe_dir, SHADER_ROOT_PATHS[i], requested},
			context.temp_allocator,
		)
		if _, stat_err := os.stat(exe_candidate, context.temp_allocator); stat_err == nil {
			canonical, err := filepath_to_canonical(exe_candidate)
			if err != nil do continue
			return canonical, true
		}
	}

	// No source matched; try the pre-compiled tree. Return the canonical *source*
	// path the runtime cache expects; vulkan_load_precompiled_spirv locates the
	// .spv and vulkan_read_shader_bytes checks the executable directory too.
	for i in 0 ..< len(PRECOMPILED_ROOT_PATHS) {
		if i >= len(SHADER_ROOT_PATHS) do break
		precompiled, _ := os.join_path(
			{PRECOMPILED_ROOT_PATHS[i], strings.concatenate({requested, ".spv"}, context.temp_allocator)},
			context.temp_allocator,
		)
		source_candidate, _ := os.join_path({SHADER_ROOT_PATHS[i], requested}, context.temp_allocator)
		if exe_err == nil {
			if _, stat_err := os.stat(precompiled, context.temp_allocator); stat_err != nil {
				exe_precompiled, _ := os.join_path({exe_dir, precompiled}, context.temp_allocator)
				if _, exe_stat_err := os.stat(exe_precompiled, context.temp_allocator); exe_stat_err == nil {
					// Keep the canonical source rooted at the exe so the
					// SHADER_ROOT_PATHS suffix match in
					// vulkan_load_precompiled_spirv still works.
					source_candidate, _ = os.join_path(
						{exe_dir, SHADER_ROOT_PATHS[i], requested},
						context.temp_allocator,
					)
				} else {
					continue
				}
			}
		} else if _, stat_err := os.stat(precompiled, context.temp_allocator); stat_err != nil {
			continue
		}
		canonical, err := filepath_to_canonical(source_candidate)
		if err != nil do continue
		return canonical, true
	}
	return "", false
}

// Returns the lowercase, normalised absolute path used as a stable hash input.
// Lowercasing matters because Windows file APIs treat casing as significant
// even though the filesystem is case-insensitive.
filepath_to_canonical :: proc(p: string) -> (string, os.Error) {
	abs, abs_err := filepath_absolute(p)
	if abs_err != nil {
		return "", abs_err
	}
	return strings.to_lower(abs, context.temp_allocator), nil
}

filepath_absolute :: proc(p: string) -> (string, os.Error) {
	if os.is_absolute_path(p) do return p, nil
	cwd, err := os.get_working_directory(context.temp_allocator)
	if err != nil {
		return "", err
	}
	joined, _ := os.join_path({cwd, p}, context.temp_allocator)
	return joined, nil
}

// Hashing.

// FNV-1a 64-bit; stable across processes.
@(private)
FNV1A_OFFSET: u64 : 0xcbf29ce484222325

@(private)
FNV1A_PRIME: u64 : 0x100000001b3

fnv1a_init :: proc() -> u64 {
	return FNV1A_OFFSET
}

fnv1a_string :: proc(s: string) -> u64 {
	h := fnv1a_init()
	for b in s {
		c: u64 = u64(b)
		h = (h ~ c) * FNV1A_PRIME
	}
	return h
}

// Builds the lookup key for a shader source: canonical path + preprocessor
// define string (hashed as-is).
shader_key :: proc(path, defines: string) -> Shader_Key {
	return Shader_Key {
		path_hash   = fnv1a_string(path),
		define_hash = defines == "" ? 0 : fnv1a_string(defines),
	}
}

// hash_combine_u64 lives in Vk_Pipeline.odin so the pipeline-key builder can
// fold several u64 fields together without duplication.

// Runs glslangValidator and returns the SPIR-V as little-endian 32-bit words,
// allocated with the caller's allocator. Errors are logged with path and stage.
vulkan_compile_glsl_to_spirv :: proc(
	path: string,
	stage: Shader_Stage,
	defines: string,
	allocator := context.allocator,
) -> (
	[]u32,
	bool,
) {
	if path == "" {
		log.error("[BF_GPU/Vulkan] shader compile: empty path")
		return nil, false
	}

	glslang := vulkan_locate_glslang()

	stage_ext := Shader_Stage_To_Extension_Map[stage]

	// Unique output filename keyed by (path, defines); the in-memory cache
	// prevents duplicate compilation regardless of a race on the file.
	key := shader_key(path, defines)
	cwd, cwd_err := os.get_working_directory(context.temp_allocator)
	if cwd_err != nil {
		log.errorf("[BF_GPU/Vulkan] shader compile: cannot resolve cwd: %v", cwd_err)
		return nil, false
	}
	output_dir, _ := os.join_path({cwd, "bin", "shader_cache"}, context.temp_allocator)
	os.make_directory_all(output_dir)

	output_filename := fmt.tprintf(
		"bf_shader_%s_%s.spv",
		u64_to_hex(key.path_hash),
		u64_to_hex(key.define_hash),
	)
	output_path, _ := os.join_path({output_dir, output_filename}, context.temp_allocator)

	args: [dynamic]string
	append(&args, glslang)
	append(&args, "--target-env", "spirv1.6")
	append(&args, "-V")
	append(&args, "-S", stage_ext)
	if defines != "" {
		define_arg := strings.concatenate({"-D", defines}, context.temp_allocator)
		append(&args, define_arg)
	}
	append(&args, "-o", output_path)
	append(&args, path)

	desc := os.Process_Desc {
		command = args[:],
	}

	state, _, stderr, exec_err := os.process_exec(desc, context.temp_allocator)
	if exec_err != nil {
		log.errorf("[BF_GPU/Vulkan] glslangValidator exec failed: %v", exec_err)
		return nil, false
	}

	// glslangValidator prints the shader filename to stderr on success, so the
	// exit code (not stderr being empty) decides whether the compile worked.
	if !state.exited || state.exit_code != 0 {
		log.errorf(
			"[BF_GPU/Vulkan] glslangValidator failed for %s (stage %s, defines %q, exit %d):\n%s",
			path,
			stage_ext,
			defines,
			state.exit_code,
			string(stderr),
		)
		return nil, false
	}

	spirv_bytes, file_err := os.read_entire_file_from_path(output_path, allocator)
	if file_err != nil {
		log.errorf("[BF_GPU/Vulkan] could not read SPIR-V from %s: %v", output_path, file_err)
		return nil, false
	}

	if len(spirv_bytes) == 0 || len(spirv_bytes) % 4 != 0 {
		log.errorf(
			"[BF_GPU/Vulkan] SPIR-V blob for %s is misaligned (%d bytes)",
			path,
			len(spirv_bytes),
		)
		delete(spirv_bytes)
		return nil, false
	}

	spirv := mem_byte_slice_to_u32(spirv_bytes)
	return spirv, true
}

// Resolves glslangValidator: $VK_SDK_PATH/Bin, $VULKAN_SDK/Bin, then PATH.
vulkan_locate_glslang :: proc() -> string {
	env_vk_sdk, found_vk := os.lookup_env_alloc("VK_SDK_PATH", context.temp_allocator)
	if found_vk && env_vk_sdk != "" {
		candidate, _ := os.join_path({env_vk_sdk, "Bin", "glslangValidator.exe"}, context.temp_allocator)
		if _, err := os.stat(candidate, context.temp_allocator); err == nil {
			return candidate
		}
	}
	env_vulkan_sdk, found_vk_sdk := os.lookup_env_alloc("VULKAN_SDK", context.temp_allocator)
	if found_vk_sdk && env_vulkan_sdk != "" {
		candidate, _ := os.join_path({env_vulkan_sdk, "Bin", "glslangValidator.exe"}, context.temp_allocator)
		if _, err := os.stat(candidate, context.temp_allocator); err == nil {
			return candidate
		}
	}
	// Fall back to PATH; glslangValidator.exe is the only common binary name.
	return "glslangValidator.exe"
}

mem_byte_slice_to_u32 :: proc(b: []byte) -> []u32 {
	if len(b) == 0 do return nil
	out := make([]u32, len(b) / 4)
	for i in 0 ..< len(out) {
		v: u32
		v |= u32(b[i * 4 + 0])
		v |= u32(b[i * 4 + 1]) << 8
		v |= u32(b[i * 4 + 2]) << 16
		v |= u32(b[i * 4 + 3]) << 24
		out[i] = v
	}
	return out
}

// Renders a u64 as 16 lowercase hex characters for temp-file naming.
u64_to_hex :: proc(v: u64) -> string {
	hex := "0123456789abcdef"
	out := make([]byte, 16)
	value := v
	for i in 0 ..< 16 {
		out[15 - i] = hex[value & 0xF]
		value = value >> 4
	}
	return string(out)
}

// SPIR-V -> VkShaderModule.

// Creates a VkShaderModule from a SPIR-V word slice; the caller frees the
// slice (the cache owns the module).
vulkan_load_spirv_module :: proc(spirv: []u32, stage: Shader_Stage) -> (vk.ShaderModule, bool) {
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] create_shader_module before device init")
		return {}, false
	}
	if len(spirv) == 0 {
		log.error("[BF_GPU/Vulkan] SPIR-V blob is empty")
		return {}, false
	}

	create_info := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(spirv) * size_of(u32),
		pCode    = raw_data(spirv),
	}
	module: vk.ShaderModule
	result := vk.CreateShaderModule(VULKAN_STATE.device, &create_info, nil, &module)
	if result != .SUCCESS {
		log.errorf(
			"[BF_GPU/Vulkan] CreateShaderModule failed for %s stage: %v",
			Shader_Stage_To_Extension_Map[stage],
			result,
		)
		return {}, false
	}
	return module, true
}

// Public GPU_Backend hook surface.

// Shared implementation of the GPU_Backend compile_shader hooks. Returns a
// refcounted heap Vulkan_Shader; vulkan_backend_destroy_shader_impl releases it.
@(private)
vulkan_compile_shader_common :: proc(path, stage, defines: cstring) -> rawptr {
	if path == nil || stage == nil do return nil
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] compile_shader before Vulkan device creation")
		return nil
	}

	stage_enum, stage_ok := vulkan_stage_from_cstring(stage)
	if !stage_ok {
		log.errorf("[BF_GPU/Vulkan] compile_shader: unknown stage %s", stage)
		return nil
	}

	canonical, path_ok := vulkan_resolve_shader_path(string(path))
	if !path_ok {
		log.errorf("[BF_GPU/Vulkan] compile_shader: cannot resolve %s", string(path))
		return nil
	}

	entry := vulkan_shader_get_or_create(canonical, string(defines) if defines != nil else "", stage_enum)
	if entry == nil do return nil
	return rawptr(entry)
}

vulkan_backend_compile_shader_impl :: proc(path, stage: cstring) -> rawptr {
	return vulkan_compile_shader_common(path, stage, nil)
}

// vulkan_backend_compile_shader_impl_defines is the variant that forwards a
// preprocessor define string. Used where a build-time flag (e.g. the debug-view
// block in Traditional.frag, present only in DEBUG) must select shader code.
// Pre-compiled SPIR-V is still preferred by path, so a shipped release .spv is
// unaffected; this only steers the from-source compile path.
vulkan_backend_compile_shader_impl_defines :: proc(path, stage, defines: cstring) -> rawptr {
	return vulkan_compile_shader_common(path, stage, defines)
}

// Defines-aware form used by BF_GPU_Mesh and other extensions for feature-gate
// preprocessor defines; wired directly into the pipeline-creation path.
vulkan_backend_compile_shader_with_defines_impl :: proc(
	path: cstring,
	stage: cstring,
	defines: cstring,
) -> rawptr {
	return vulkan_compile_shader_common(path, stage, defines)
}

// vulkan_backend_destroy_shader_impl is the GPU_Backend.destroy_shader
// implementation. Decrements the refcount; the entry + VkShaderModule
// are released only when the last pipeline drops its reference.
vulkan_backend_destroy_shader_impl :: proc(s: rawptr) {
	if s == nil do return
	entry := cast(^Vulkan_Shader)s
	vulkan_shader_release(entry)
}

// Returns a refcounted cache entry for the (canonical path, defines) pair. Cold
// start prefers pre-compiled SPIR-V over glslangValidator, then falls back to
// compiling the GLSL source.
vulkan_shader_get_or_create :: proc(
	canonical: string,
	defines: string,
	stage: Shader_Stage,
) -> ^Vulkan_Shader {
	key := shader_key(canonical, defines)
	if entry, found := VULKAN_SHADER_MAP[key]; found && entry != nil {
		entry.refcount += 1
		return entry
	}

	// Pre-compiled path: the offline step writes
	// `<source-name>.<stage-ext>.spv` under PRECOMPILED_ROOT_PATHS.
	precompiled_spirv, precompiled_ok := vulkan_load_precompiled_spirv(canonical, defines)
	if precompiled_ok {
		module, module_ok := vulkan_load_spirv_module(precompiled_spirv, stage)
		delete(precompiled_spirv)
		if !module_ok do return nil
		return vulkan_register_shader(module, key, canonical, defines, stage)
	}

	spirv, spirv_ok := vulkan_compile_glsl_to_spirv(canonical, stage, defines)
	if !spirv_ok do return nil
	defer delete(spirv)

	module, module_ok := vulkan_load_spirv_module(spirv, stage)
	if !module_ok do return nil

	return vulkan_register_shader(module, key, canonical, defines, stage)
}

// Locates the .spv matching a canonical source path under
// PRECOMPILED_ROOT_PATHS. The canonical path is absolute and lower-cased; strip
// the matching SHADER_ROOT_PATHS prefix and append the remainder (plus `.spv`)
// under the twin pre-compiled root. Search roots at the executable directory,
// then the CWD.
vulkan_load_precompiled_spirv :: proc(
	canonical: string,
	defines: string,
) -> (
	[]u32,
	bool,
) {
	_ = defines
	if canonical == "" do return nil, false

	// Each source root maps to its pre-compiled twin. Normalise separators so
	// case-folded Windows absolute paths (using `\`) match the literals (using
	// `/`).
	lower_canonical := strings.to_lower(canonical, context.temp_allocator)
	lower_canonical, _ = strings.replace_all(lower_canonical, "\\", "/", context.temp_allocator)
	for i in 0 ..< len(SHADER_ROOT_PATHS) {
		if i >= len(PRECOMPILED_ROOT_PATHS) do break
		source_root_lower := strings.to_lower(SHADER_ROOT_PATHS[i], context.temp_allocator)
		source_root_normalised := strings.trim_right(source_root_lower, "/")
		idx := strings.index(lower_canonical, source_root_normalised)
		if idx < 0 do continue
		remainder := lower_canonical[idx + len(source_root_normalised):]
		joined, _ := os.join_path(
			{PRECOMPILED_ROOT_PATHS[i], strings.concatenate({remainder, ".spv"}, context.temp_allocator)},
			context.temp_allocator,
		)
		data, err := vulkan_read_shader_bytes(joined)
		if err != nil || len(data) == 0 || len(data) % 4 != 0 do continue
		spirv := make([]u32, len(data) / 4)
		mem.copy_non_overlapping(raw_data(spirv), raw_data(data), len(data))
		return spirv, true
	}
	return nil, false
}

// Looks for a shader file next to the executable (where `rune build` writes
// pre-compiled output) then in the process CWD.
vulkan_read_shader_bytes :: proc(rel_path: string) -> ([]byte, os.Error) {
	if data, err := os.read_entire_file_from_path(rel_path, context.temp_allocator); err == nil {
		return data, nil
	}
	exe_dir, exe_err := os.get_executable_directory(context.temp_allocator)
	if exe_err != nil do return nil, os.ERROR_NONE
	abs, _ := os.join_path({exe_dir, rel_path}, context.temp_allocator)
	return os.read_entire_file_from_path(abs, context.temp_allocator)
}

// Creates a cache entry wrapping an already-built VkShaderModule and stores it
// under `key`. Shared by the pre-compiled and runtime-compiled paths.
vulkan_register_shader :: proc(
	module: vk.ShaderModule,
	key: Shader_Key,
	canonical: string,
	defines: string,
	stage: Shader_Stage,
) -> ^Vulkan_Shader {
	entry := new(Vulkan_Shader)
	entry^ = Vulkan_Shader {
		handle    = Shader_Handle(VULKAN_SHADER_NEXT_ID),
		stage     = stage,
		key       = key,
		module    = module,
		canonical = strings.clone(canonical),
		defines   = strings.clone(defines),
		refcount  = 1,
	}
	VULKAN_SHADER_MAP[key] = entry
	VULKAN_SHADER_NEXT_ID += 1

	log.infof(
		"[BF_GPU/Vulkan] compiled shader %s (stage %s, defines %q) -> handle=%d",
		canonical,
		Shader_Stage_To_Extension_Map[stage],
		defines,
		u64(entry.handle),
	)
	return entry
}

// Decrements the refcount; at zero the entry + VkShaderModule are released and
// the cache slot is freed.
vulkan_shader_release :: proc(entry: ^Vulkan_Shader) {
	if entry == nil do return
	entry.refcount -= 1
	if entry.refcount > 0 do return

	if entry.module != {} && VULKAN_STATE.device != nil {
		vk.DestroyShaderModule(VULKAN_STATE.device, entry.module, nil)
	}
	delete_key(&VULKAN_SHADER_MAP, entry.key)
	delete(entry.canonical)
	delete(entry.defines)
	free(entry)
}

// Returns the stage of an entry; the pipeline builder uses this to assemble
// VkPipelineShaderStageCreateInfo lists from the opaque backend handle.
vulkan_shader_stage :: proc(s: rawptr) -> Shader_Stage {
	if s == nil do return .Vertex
	entry := cast(^Vulkan_Shader)s
	return entry.stage
}

vulkan_shader_module :: proc(s: rawptr) -> vk.ShaderModule {
	if s == nil do return {}
	entry := cast(^Vulkan_Shader)s
	return entry.module
}

vulkan_shader_handle :: proc(s: rawptr) -> Shader_Handle {
	if s == nil do return SHADER_HANDLE_INVALID
	entry := cast(^Vulkan_Shader)s
	return entry.handle
}

// Maps the legacy cstring stage names ("vertex" / "compute" / ...) accepted
// by the GPU_Backend interface onto Shader_Stage.
vulkan_stage_from_cstring :: proc(s: cstring) -> (Shader_Stage, bool) {
	switch strings.to_lower(string(s), context.temp_allocator) {
	case "vertex":
		return .Vertex, true
	case "fragment":
		return .Fragment, true
	case "compute":
		return .Compute, true
	case "task":
		return .Task, true
	case "mesh":
		return .Mesh, true
	}
	return .Vertex, false
}
