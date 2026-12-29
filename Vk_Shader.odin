

package BF_GPU

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:mem"
import "core:os"
import "core:strings"
import vk "vendor:vulkan"

import shader_compiler "../../Shared/Shader_Compiler"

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

// Each worker gets its own cache (seeded from the persisted blob) so pipeline
// creation never shares an externally-synchronised cache object; caches merge
// back into VULKAN_PIPELINE_CACHE after workers join. TLS flag distinguishes a
// local cache from the global one because null is a valid cache handle.
@(private, thread_local)
VULKAN_PIPELINE_CACHE_TLS_SET: bool
@(private, thread_local)
VULKAN_PIPELINE_CACHE_TLS: vk.PipelineCache

@(private)
VULKAN_PIPELINE_CACHE_FILE_FALLBACK :: "bin/shader_cache/pipeline.cache"

// The cache lives beside the executable so it persists regardless of the
// process working directory and survives packaging or launching from a shortcut.
@(private)
vulkan_pipeline_cache_file_path :: proc(allocator := context.temp_allocator) -> string {
	exe_dir, err := os.get_executable_directory(allocator)
	if err != nil do return VULKAN_PIPELINE_CACHE_FILE_FALLBACK
	joined, join_err := os.join_path({exe_dir, "shader_cache", "pipeline.cache"}, allocator)
	if join_err != nil do return VULKAN_PIPELINE_CACHE_FILE_FALLBACK
	return joined
}

// Lookup order for a caller-supplied relative path. Extensions register their
// own roots at runtime through Renderer_Extension_Host.register_shader_root;
// the base renderer root is always present first.
@(private)
SHADER_ROOT_PATHS: [dynamic]string

// Pre-compiled SPIR-V roots, joined with the executable directory at lookup.
@(private)
PRECOMPILED_ROOT_PATHS: [dynamic]string

@(private)
SHADER_ROOTS_INITIALIZED: bool

@(private)
vulkan_shader_roots_ensure :: proc() {
	if SHADER_ROOTS_INITIALIZED do return
	SHADER_ROOTS_INITIALIZED = true
	append(&SHADER_ROOT_PATHS, "Engine/src/Modules/BF_GPU/Shaders/")
	append(&PRECOMPILED_ROOT_PATHS, "shaders/Engine/src/Modules/BF_GPU/Shaders/")
}


vulkan_shader_cache_init :: proc() -> bool {
	vulkan_shader_roots_ensure()
	if VULKAN_SHADER_MAP == nil {
		VULKAN_SHADER_MAP = make(Vulkan_Shader_Map, 32)
	}
	return true
}

vulkan_shader_cache_shutdown :: proc() {
	if VULKAN_SHADER_MAP == nil do return
	for _, entry in VULKAN_SHADER_MAP {
		if entry == nil do continue
		if entry.module != {} && BF_GPU_STATE.vulkan.device != nil {
			vk.DestroyShaderModule(BF_GPU_STATE.vulkan.device, entry.module, nil)
		}
		delete(entry.canonical)
		delete(entry.defines)
		free(entry)
	}
	clear(&VULKAN_SHADER_MAP)
	VULKAN_SHADER_NEXT_ID = 1
}

// Seeds from the persisted cache file when present.
vulkan_pipeline_cache_init :: proc() -> bool {
	if BF_GPU_STATE.vulkan.device == nil {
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
		BF_GPU_STATE.vulkan.device,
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

// Serialises the cache to disk first when supported.
vulkan_pipeline_cache_shutdown :: proc() {
	if BF_GPU_STATE.vulkan.device == nil || VULKAN_PIPELINE_CACHE == {} do return

	data: []byte
	size: int = 0
	result := vk.GetPipelineCacheData(BF_GPU_STATE.vulkan.device, VULKAN_PIPELINE_CACHE, &size, nil)
	if result == .SUCCESS && size > 0 {
		data = make([]byte, size)
		result = vk.GetPipelineCacheData(BF_GPU_STATE.vulkan.device, VULKAN_PIPELINE_CACHE, &size, raw_data(data))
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

	vk.DestroyPipelineCache(BF_GPU_STATE.vulkan.device, VULKAN_PIPELINE_CACHE, nil)
	VULKAN_PIPELINE_CACHE = {}
}

vulkan_pipeline_cache_get :: proc() -> vk.PipelineCache {
	if VULKAN_PIPELINE_CACHE_TLS_SET do return VULKAN_PIPELINE_CACHE_TLS
	return VULKAN_PIPELINE_CACHE
}

// Null handle is valid: the worker compiles without a cache.
vulkan_pipeline_cache_create_local :: proc(initial_data: []byte) -> vk.PipelineCache {
	if BF_GPU_STATE.vulkan.device == nil do return {}

	create_info := vk.PipelineCacheCreateInfo {
		sType           = .PIPELINE_CACHE_CREATE_INFO,
		initialDataSize = len(initial_data),
		pInitialData    = raw_data(initial_data) if len(initial_data) > 0 else nil,
	}
	cache: vk.PipelineCache
	if vk.CreatePipelineCache(BF_GPU_STATE.vulkan.device, &create_info, nil, &cache) != .SUCCESS {
		return {}
	}
	return cache
}

// Call after every worker has joined.
vulkan_pipeline_cache_merge_sources :: proc(sources: []vk.PipelineCache) {
	if BF_GPU_STATE.vulkan.device == nil do return

	live: [16]vk.PipelineCache
	count := 0
	for cache in sources {
		if cache == {} do continue
		if count >= len(live) do break
		live[count] = cache
		count += 1
	}
	if count > 0 && VULKAN_PIPELINE_CACHE != {} {
		_ = vk.MergePipelineCaches(BF_GPU_STATE.vulkan.device, VULKAN_PIPELINE_CACHE, u32(count), &live[0])
	}
	for i in 0 ..< count {
		vk.DestroyPipelineCache(BF_GPU_STATE.vulkan.device, live[i], nil)
	}
}

vulkan_load_pipeline_cache_file :: proc() -> ([]byte, int) {
	path := vulkan_pipeline_cache_file_path()
	data, err := os.read_entire_file_from_path(path, context.allocator)
	if err != nil {
		return nil, 0
	}
	return data, len(data)
}

vulkan_write_pipeline_cache_file :: proc(data: []byte) {
	if len(data) == 0 do return

	path := vulkan_pipeline_cache_file_path()
	dir := os.dir(path)
	if dir != "" && dir != "." && dir != "/" {
		os.make_directory_all(dir)
	}
	err := os.write_entire_file_from_bytes(path, data)
	if err != nil {
		log.warnf("[BF_GPU/Vulkan] failed to persist pipeline cache: %v", err)
	}
}


// Resolves a renderer path to an absolute, canonical source path. Relative
// paths search SHADER_ROOT_PATHS (CWD then executable), then accept a matching
// precompiled .spv so runtime can run without GLSL source. Canonical key must
// stay stable across runs; returns ("", false) on miss.
vulkan_resolve_shader_path :: proc(requested: string) -> (string, bool) {
	vulkan_shader_roots_ensure()
	if requested == "" do return "", false

	if os.is_absolute_path(requested) {
		canonical, err := filepath_to_canonical(requested)
		if err != nil {
			return "", false
		}
		return canonical, true
	}

	exe_dir, exe_err := os.get_executable_directory(context.temp_allocator)

	// CWD-relative first (in-repo dev), then executable-relative.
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

	// Return the canonical *source* path the runtime cache expects;
	// vulkan_load_precompiled_spirv locates the .spv.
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
					// Keep source rooted at the exe so the SHADER_ROOT_PATHS suffix
					// match in vulkan_load_precompiled_spirv still works.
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

// Lowercasing matters because Windows APIs treat casing as significant even on
// a case-insensitive filesystem.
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


shader_key :: proc(path, defines: string) -> Shader_Key {
	return Shader_Key {
		path_hash   = fnv1a_string(path),
		define_hash = defines == "" ? 0 : fnv1a_string(defines),
	}
}


// Finds the first existing `<dir>/<root>` include directory walking up from
// `start_dir`. Generated shaders live in the temp directory, and their checked-in
// #include headers resolve relative to the repo root even when the editor or game
// runs from Project/ or Project/bin/<config>/.
@(private)
vulkan_find_include_root :: proc(
	root: string,
	start_dir: string,
	allocator: runtime.Allocator,
) -> (string, bool) {
	dir := start_dir
	for _ in 0 ..< 8 {
		if len(dir) == 0 do break
		candidate, join_err := os.join_path({dir, root}, allocator)
		if join_err == nil {
			if os.exists(candidate) do return candidate, true
			delete(candidate, allocator)
		}
		parent := os.dir(dir)
		if len(parent) == 0 || parent == dir do break
		dir = parent
	}
	return "", false
}

@(private)
vulkan_append_unique_root :: proc(roots: ^[dynamic]string, candidate: string, allocator: runtime.Allocator) {
	for existing in roots^ {
		if existing == candidate {
			delete(candidate, allocator)
			return
		}
	}
	append(roots, candidate)
}

@(private)
vulkan_collect_include_roots :: proc(roots: ^[dynamic]string, allocator: runtime.Allocator) {
	vulkan_shader_roots_ensure()

	cwd, cwd_err := os.get_working_directory(allocator)
	defer if cwd_err == nil do delete(cwd, allocator)
	exe_dir, exe_err := os.get_executable_directory(allocator)
	defer if exe_err == nil do delete(exe_dir, allocator)

	for root in SHADER_ROOT_PATHS {
		if cwd_err == nil {
			if candidate, ok := vulkan_find_include_root(root, cwd, allocator); ok {
				vulkan_append_unique_root(roots, candidate, allocator)
			}
		}
		if exe_err == nil {
			if candidate, ok := vulkan_find_include_root(root, exe_dir, allocator); ok {
				vulkan_append_unique_root(roots, candidate, allocator)
			}
		}
	}
}

@(private)
shader_stage_to_compiler_stage :: proc(stage: Shader_Stage) -> (mapped: shader_compiler.Stage, ok: bool) {
	switch stage {
	case .Vertex:   return .Vertex, true
	case .Fragment: return .Fragment, true
	case .Compute:  return .Compute, true
	case .Task:     return .Task, true
	case .Mesh:     return .Mesh, true
	}
	return .Vertex, false
}

@(private)
vulkan_shader_debug_info_enabled :: proc() -> bool {
	if value := os.get_env_alloc("BF_GPU_SHADER_DEBUG_INFO", context.temp_allocator); len(value) > 0 {
		return !(value == "0" || value == "off" || value == "false" || value == "FALSE")
	}
	return ODIN_DEBUG
}

// Compiles a shader with the in-process shaderc path when available, falling
// back to glslangValidator. Returns SPIR-V words allocated with `allocator`.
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
	debug_info := vulkan_shader_debug_info_enabled()

	include_roots := make([dynamic]string, 0, 8, allocator)
	defer {
		for root in include_roots do delete(root, allocator)
		delete(include_roots)
	}
	vulkan_collect_include_roots(&include_roots, allocator)

	source, source_err := os.read_entire_file_from_path(path, allocator)
	if source_err != nil {
		log.errorf("[BF_GPU/Vulkan] could not read shader source %s: %v", path, source_err)
		return nil, false
	}
	defer delete(source, allocator)

	mapped_stage, stage_ok := shader_stage_to_compiler_stage(stage)
	if stage_ok {
		result := shader_compiler.compile_spirv(shader_compiler.Compile_Options{
			source              = source,
			input_file_name     = path,
			stage               = mapped_stage,
			defines             = defines,
			target              = shader_compiler.Target_Env{
				env_version   = shader_compiler.ENV_VULKAN_1_0,
				spirv_version = shader_compiler.SPIRV_1_6,
			},
			include_roots       = include_roots[:],
			compiler_hint_path  = glslang,
			generate_debug_info = debug_info,
			allocator           = allocator,
		})

		switch result.status {
		case .Success:
			defer delete(result.spirv, allocator)
			if len(result.spirv) == 0 || len(result.spirv) % 4 != 0 {
				log.errorf(
					"[BF_GPU/Vulkan] SPIR-V blob for %s is misaligned (%d bytes)",
					path,
					len(result.spirv),
				)
				return nil, false
			}
			return mem_byte_slice_to_u32(result.spirv, allocator), true

		case .Error:
			if len(result.message) > 0 {
				log.errorf(
					"[BF_GPU/Vulkan] shaderc failed for %s (stage %s, defines %q):\n%s",
					path,
					stage_ext,
					defines,
					result.message,
				)
				delete(result.message, allocator)
			} else {
				log.errorf(
					"[BF_GPU/Vulkan] shaderc failed for %s (stage %s, defines %q)",
					path,
					stage_ext,
					defines,
				)
			}
			return nil, false

		case .Unavailable:
			// Fall through to the glslangValidator subprocess path.
		}
	}

	// glslangValidator fallback.
	// Unique output filename keyed by (path, defines); in-memory cache prevents
	// duplicate compilation despite a file race.
	key_defines := defines
	if debug_info {
		key_defines = strings.concatenate({defines, "|g"}, context.temp_allocator)
	}
	key := shader_key(path, key_defines)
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
	if debug_info do append(&args, "-g")
	append(&args, "-S", stage_ext)
	for root in include_roots {
		append(&args, strings.concatenate({"-I", root}, context.temp_allocator))
	}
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

	// glslangValidator prints the filename to stderr on success, so the exit code
	// (not empty stderr) decides whether compilation worked.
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
	defer delete(spirv_bytes, allocator)

	if len(spirv_bytes) == 0 || len(spirv_bytes) % 4 != 0 {
		log.errorf(
			"[BF_GPU/Vulkan] SPIR-V blob for %s is misaligned (%d bytes)",
			path,
			len(spirv_bytes),
		)
		return nil, false
	}

	return mem_byte_slice_to_u32(spirv_bytes, allocator), true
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

	return "glslangValidator.exe"
}

mem_byte_slice_to_u32 :: proc(b: []byte, allocator := context.allocator) -> []u32 {
	if len(b) == 0 do return nil
	out := make([]u32, len(b) / 4, allocator)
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


@(private)
shader_debug_name :: proc(canonical: string, stage: Shader_Stage) -> string {
	return fmt.tprintf("%s [%s]", canonical, Shader_Stage_To_Extension_Map[stage])
}

// Caller frees the slice; the cache owns the module.
vulkan_load_spirv_module :: proc(spirv: []u32, stage: Shader_Stage, debug_name: string = "") -> (vk.ShaderModule, bool) {
	if BF_GPU_STATE.vulkan.device == nil {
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
	result := vk.CreateShaderModule(BF_GPU_STATE.vulkan.device, &create_info, nil, &module)
	if result != .SUCCESS {
		log.errorf(
			"[BF_GPU/Vulkan] CreateShaderModule failed for %s stage: %v",
			Shader_Stage_To_Extension_Map[stage],
			result,
		)
		return {}, false
	}
	if len(debug_name) > 0 {
		vulkan_diag_set_object_name(u64(module), .SHADER_MODULE, debug_name)
	}
	return module, true
}

// Returns a refcounted heap Vulkan_Shader; destroy_shader releases it.
@(private)
vulkan_compile_shader_common :: proc(path, stage, defines: cstring) -> rawptr {
	if path == nil || stage == nil do return nil
	if BF_GPU_STATE.vulkan.device == nil {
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

// Forwards a preprocessor define string for build-time flags (e.g. the
// debug-view block in Traditional.frag, only in DEBUG). Precompiled .spv is
// still preferred by path, so this only steers the from-source compile path.
vulkan_backend_compile_shader_impl_defines :: proc(path, stage, defines: cstring) -> rawptr {
	return vulkan_compile_shader_common(path, stage, defines)
}

// Feature-gate define form used by BF_GPU_Mesh and extensions.
vulkan_backend_compile_shader_with_defines_impl :: proc(
	path: cstring,
	stage: cstring,
	defines: cstring,
) -> rawptr {
	return vulkan_compile_shader_common(path, stage, defines)
}

// Entry + VkShaderModule release only when the last pipeline drops its ref.
vulkan_backend_destroy_shader_impl :: proc(s: rawptr) {
	if s == nil do return
	entry := cast(^Vulkan_Shader)s
	vulkan_shader_release(entry)
}

// Refcounted cache entry for (canonical path, defines); cold start prefers
// precompiled SPIR-V over glslangValidator.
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

	// Offline step writes `<source-name>.<stage-ext>.spv` under PRECOMPILED_ROOT_PATHS.
	precompiled_spirv, precompiled_ok := vulkan_load_precompiled_spirv(canonical, defines)
	if precompiled_ok {
		module, module_ok := vulkan_load_spirv_module(precompiled_spirv, stage, shader_debug_name(canonical, stage))
		delete(precompiled_spirv)
		if !module_ok do return nil
		return vulkan_register_shader(module, key, canonical, defines, stage)
	}

	spirv, spirv_ok := vulkan_compile_glsl_to_spirv(canonical, stage, defines)
	if !spirv_ok do return nil
	defer delete(spirv)

	module, module_ok := vulkan_load_spirv_module(spirv, stage, shader_debug_name(canonical, stage))
	if !module_ok do return nil

	return vulkan_register_shader(module, key, canonical, defines, stage)
}

// Registers SPIR-V compiled off the render thread (for example generated
// material shaders) into the shared shader cache. Call on the render thread.
vulkan_register_spirv_shader :: proc(
	canonical: string,
	stage: Shader_Stage,
	spirv: []u32,
) -> rawptr {
	if canonical == "" || len(spirv) == 0 do return nil
	key := shader_key(canonical, "")
	if entry, found := VULKAN_SHADER_MAP[key]; found && entry != nil {
		entry.refcount += 1
		return rawptr(entry)
	}
	module, module_ok := vulkan_load_spirv_module(spirv, stage, shader_debug_name(canonical, stage))
	if !module_ok do return nil
	return rawptr(vulkan_register_shader(module, key, canonical, "", stage))
}

// Canonical path is absolute and lower-cased; strip the matching
// SHADER_ROOT_PATHS prefix and append the remainder (plus `.spv`) under the
// twin precompiled root. Search executable directory, then CWD.
vulkan_load_precompiled_spirv :: proc(
	canonical: string,
	defines: string,
) -> (
	[]u32,
	bool,
) {
	_ = defines
	if canonical == "" do return nil, false

	// Normalise separators so case-folded Windows paths (`\`) match the `/`
	// literals in SHADER_ROOT_PATHS.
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

// Next to the executable (where `rune build` writes precompiled output) then
// CWD.
vulkan_read_shader_bytes :: proc(rel_path: string) -> ([]byte, os.Error) {
	if data, err := os.read_entire_file_from_path(rel_path, context.temp_allocator); err == nil {
		return data, nil
	}
	exe_dir, exe_err := os.get_executable_directory(context.temp_allocator)
	if exe_err != nil do return nil, os.ERROR_NONE
	abs, _ := os.join_path({exe_dir, rel_path}, context.temp_allocator)
	return os.read_entire_file_from_path(abs, context.temp_allocator)
}

// Shared by the precompiled and runtime-compiled paths.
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

// Decrements refcount; at zero the entry, module and cache slot are freed.
vulkan_shader_release :: proc(entry: ^Vulkan_Shader) {
	if entry == nil do return
	entry.refcount -= 1
	if entry.refcount > 0 do return

	if entry.module != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyShaderModule(BF_GPU_STATE.vulkan.device, entry.module, nil)
	}
	delete_key(&VULKAN_SHADER_MAP, entry.key)
	delete(entry.canonical)
	delete(entry.defines)
	free(entry)
}

// Pipeline builder assembles stage lists from the opaque backend handle.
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

// Legacy cstring stage names ("vertex" / "compute" / ...) from GPU_Backend.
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
