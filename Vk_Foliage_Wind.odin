// BF_GPU/Vk_Foliage_Wind.odin
//
// Per-plant foliage wind precompute. One compute dispatch per frame writes the
// plant-constant wind inputs (macro wind cell, plant hash/phase/rate, gust,
// soft bend, trunk phase) for every render slot into Foliage_Wind_Plant. The
// main and shadow vertex paths read them and keep only the per-vertex hierarchy,
// wind-detail fade and position-dependent phase.

package BF_GPU

import "core:log"
import "core:os"
import "core:strings"
import vk "vendor:vulkan"

FOLIAGE_WIND_PRECOMPUTE_SHADER_PATH :: "Passes/Animation/FoliageWindPrecompute.comp"
FOLIAGE_WIND_PRECOMPUTE_LOCAL_SIZE :: u32(64)

// Mirrors FoliageWindPrecompute.comp's push constant block.
PC_Foliage_Wind_Precompute :: struct {
	frame_global_context_buffer_addr: u64,
	plants:                           u64,
	count:                            u32,
	_pad:                             u32,
}

#assert(size_of(PC_Foliage_Wind_Precompute) == 24)

@(private)
Vulkan_Foliage_Wind_State :: struct {
	pipeline:    rawptr,
	shader:      rawptr,
	initialized: bool,
}

@(private)
VULKAN_FOLIAGE_WIND_STATE: Vulkan_Foliage_Wind_State

@(private)
FOLIAGE_WIND_PRECOMPUTE_READ: bool
@(private)
FOLIAGE_WIND_PRECOMPUTE_ENABLED: bool

// BF_GPU_FOLIAGE_WIND_PRECOMPUTE=0 disables the compute pass and the plant
// lookups, keeping the inline per-vertex evaluation for same-build A/B runs.
foliage_wind_precompute_enabled :: proc() -> bool {
	if !FOLIAGE_WIND_PRECOMPUTE_READ {
		FOLIAGE_WIND_PRECOMPUTE_READ = true
		FOLIAGE_WIND_PRECOMPUTE_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_FOLIAGE_WIND_PRECOMPUTE", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			FOLIAGE_WIND_PRECOMPUTE_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return FOLIAGE_WIND_PRECOMPUTE_ENABLED
}

vulkan_foliage_wind_init :: proc() -> bool {
	state := &VULKAN_FOLIAGE_WIND_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false

	path := strings.clone_to_cstring(FOLIAGE_WIND_PRECOMPUTE_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] foliage wind: failed to compile %s", FOLIAGE_WIND_PRECOMPUTE_SHADER_PATH)
		return false
	}

	desc := Compute_Pipeline_Description {
		name                   = FOLIAGE_WIND_PRECOMPUTE_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(PC_Foliage_Wind_Precompute)),
		descriptor_set_layouts = nil,
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] foliage wind: pipeline build failed")
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}

	state.pipeline = pipeline
	state.shader = shader
	state.initialized = true
	log.info("[BF_GPU/Vulkan] foliage wind precompute pipeline initialized")
	return true
}

vulkan_foliage_wind_shutdown :: proc() {
	state := &VULKAN_FOLIAGE_WIND_STATE
	if state.pipeline != nil do vulkan_backend_destroy_pipeline_impl(state.pipeline)
	if state.shader != nil do vulkan_backend_destroy_shader_impl(state.shader)
	state^ = Vulkan_Foliage_Wind_State{}
}

vulkan_foliage_wind_initialized :: proc() -> bool {
	return VULKAN_FOLIAGE_WIND_STATE.initialized
}

// Device address the geometry push constants point the vertex shaders at.
// Zero disables the lookup (inline fallback), including when the buffer is
// smaller than the slot span this frame.
vulkan_foliage_wind_plant_addr :: proc(frame: ^Frame_Context_State) -> u64 {
	if frame == nil do return 0
	if !VULKAN_FOLIAGE_WIND_STATE.initialized do return 0
	if !foliage_wind_precompute_enabled() do return 0
	entry := frame.buffers[Gpu_Buffer_Kind.Foliage_Wind_Plant]
	if entry.device_addr == 0 do return 0
	if u64(BF_GPU_STATE.module.gpu.frame_instance_slots) > entry.capacity do return 0
	return entry.device_addr
}

@(private)
vulkan_foliage_wind_resize :: proc(frame: ^Frame_Context_State, new_capacity: u64) -> bool {
	kind := Gpu_Buffer_Kind.Foliage_Wind_Plant
	vbuf, capacity, ok := vulkan_resize_buffer(kind, new_capacity)
	if !ok do return false

	entry := &frame.buffers[kind]
	old_handle := entry.handle
	if old_entry := VULKAN_BUFFER_MAP[old_handle]; old_entry != nil {
		delete_key(&VULKAN_BUFFER_MAP, old_handle)
		vulkan_defer_buffer_destruction(old_entry, BF_GPU_STATE.vulkan.graphics_timeline_value)
	}
	new_handle := Gpu_Buffer_Handle(VULKAN_BUFFER_NEXT_ID)
	VULKAN_BUFFER_NEXT_ID += 1
	new_entry := new(Vulkan_Buffer)
	new_entry^ = vbuf
	VULKAN_BUFFER_MAP[new_handle] = new_entry
	entry^ = Gpu_Buffer_Entry {
		handle      = new_handle,
		device_addr = u64(vbuf.device_address),
		size        = u64(vbuf.size),
		capacity    = capacity,
		stride      = u32(size_of(Gpu_Foliage_Wind_Plant)),
	}
	return true
}

vulkan_foliage_wind_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
) -> bool {
	if cmd_buffer == {} || frame == nil || gpu == nil do return true
	if !VULKAN_FOLIAGE_WIND_STATE.initialized do return true
	if !foliage_wind_precompute_enabled() do return true

	count := gpu.frame_instance_slots
	if count == 0 do return true

	kind := Gpu_Buffer_Kind.Foliage_Wind_Plant
	entry := &frame.buffers[kind]
	if u64(count) > entry.capacity {
		if !vulkan_foliage_wind_resize(frame, u64(count) * 2) do return true
	}
	if entry.device_addr == 0 do return true

	dispatch_count := min(count, u32(entry.capacity))
	if dispatch_count == 0 do return true

	pipeline, layout := vulkan_pipeline_vk(VULKAN_FOLIAGE_WIND_STATE.pipeline)
	if pipeline == {} || layout == {} do return true

	// Inputs were copied by the upload pass; order the dispatch after it and
	// after any earlier compute writer.
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COPY, .COMPUTE_SHADER},
		srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &dep)
	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)

	pc := PC_Foliage_Wind_Precompute {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		plants                           = entry.device_addr,
		count                            = dispatch_count,
	}
	vk.CmdPushConstants(
		cmd_buffer,
		layout,
		{.COMPUTE},
		0,
		u32(size_of(PC_Foliage_Wind_Precompute)),
		cast([^]u8)&pc,
	)
	groups := (dispatch_count + FOLIAGE_WIND_PRECOMPUTE_LOCAL_SIZE - 1) / FOLIAGE_WIND_PRECOMPUTE_LOCAL_SIZE
	if groups == 0 do groups = 1
	vk.CmdDispatch(cmd_buffer, groups, 1, 1)

	// Publish plant records to the vertex stages of the shadow / main passes.
	out_barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	out_dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &out_barrier,
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &out_dep)
	return true
}
