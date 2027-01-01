// BF_GPU/Rtao.odin
//
// Hardware ray-traced ambient occlusion. Loaded models keep a decoded float3
// position copy and per-LOD index ranges; ready models build a BLAS per mesh
// and baked LOD, and the scene TLAS follows the renderer's active LOD selection
// per instance, rebuilding only when transforms, geometry or selected LODs
// change. The compute chain mirrors CORTAO's shape (depth/normal prepass, trace,
// bilateral filter) but traces GL_EXT_ray_query rays against that TLAS. The
// final visibility lands in a sampled AO target that Composite reads like
// GTAO/SSAO.
//
// Devices without VK_KHR_acceleration_structure + VK_KHR_ray_query never build
// acceleration structures; RTAO reports unavailable and the post chain falls
// back to GTAO. Terrain and skinned/animated deformation are not traced.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:math"
import "core:os"
import "core:strings"
import mth "../../Core/BF_Math"
import vk "vendor:vulkan"

RTAO_MAX_INSTANCES :: u32(65536)
RTAO_AS_OFFSET_ALIGNMENT :: u64(256)
RTAO_FILTER_DEPTH_SENSITIVITY :: f32(64.0)
RTAO_FILTER_NORMAL_SENSITIVITY :: f32(32.0)

@(private)
RTAO_SKIP_FOLIAGE_READ: bool
@(private)
RTAO_SKIP_FOLIAGE_ENABLED: bool

// Leaf/frond cards trace their rest pose in the BLAS while wind deforms the
// visible geometry, and the baked clump interior shadow already supplies their
// self-occlusion; keep them out of the RTAO TLAS. BF_GPU_RTAO_FOLIAGE=0 restores
// tracing them for same-build A/B runs.
@(private)
rtao_skip_foliage_enabled :: proc() -> bool {
	if !RTAO_SKIP_FOLIAGE_READ {
		RTAO_SKIP_FOLIAGE_READ = true
		RTAO_SKIP_FOLIAGE_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_RTAO_FOLIAGE", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			RTAO_SKIP_FOLIAGE_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return RTAO_SKIP_FOLIAGE_ENABLED
}

// Mirrors Shaders/Passes/Post/RtaoPrepass.comp push constants.
PC_Rtao_Prepass :: struct {
	frame_global_context_buffer_addr: u64,
	width:                            u32,
	height:                           u32,
}

#assert(size_of(PC_Rtao_Prepass) == 16)

// Mirrors Shaders/Passes/Post/RtaoMain.comp push constants.
PC_Rtao_Main :: struct {
	frame_global_context_buffer_addr: u64,
	radius:                           f32,
	intensity:                        f32,
	power:                            f32,
	width:                            u32,
	height:                           u32,
	tlas_valid:                       u32,
}

#assert(size_of(PC_Rtao_Main) == 32)

// Mirrors Shaders/Passes/Post/RtaoFilter.comp push constants.
PC_Rtao_Filter :: struct {
	width:              u32,
	height:             u32,
	depth_sensitivity:  f32,
	normal_sensitivity: f32,
}

#assert(size_of(PC_Rtao_Filter) == 16)

@(private)
Rtao_Mesh_BLAS :: struct {
	accel:           vk.AccelerationStructureKHR,
	address:         u64,
	index_offset:    u32, // in u32 units from the model index payload base
	primitive_count: u32,
	scratch_size:    vk.DeviceSize,
	blas_offset:     u64,
	blas_size:       vk.DeviceSize,
}

@(private)
Rtao_Model_State :: struct {
	model_id:     GPU_Model_ID,
	pos_addr:     u64,
	index_addr:   u64,
	vertex_count: u32,
	mesh_count:   u32,
	built:        bool,
	blas_count:   u32,
	blas_bytes:   u64,
	blas_buffer:  Vulkan_Buffer,
	meshes:       []Rtao_Mesh_BLAS,
}

@(private)
Rtao_Retiring_Model :: struct {
	state: Rtao_Model_State,
	tag:   u64,
}

@(private)
Rtao_Retiring_Buffer :: struct {
	buf: Vulkan_Buffer,
	tag: u64,
}

@(private)
Rtao_Pending_Build :: struct {
	model_id:        GPU_Model_ID,
	vertex_data:     u64,
	max_vertex:      u32,
	index_data:      u64,
	primitive_count: u32,
	dst:             vk.AccelerationStructureKHR,
	scratch_size:    vk.DeviceSize,
}

Rtao_State :: struct {
	available: bool,

	width, height: u32,
	// Half-resolution ray-trace grid; the full-res packed grid feeds both the
	// trace pass and the joint-bilateral filter.
	trace_width, trace_height: u32,

	packed_image:  Vulkan_Image,
	packed_view:   vk.ImageView,
	packed_layout: vk.ImageLayout,
	raw_ao:        Post_Target,
	ao_out:        Post_Target,

	set_layout: vk.DescriptorSetLayout,
	pool:       vk.DescriptorPool,
	set:        vk.DescriptorSet,
	set_valid:  bool,

	shader_prepass:   rawptr,
	shader_main:      rawptr,
	shader_filter:    rawptr,
	pipeline_prepass: rawptr,
	pipeline_main:    rawptr,
	pipeline_filter:  rawptr,
	pipelines_ready:  bool,

	tlas:                    vk.AccelerationStructureKHR,
	tlas_buffer:             Vulkan_Buffer,
	tlas_scratch_size:       vk.DeviceSize,
	scratch_alignment:       u64,
	tlas_instances_buffer:   [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	tlas_capacity:           u32,
	tlas_built:              bool,
	tlas_overflow_logged:    bool,
	tlas_logged:             bool,
	no_geometry_logged:      bool,

	// Diagnostics snapshot (updated on the render thread).
	tlas_bytes:              vk.DeviceSize,
	tlas_instances:          u32,
	tlas_lod_instances:      [ASSET_LOD_SLOTS]u32,
	tlas_builds:             u64,
	generated_lod_instances: [ASSET_LOD_SLOTS]u32,
	blas_count:              u32,
	blas_bytes:              u64,
	last_frame_active:       bool,

	last_transform_epoch:   u64,
	last_geometry_revision: u64,
	last_live_count:        u32,

	lod_key:            Cpu_Bridge_Key,
	lod_key_valid:      bool,
	last_lod_signature: u64,
	lod_signature_valid: bool,

	build_scratch:       Vulkan_Buffer,
	retiring_buffers:    [dynamic]Rtao_Retiring_Buffer,
	retiring_models:     [dynamic]Rtao_Retiring_Model,
	models:              map[GPU_Model_ID]Rtao_Model_State,
	stale_model_keys:    [dynamic]GPU_Model_ID,
	pending_builds:      [dynamic]Rtao_Pending_Build,
	pending_geoms:       [dynamic]vk.AccelerationStructureGeometryKHR,
	pending_infos:       [dynamic]vk.AccelerationStructureBuildGeometryInfoKHR,
	pending_ranges:      [dynamic]vk.AccelerationStructureBuildRangeInfoKHR,
	pending_range_ptrs:  [dynamic]^vk.AccelerationStructureBuildRangeInfoKHR,
}

@(private)
rtao_state :: #force_inline proc() -> ^Rtao_State {
	return &BF_GPU_STATE.vulkan.post_chain.rtao
}

@(private)
rtao_destroy_model_state :: proc(state: Rtao_Model_State) {
	if BF_GPU_STATE.vulkan.device != nil {
		for &mesh in state.meshes {
			if mesh.accel != {} {
				vk.DestroyAccelerationStructureKHR(BF_GPU_STATE.vulkan.device, mesh.accel, nil)
			}
		}
	}
	if state.meshes != nil do delete(state.meshes)
	if state.blas_buffer.buffer != {} {
		buf := state.blas_buffer
		vulkan_destroy_buffer_now(&buf)
	}
}

@(private)
rtao_destroy_buffer :: proc(buf: ^Vulkan_Buffer) {
	if buf != nil && buf.buffer != {} do vulkan_destroy_buffer_now(buf)
}

@(private)
rtao_release_retired :: proc(st: ^Rtao_State) {
	if BF_GPU_STATE.vulkan.device == nil do return
	completed := vulkan_graphics_timeline_counter()
	if len(st.retiring_buffers) > 0 {
		write := 0
		for i in 0 ..< len(st.retiring_buffers) {
			entry := st.retiring_buffers[i]
			if entry.tag <= completed {
				rtao_destroy_buffer(&entry.buf)
			} else {
				st.retiring_buffers[write] = entry
				write += 1
			}
		}
		resize(&st.retiring_buffers, write)
	}
	if len(st.retiring_models) > 0 {
		write := 0
		for i in 0 ..< len(st.retiring_models) {
			entry := st.retiring_models[i]
			if entry.tag <= completed {
				rtao_destroy_model_state(entry.state)
			} else {
				st.retiring_models[write] = entry
				write += 1
			}
		}
		resize(&st.retiring_models, write)
	}
}

@(private)
rtao_retire_model :: proc(st: ^Rtao_State, state: Rtao_Model_State) {
	if state.meshes == nil && state.blas_buffer.buffer == {} do return
	if state.blas_count > 0 {
		if st.blas_count >= state.blas_count do st.blas_count -= state.blas_count
		else do st.blas_count = 0
	}
	if state.blas_bytes > 0 {
		if st.blas_bytes >= state.blas_bytes do st.blas_bytes -= state.blas_bytes
		else do st.blas_bytes = 0
	}
	append(&st.retiring_models, Rtao_Retiring_Model {
		state = state,
		tag   = BF_GPU_STATE.vulkan.graphics_timeline_value,
	})
}

@(private)
rtao_ensure_scratch :: proc(st: ^Rtao_State, need: vk.DeviceSize) -> bool {
	if need == 0 do return true
	if st.build_scratch.buffer != {} && st.build_scratch.size >= need do return true
	buf, ok := vulkan_create_buffer(need, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY)
	if !ok do return false
	if st.build_scratch.buffer != {} {
		append(&st.retiring_buffers, Rtao_Retiring_Buffer {
			buf = st.build_scratch,
			tag = BF_GPU_STATE.vulkan.graphics_timeline_value,
		})
	}
	st.build_scratch = buf
	return true
}

@(private)
rtao_geometry_triangles :: proc(
	pos_addr: u64,
	max_vertex: u32,
	index_addr: u64,
	primitive_count: u32,
) -> vk.AccelerationStructureGeometryKHR {
	return vk.AccelerationStructureGeometryKHR {
		sType        = .ACCELERATION_STRUCTURE_GEOMETRY_KHR,
		geometryType = .TRIANGLES,
		geometry     = vk.AccelerationStructureGeometryDataKHR {
			triangles = vk.AccelerationStructureGeometryTrianglesDataKHR {
				sType        = .ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
				vertexFormat = .R32G32B32_SFLOAT,
				vertexData   = vk.DeviceOrHostAddressConstKHR{deviceAddress = vk.DeviceAddress(pos_addr)},
				vertexStride = vk.DeviceSize(size_of([3]f32)),
				maxVertex    = max_vertex,
				indexType    = .UINT32,
				indexData    = vk.DeviceOrHostAddressConstKHR{deviceAddress = vk.DeviceAddress(index_addr)},
			},
		},
		flags = {.OPAQUE},
	}
}

@(private)
rtao_geometry_instances :: proc(instance_addr: u64) -> vk.AccelerationStructureGeometryKHR {
	return vk.AccelerationStructureGeometryKHR {
		sType        = .ACCELERATION_STRUCTURE_GEOMETRY_KHR,
		geometryType = .INSTANCES,
		geometry     = vk.AccelerationStructureGeometryDataKHR {
			instances = vk.AccelerationStructureGeometryInstancesDataKHR {
				sType           = .ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
				arrayOfPointers = false,
				data            = vk.DeviceOrHostAddressConstKHR{deviceAddress = vk.DeviceAddress(instance_addr)},
			},
		},
	}
}

@(private)
rtao_transform_matrix :: proc(world: [16]f32) -> vk.TransformMatrixKHR {
	return vk.TransformMatrixKHR {
		mat = {
			{world[0], world[4], world[8], world[12]},
			{world[1], world[5], world[9], world[13]},
			{world[2], world[6], world[10], world[14]},
		},
	}
}

@(private)
rtao_append_instance :: proc(
	buf: ^Vulkan_Buffer,
	count: ^u32,
	capacity: u32,
	world: [16]f32,
	accel_address: u64,
) -> bool {
	if buf == nil || buf.mapped == nil || count^ >= capacity do return false
	dst := cast([^]vk.AccelerationStructureInstanceKHR)buf.mapped
	instance := vk.AccelerationStructureInstanceKHR {
		transform = rtao_transform_matrix(world),
	}
	instance.instanceCustomIndex = 0
	instance.mask = 0xFF
	instance.instanceShaderBindingTableRecordOffset = 0
	instance.flags = vk.GeometryInstanceFlagKHR(1)
	instance.accelerationStructureReference = accel_address
	dst[count^] = instance
	count^ += 1
	return true
}

@(private)
rtao_tlas_dirty :: proc(st: ^Rtao_State) -> bool {
	scene := &BF_GPU_STATE.module.scene
	store := &BF_GPU_STATE.module.store
	if len(st.pending_builds) > 0 do return true
	if st.last_transform_epoch != scene.transform_epoch do return true
	if st.last_geometry_revision != store.geometry_revision do return true
	if st.last_live_count != scene.live_count do return true
	if len(scene.added) > 0 || len(scene.updated) > 0 || len(scene.removed) > 0 do return true
	return false
}

// Builds a per-mesh, per-LOD BLAS set backed by one allocation for `model`.
// Returns an empty state when the model has no triangle ranges to trace.
@(private)
rtao_create_model_state :: proc(
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	model_id: GPU_Model_ID,
) -> (state: Rtao_Model_State, ok: bool) {
	model := &store.models[u32(model_id)]
	addr := &gpu.model_addresses.data[u32(model_id)]
	if model.rt_positions_addr == 0 || addr.indices == 0 || addr.vertex_count == 0 {
		return {}, false
	}
	device := BF_GPU_STATE.vulkan.device
	mesh_count := model.meshes_count
	if mesh_count == 0 do return {}, false

	meshes := make([]Rtao_Mesh_BLAS, int(mesh_count) * int(ASSET_LOD_SLOTS))
	defer if !ok do delete(meshes)
	total_blas_bytes: u64 = 0
	blas_count: u32 = 0
	max_vertex := addr.vertex_count - 1

	for mesh_i in 0 ..< int(mesh_count) {
		mesh_id := model.meshes_offset + u32(mesh_i)
		if mesh_id >= u32(len(store.meshes)) do continue
		mesh := &store.meshes[mesh_id]
		for lod in 0 ..< ASSET_LOD_SLOTS {
			primitive_count := mesh.lod_index_count[lod] / 3
			if primitive_count == 0 do continue
			index_offset := mesh.lod_index_offset[lod]

			geom := rtao_geometry_triangles(
				model.rt_positions_addr,
				max_vertex,
				addr.indices + u64(index_offset) * 4,
				primitive_count,
			)
			build_info := vk.AccelerationStructureBuildGeometryInfoKHR {
				sType         = .ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
				type          = .BOTTOM_LEVEL,
				flags         = {.PREFER_FAST_TRACE},
				mode          = .BUILD,
				geometryCount = 1,
				pGeometries   = cast([^]vk.AccelerationStructureGeometryKHR)&geom,
			}
			sizes := vk.AccelerationStructureBuildSizesInfoKHR {
				sType = .ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
			}
			primitive_counts := [1]u32{primitive_count}
			vk.GetAccelerationStructureBuildSizesKHR(
				device, .DEVICE, &build_info, raw_data(primitive_counts[:]), &sizes,
			)
			if sizes.accelerationStructureSize == 0 do continue
			offset := align_up_u64(total_blas_bytes, RTAO_AS_OFFSET_ALIGNMENT)
			total_blas_bytes = offset + u64(sizes.accelerationStructureSize)
			blas_count += 1
			meshes[mesh_i * int(ASSET_LOD_SLOTS) + int(lod)] = Rtao_Mesh_BLAS {
				index_offset    = index_offset,
				primitive_count = primitive_count,
				scratch_size    = sizes.buildScratchSize,
				blas_offset     = offset,
				blas_size       = sizes.accelerationStructureSize,
			}
		}
	}
	if total_blas_bytes == 0 do return {}, false

	blas_buffer, buf_ok := vulkan_create_buffer(
		vk.DeviceSize(total_blas_bytes),
		{.ACCELERATION_STRUCTURE_STORAGE_KHR, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !buf_ok do return {}, false

	for &entry in meshes {
		if entry.primitive_count == 0 do continue
		create_info := vk.AccelerationStructureCreateInfoKHR {
			sType  = .ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
			buffer = blas_buffer.buffer,
			offset = vk.DeviceSize(entry.blas_offset),
			size   = entry.blas_size,
			type   = .BOTTOM_LEVEL,
		}
		accel: vk.AccelerationStructureKHR
		if vk.CreateAccelerationStructureKHR(device, &create_info, nil, &accel) != .SUCCESS {
			for &created in meshes {
				if created.accel != {} {
					vk.DestroyAccelerationStructureKHR(device, created.accel, nil)
				}
			}
			vulkan_destroy_buffer_now(&blas_buffer)
			return {}, false
		}
		address_info := vk.AccelerationStructureDeviceAddressInfoKHR {
			sType                 = .ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
			accelerationStructure = accel,
		}
		entry.accel = accel
		entry.address = u64(vk.GetAccelerationStructureDeviceAddressKHR(device, &address_info))
	}

	state = Rtao_Model_State {
		model_id     = model_id,
		pos_addr     = model.rt_positions_addr,
		index_addr   = addr.indices,
		vertex_count = addr.vertex_count,
		mesh_count   = mesh_count,
		built        = false,
		blas_count   = blas_count,
		blas_bytes   = total_blas_bytes,
		blas_buffer  = blas_buffer,
		meshes       = meshes,
	}
	ok = true
	return
}

@(private)
rtao_collect_pending_builds :: proc(st: ^Rtao_State, state: Rtao_Model_State) {
	for mesh in state.meshes {
		if mesh.accel == {} || mesh.primitive_count == 0 do continue
		append(&st.pending_builds, Rtao_Pending_Build {
			model_id        = state.model_id,
			vertex_data     = state.pos_addr,
			max_vertex      = state.vertex_count - 1,
			index_data      = state.index_addr + u64(mesh.index_offset) * 4,
			primitive_count = mesh.primitive_count,
			dst             = mesh.accel,
			scratch_size    = mesh.scratch_size,
		})
	}
}

@(private)
rtao_write_set :: proc() -> bool {
	st := rtao_state()
	st.set_valid = false
	if st.set == {} || st.packed_view == {} || st.raw_ao.view == {} || st.ao_out.view == {} || st.tlas == {} {
		return false
	}

	chain := &BF_GPU_STATE.vulkan.post_chain
	depth_view := VULKAN_TRADITIONAL_STATE.depth_sample_view
	if depth_view == {} do depth_view = VULKAN_TRADITIONAL_STATE.depth_image_view
	if depth_view == {} do return false

	depth_sampler: vk.Sampler
	if sampler, ok := VULKAN_SAMPLER_MAP[chain.post_depth_sampler]; ok do depth_sampler = sampler
	raw_sampler: vk.Sampler
	if sampler, ok := VULKAN_SAMPLER_MAP[chain.post_sampler]; ok do raw_sampler = sampler
	if depth_sampler == {} || raw_sampler == {} do return false

	types := [7]vk.DescriptorType {
		.COMBINED_IMAGE_SAMPLER,
		.STORAGE_IMAGE,
		.STORAGE_IMAGE,
		.COMBINED_IMAGE_SAMPLER,
		.COMBINED_IMAGE_SAMPLER,
		.STORAGE_IMAGE,
		.ACCELERATION_STRUCTURE_KHR,
	}
	infos: [6]vk.DescriptorImageInfo
	infos[0] = {sampler = depth_sampler, imageView = depth_view, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL}
	infos[1] = {imageView = st.raw_ao.view, imageLayout = .GENERAL}
	infos[2] = {imageView = st.packed_view, imageLayout = .GENERAL}
	infos[3] = {sampler = depth_sampler, imageView = st.packed_view, imageLayout = .GENERAL}
	infos[4] = {sampler = raw_sampler, imageView = st.raw_ao.view, imageLayout = .GENERAL}
	infos[5] = {imageView = st.ao_out.view, imageLayout = .GENERAL}

	accels := [1]vk.AccelerationStructureKHR{st.tlas}
	as_write := vk.WriteDescriptorSetAccelerationStructureKHR {
		sType                      = .WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
		accelerationStructureCount = 1,
		pAccelerationStructures    = raw_data(accels[:]),
	}
	writes: [7]vk.WriteDescriptorSet
	for i in 0 ..< 6 {
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = st.set,
			dstBinding      = u32(i),
			descriptorCount = 1,
			descriptorType  = types[i],
			pImageInfo      = &infos[i],
		}
	}
	writes[6] = vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		pNext           = &as_write,
		dstSet          = st.set,
		dstBinding      = 6,
		descriptorCount = 1,
		descriptorType  = .ACCELERATION_STRUCTURE_KHR,
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(len(writes)), &writes[0], 0, nil)
	st.set_valid = true
	return true
}

@(private)
rtao_destroy_targets :: proc() {
	st := rtao_state()
	if st.packed_view != {} {
		vulkan_destroy_image_view_now(st.packed_view)
		st.packed_view = {}
	}
	if st.packed_image.image != {} {
		vulkan_destroy_image_now(&st.packed_image)
	}
	post_chain_destroy_target(&st.raw_ao)
	post_chain_destroy_target(&st.ao_out)
	st.packed_layout = .UNDEFINED
	st.width = 0
	st.height = 0
	st.trace_width = 0
	st.trace_height = 0
	st.set_valid = false
}

vulkan_rtao_destroy_targets :: proc() {
	rtao_destroy_targets()
}

@(private)
rtao_create_targets :: proc() -> bool {
	st := rtao_state()
	chain := &BF_GPU_STATE.vulkan.post_chain
	extent := chain.render_extent
	if extent.width == 0 || extent.height == 0 do return false

	w := max(extent.width, 1)
	h := max(extent.height, 1)
	trace_w := max(w / 2, 1)
	trace_h := max(h / 2, 1)

	desc := image_description_default(.R32_Uint, {width = w, height = h}, {.Sampled, .Storage})
	desc.mip_count = 1
	desc.name = "Rtao.AO.Packed"
	packed_image, packed_ok := vulkan_create_image(desc)
	if !packed_ok do return false
	st.packed_image = packed_image

	view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, .R32_Uint)
	view_desc.base_mip = 0
	view_desc.mip_count = 1
	view_desc.layer_count = 1
	view_desc.samples = 1
	packed_view, view_ok := vulkan_create_image_view_for_image(&st.packed_image, view_desc)
	if !view_ok || packed_view == {} {
		rtao_destroy_targets()
		return false
	}
	st.packed_view = packed_view

	raw, raw_ok := post_chain_create_target(
		.R8_Unorm,
		Image_Extent_2D{width = trace_w, height = trace_h},
		{.Sampled, .Storage},
		"Rtao.RawAO",
	)
	if !raw_ok {
		rtao_destroy_targets()
		return false
	}
	st.raw_ao = raw
	st.raw_ao.layout = .UNDEFINED

	ao_out, ao_out_ok := post_chain_create_target(
		.R8_Unorm,
		Image_Extent_2D{width = w, height = h},
		{.Sampled, .Storage},
		"Rtao.AOOut",
	)
	if !ao_out_ok {
		rtao_destroy_targets()
		return false
	}
	st.ao_out = ao_out
	st.ao_out.layout = .UNDEFINED
	st.packed_layout = .UNDEFINED
	st.width = w
	st.height = h
	st.trace_width = trace_w
	st.trace_height = trace_h

	if !rtao_write_set() {
		rtao_destroy_targets()
		return false
	}
	return true
}

vulkan_rtao_recreate_targets :: proc() {
	st := rtao_state()
	if !st.available do return
	rtao_destroy_targets()
	if !rtao_create_targets() {
		log.warn("[BF_GPU/Vulkan] RTAO: target recreation failed; falling back to GTAO")
		st.available = false
	}
}

@(private)
rtao_build_pipeline :: proc(
	name: string,
	path: string,
	push_size: u32,
	out_shader: ^rawptr,
	out_pipeline: ^rawptr,
) -> bool {
	st := rtao_state()
	shader := vulkan_backend_compile_shader_impl(
		cstring_source(path),
		cstring_source("compute"),
	)
	if shader == nil do return false
	layouts := [1]vk.DescriptorSetLayout{st.set_layout}
	desc := Compute_Pipeline_Description {
		name                   = name,
		compute_shader         = shader,
		push_constant_size     = push_size,
		descriptor_set_layouts = layouts[:],
		uses_classic_sets      = true,
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}
	out_shader^ = shader
	out_pipeline^ = pipeline
	return true
}

vulkan_rtao_available :: proc() -> bool {
	st := rtao_state()
	return st.available && st.set_valid && st.pipelines_ready
}

// Resolves whether RTAO should stay selected. Before device creation the answer
// is unresolved (true); after post chain init an unavailable module falls back.
vulkan_rtao_supported :: proc() -> bool {
	if BF_GPU_STATE.vulkan.device == nil do return true
	if !BF_GPU_STATE.vulkan.ray_tracing_available do return false
	if vulkan_post_chain_initialized() do return vulkan_rtao_available()
	return true
}

vulkan_rtao_init :: proc() -> bool {
	st := rtao_state()
	if st.available do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if gpu_low_tier() {
		log.info("[BF_GPU/Vulkan] RTAO disabled on low-tier profile (GTAO fallback)")
		return false
	}
	if !BF_GPU_STATE.vulkan.ray_tracing_available {
		log.info("[BF_GPU/Vulkan] RTAO unavailable: hardware ray tracing unsupported (GTAO fallback)")
		return false
	}
	if !vulkan_format_supports_storage(.R8_Unorm) || !vulkan_format_supports_storage(.R32_Uint) {
		log.warn("[BF_GPU/Vulkan] RTAO unavailable: R8_UNORM/R32_UINT storage unsupported")
		return false
	}
	if st.set_layout != {} || st.packed_image.image != {} {
		vulkan_rtao_shutdown()
	}

	device := BF_GPU_STATE.vulkan.device
	as_props := vk.PhysicalDeviceAccelerationStructurePropertiesKHR {
		sType = .PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
	}
	props2 := vk.PhysicalDeviceProperties2 {
		sType = .PHYSICAL_DEVICE_PROPERTIES_2,
		pNext = &as_props,
	}
	vk.GetPhysicalDeviceProperties2(BF_GPU_STATE.vulkan.physical_device, &props2)
	capacity := u32(min(u64(RTAO_MAX_INSTANCES), as_props.maxInstanceCount))
	if capacity == 0 {
		log.warn("[BF_GPU/Vulkan] RTAO unavailable: device reports maxInstanceCount=0")
		return false
	}
	st.tlas_capacity = capacity
	alignment := u64(as_props.minAccelerationStructureScratchOffsetAlignment)
	if alignment == 0 do alignment = 1
	st.scratch_alignment = alignment

	st.models = make(map[GPU_Model_ID]Rtao_Model_State)
	st.retiring_buffers = make([dynamic]Rtao_Retiring_Buffer, 0, 4)
	st.retiring_models = make([dynamic]Rtao_Retiring_Model, 0, 16)
	st.stale_model_keys = make([dynamic]GPU_Model_ID, 0, 16)
	st.pending_builds = make([dynamic]Rtao_Pending_Build, 0, 64)
	st.pending_geoms = make([dynamic]vk.AccelerationStructureGeometryKHR, 0, 64)
	st.pending_infos = make([dynamic]vk.AccelerationStructureBuildGeometryInfoKHR, 0, 64)
	st.pending_ranges = make([dynamic]vk.AccelerationStructureBuildRangeInfoKHR, 0, 64)
	st.pending_range_ptrs = make([dynamic]^vk.AccelerationStructureBuildRangeInfoKHR, 0, 64)

	// TLAS storage created once for the capacity bound; it is rebuilt in place.
	tlas_geom := rtao_geometry_instances(0)
	tlas_query := vk.AccelerationStructureBuildGeometryInfoKHR {
		sType         = .ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
		type          = .TOP_LEVEL,
		flags         = {.PREFER_FAST_TRACE},
		mode          = .BUILD,
		geometryCount = 1,
		pGeometries   = cast([^]vk.AccelerationStructureGeometryKHR)&tlas_geom,
	}
	sizes := vk.AccelerationStructureBuildSizesInfoKHR {
		sType = .ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
	}
	max_instances := [1]u32{capacity}
	vk.GetAccelerationStructureBuildSizesKHR(
		device, .DEVICE, &tlas_query, raw_data(max_instances[:]), &sizes,
	)
	if sizes.accelerationStructureSize == 0 {
		log.warn("[BF_GPU/Vulkan] RTAO unavailable: TLAS size query failed")
		vulkan_rtao_shutdown()
		return false
	}
	tlas_buffer, tlas_buf_ok := vulkan_create_buffer(
		sizes.accelerationStructureSize,
		{.ACCELERATION_STRUCTURE_STORAGE_KHR, .SHADER_DEVICE_ADDRESS},
		.GPU_ONLY,
	)
	if !tlas_buf_ok {
		log.warn("[BF_GPU/Vulkan] RTAO unavailable: TLAS storage allocation failed")
		vulkan_rtao_shutdown()
		return false
	}
	st.tlas_buffer = tlas_buffer
	tlas_create := vk.AccelerationStructureCreateInfoKHR {
		sType  = .ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
		buffer = tlas_buffer.buffer,
		offset = 0,
		size   = sizes.accelerationStructureSize,
		type   = .TOP_LEVEL,
	}
	if vk.CreateAccelerationStructureKHR(device, &tlas_create, nil, &st.tlas) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] RTAO unavailable: TLAS creation failed")
		vulkan_rtao_shutdown()
		return false
	}
	st.tlas_scratch_size = sizes.buildScratchSize
	st.tlas_bytes = sizes.accelerationStructureSize

	instance_bytes := vk.DeviceSize(capacity) * vk.DeviceSize(size_of(vk.AccelerationStructureInstanceKHR))
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, inst_ok := vulkan_create_buffer(
			instance_bytes,
			{.ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, .SHADER_DEVICE_ADDRESS},
			.GPU_ONLY,
			true,
		)
		if !inst_ok || buf.mapped == nil || buf.device_address == 0 {
			if inst_ok do vulkan_destroy_buffer_now(&buf)
			log.warn("[BF_GPU/Vulkan] RTAO unavailable: TLAS instance buffer allocation failed")
			vulkan_rtao_shutdown()
			return false
		}
		st.tlas_instances_buffer[i] = buf
	}

	bindings := [7]vk.DescriptorSetLayoutBinding {
		{binding = 0, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 1, descriptorType = .STORAGE_IMAGE, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 2, descriptorType = .STORAGE_IMAGE, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 3, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 4, descriptorType = .COMBINED_IMAGE_SAMPLER, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 5, descriptorType = .STORAGE_IMAGE, descriptorCount = 1, stageFlags = {.COMPUTE}},
		{binding = 6, descriptorType = .ACCELERATION_STRUCTURE_KHR, descriptorCount = 1, stageFlags = {.COMPUTE}},
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = u32(len(bindings)),
		pBindings    = &bindings[0],
	}
	if vk.CreateDescriptorSetLayout(device, &layout_info, nil, &st.set_layout) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] RTAO: descriptor set layout failed")
		vulkan_rtao_shutdown()
		return false
	}
	pool_sizes := [3]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = 3},
		{type = .STORAGE_IMAGE, descriptorCount = 3},
		{type = .ACCELERATION_STRUCTURE_KHR, descriptorCount = 1},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = 1,
		poolSizeCount = u32(len(pool_sizes)),
		pPoolSizes    = &pool_sizes[0],
	}
	if vk.CreateDescriptorPool(device, &pool_info, nil, &st.pool) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] RTAO: descriptor pool failed")
		vulkan_rtao_shutdown()
		return false
	}
	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = st.pool,
		descriptorSetCount = 1,
		pSetLayouts        = &st.set_layout,
	}
	if vk.AllocateDescriptorSets(device, &alloc_info, &st.set) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] RTAO: descriptor set allocation failed")
		vulkan_rtao_shutdown()
		return false
	}

	ok := rtao_build_pipeline(
		"BF_GPU.RtaoPrepass", "Passes/Post/RtaoPrepass.comp",
		u32(size_of(PC_Rtao_Prepass)), &st.shader_prepass, &st.pipeline_prepass,
	) && rtao_build_pipeline(
		"BF_GPU.RtaoMain", "Passes/Post/RtaoMain.comp",
		u32(size_of(PC_Rtao_Main)), &st.shader_main, &st.pipeline_main,
	) && rtao_build_pipeline(
		"BF_GPU.RtaoFilter", "Passes/Post/RtaoFilter.comp",
		u32(size_of(PC_Rtao_Filter)), &st.shader_filter, &st.pipeline_filter,
	)
	if !ok {
		log.warn("[BF_GPU/Vulkan] RTAO: pipeline build failed; GTAO fallback")
		vulkan_rtao_shutdown()
		return false
	}
	st.pipelines_ready = true
	st.available = true

	if !rtao_create_targets() {
		log.warn("[BF_GPU/Vulkan] RTAO: targets failed; GTAO fallback")
		vulkan_rtao_shutdown()
		return false
	}

	log.infof(
		"[BF_GPU/Vulkan] RTAO ready: %dx%d tlasInstances=%d scratchAlign=%d",
		st.width, st.height, st.tlas_capacity, st.scratch_alignment,
	)
	return true
}

vulkan_rtao_shutdown :: proc() {
	st := rtao_state()
	if BF_GPU_STATE.vulkan.device != nil {
		for p in ([]rawptr{st.pipeline_prepass, st.pipeline_main, st.pipeline_filter}) {
			if p != nil do vulkan_backend_destroy_pipeline_impl(p)
		}
		for s in ([]rawptr{st.shader_prepass, st.shader_main, st.shader_filter}) {
			if s != nil do vulkan_backend_destroy_shader_impl(s)
		}
		if st.set_layout != {} do vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.set_layout, nil)
		if st.pool != {} do vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.pool, nil)
		if st.tlas != {} do vk.DestroyAccelerationStructureKHR(BF_GPU_STATE.vulkan.device, st.tlas, nil)
		if st.tlas_buffer.buffer != {} do vulkan_destroy_buffer_now(&st.tlas_buffer)
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			if st.tlas_instances_buffer[i].buffer != {} {
				vulkan_destroy_buffer_now(&st.tlas_instances_buffer[i])
			}
		}
		if st.build_scratch.buffer != {} do vulkan_destroy_buffer_now(&st.build_scratch)
		for _, state in st.models {
			rtao_destroy_model_state(state)
		}
		for &entry in st.retiring_models {
			rtao_destroy_model_state(entry.state)
		}
		for &entry in st.retiring_buffers {
			rtao_destroy_buffer(&entry.buf)
		}
	}
	rtao_destroy_targets()
	if st.models != nil do delete(st.models)
	if st.retiring_buffers != nil do delete(st.retiring_buffers)
	if st.retiring_models != nil do delete(st.retiring_models)
	if st.stale_model_keys != nil do delete(st.stale_model_keys)
	if st.pending_builds != nil do delete(st.pending_builds)
	if st.pending_geoms != nil do delete(st.pending_geoms)
	if st.pending_infos != nil do delete(st.pending_infos)
	if st.pending_ranges != nil do delete(st.pending_ranges)
	if st.pending_range_ptrs != nil do delete(st.pending_range_ptrs)
	st^ = {}
}

@(private)
rtao_acceleration_barrier :: proc(
	cmd: vk.CommandBuffer,
	dst_stage: vk.PipelineStageFlags2,
	dst_access: vk.AccessFlags2,
) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.ACCELERATION_STRUCTURE_BUILD_KHR},
		srcAccessMask = {.ACCELERATION_STRUCTURE_WRITE_KHR},
		dstStageMask  = dst_stage,
		dstAccessMask = dst_access,
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

@(private)
rtao_transition_general :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	layout: ^vk.ImageLayout,
) {
	if image == {} || layout^ == .GENERAL do return
	src_stage: vk.PipelineStageFlags2 = {.TOP_OF_PIPE}
	src_access: vk.AccessFlags2 = {}
	#partial switch layout^ {
	case .SHADER_READ_ONLY_OPTIMAL:
		src_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		src_access = {.SHADER_READ}
	case .COLOR_ATTACHMENT_OPTIMAL:
		src_stage = {.COLOR_ATTACHMENT_OUTPUT}
		src_access = {.COLOR_ATTACHMENT_WRITE}
	case .UNDEFINED:
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	}
	vulkan_image_barrier(
		cmd, image,
		src_stage, src_access,
		{.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE},
		layout^, .GENERAL,
		{.COLOR}, 0, 1, 0, 1,
	)
	layout^ = .GENERAL
}

@(private)
rtao_transition_sampled :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	layout: ^vk.ImageLayout,
) {
	if image == {} || layout^ == .SHADER_READ_ONLY_OPTIMAL do return
	vulkan_image_barrier(
		cmd, image,
		{.COMPUTE_SHADER}, {.SHADER_WRITE},
		{.FRAGMENT_SHADER, .COMPUTE_SHADER}, {.SHADER_READ},
		layout^, .SHADER_READ_ONLY_OPTIMAL,
		{.COLOR}, 0, 1, 0, 1,
	)
	layout^ = .SHADER_READ_ONLY_OPTIMAL
}

@(private)
rtao_mesh_lod_valid :: proc(state: Rtao_Model_State, mesh_i: int, lod: u32) -> bool {
	if lod >= u32(ASSET_LOD_SLOTS) do return false
	idx := mesh_i * int(ASSET_LOD_SLOTS) + int(lod)
	if idx < 0 || idx >= len(state.meshes) do return false
	entry := state.meshes[idx]
	return entry.accel != {} && entry.primitive_count > 0
}

@(private)
rtao_resolve_mesh_lod :: proc(state: Rtao_Model_State, mesh_i: int, desired, lod_count: u32) -> u32 {
	if lod_count == 0 do return INVALID_INDEX
	lod := min(desired, lod_count - 1)
	if lod >= u32(ASSET_LOD_SLOTS) do lod = u32(ASSET_LOD_SLOTS) - 1
	for {
		if rtao_mesh_lod_valid(state, mesh_i, lod) do return lod
		if lod == 0 do break
		lod -= 1
	}
	return INVALID_INDEX
}

@(private)
rtao_resolve_lod_for_mask :: proc(
	state: Rtao_Model_State,
	mesh_i: int,
	mask, desired, lod_count: u32,
) -> u32 {
	if lod_count == 0 do return INVALID_INDEX
	d := min(desired, lod_count - 1)
	if d >= u32(ASSET_LOD_SLOTS) do d = u32(ASSET_LOD_SLOTS) - 1
	for l := d + 1; l > 0; l -= 1 {
		idx := l - 1
		if (mask & (u32(1) << idx)) != 0 && rtao_mesh_lod_valid(state, mesh_i, idx) do return idx
	}
	limit := min(lod_count, u32(ASSET_LOD_SLOTS))
	for l := d + 1; l < limit; l += 1 {
		if (mask & (u32(1) << l)) != 0 && rtao_mesh_lod_valid(state, mesh_i, l) do return l
	}
	return INVALID_INDEX
}

@(private)
rtao_hash_mix :: proc(hash: u64, value: u64) -> u64 {
	return (hash ~ value) * 1099511628211
}

@(private)
rtao_generate_tlas_instances :: proc(
	st: ^Rtao_State,
	slot: int,
) -> (count: u32, overflow: bool, selection_sig: u64) {
	gpu := &BF_GPU_STATE.module.gpu
	scene := &BF_GPU_STATE.module.scene
	buf := &st.tlas_instances_buffer[slot]
	st.generated_lod_instances = {}
	if buf.mapped == nil do return 0, false, 0
	capacity := st.tlas_capacity

	screen_w := f32(1)
	screen_h := f32(1)
	if extent := vulkan_traditional_render_extent(); extent.width > 0 && extent.height > 0 {
		screen_w = f32(extent.width)
		screen_h = f32(extent.height)
	} else {
		screen_w = BF_GPU_STATE.module.frame_ctx.frame_ctx.screen_width
		screen_h = BF_GPU_STATE.module.frame_ctx.frame_ctx.screen_height
		if screen_w <= 0 do screen_w = 1920
		if screen_h <= 0 do screen_h = 1080
	}

	active_camera: ^Gpu_Camera = nil
	if gpu.frame_active_camera != INVALID_INDEX &&
	   int(gpu.frame_active_camera) < len(gpu.cameras.data) {
		active_camera = &gpu.cameras.data[gpu.frame_active_camera]
	}
	use_camera := active_camera != nil
	eye: mth.Vec3
	if use_camera {
		eye = mth.Vec3{active_camera.eye.x, active_camera.eye.y, active_camera.eye.z}
	}
	force_lod0 := force_lod0_enabled()
	lod_count_setting := lod_select_threshold_count(gpu.settings.lod_count)
	skip_foliage := rtao_skip_foliage_enabled()

	hash: u64 = 14695981039346656037
	for slot_i in 0 ..< len(scene.instances) {
		if count >= capacity {
			overflow = true
			break
		}
		instance := scene.instances[slot_i]
		if .Live not_in instance.flags || .Pending_Asset in instance.flags do continue
		model_id := instance.gpu_model
		if model_id == GPU_MODEL_INVALID do continue
		state, has_state := st.models[model_id]
		if !has_state || state.meshes == nil do continue
		if slot_i >= len(gpu.transforms.data) do continue
		entity_world := gpu.transforms.data[slot_i].transform

		alloc_index := int(u32(model_id)) - 1
		if alloc_index < 0 || alloc_index >= len(gpu.model_allocations.data) do continue
		model_alloc := gpu.model_allocations.data[alloc_index]
		if model_alloc.max_instances == 0 do continue
		if instance_proxy_mode(gpu, u32(model_id), model_alloc, entity_world) != 0 do continue

		mesh_count := min(int(state.mesh_count), len(state.meshes) / int(ASSET_LOD_SLOTS))
		if mesh_count <= 0 do continue

		sx := math.sqrt(entity_world[0] * entity_world[0] + entity_world[1] * entity_world[1] + entity_world[2] * entity_world[2])
		sy := math.sqrt(entity_world[4] * entity_world[4] + entity_world[5] * entity_world[5] + entity_world[6] * entity_world[6])
		sz := math.sqrt(entity_world[8] * entity_world[8] + entity_world[9] * entity_world[9] + entity_world[10] * entity_world[10])
		instance_scale := max(sx, max(sy, sz))

		lod_count := lod_count_setting
		if model_alloc.lod_count > 0 && model_alloc.lod_count < lod_count do lod_count = model_alloc.lod_count
		if lod_count == 0 do lod_count = 1

		cpu_base := INVALID_INDEX
		if alloc_index < len(gpu.model_instance_bases) {
			cpu_base = gpu.model_instance_bases[alloc_index]
		}
		instance_bounds := Culling_Bounds{}
		if slot_i < len(gpu.culling) do instance_bounds = gpu.culling[slot_i].bounds

		collider_base := int(model_alloc.mesh_alloc_offset) / int(ASSET_LOD_SLOTS)
		for mesh_i in 0 ..< mesh_count {
			mesh_slot := int(model_alloc.mesh_alloc_offset) + mesh_i * int(ASSET_LOD_SLOTS)
			if mesh_slot + int(ASSET_LOD_SLOTS) > len(gpu.mesh_allocations.data) do break
			if skip_foliage {
				sc := gpu.mesh_allocations.data[mesh_slot].shadow_class
				skip_mask := SHADOW_CASTER_CLASS_LEAF | SHADOW_CASTER_CLASS_FROND |
					SHADOW_CASTER_CLASS_CLUSTER_PROXY | SHADOW_CASTER_CLASS_NO_CAST
				if (sc & skip_mask) != 0 do continue
			}

			world_center := instance_bounds.centre
			world_radius := instance_bounds.radius
			lod_local_radius := world_radius
			if collider_index := collider_base + mesh_i; collider_index < len(gpu.mesh_colliders) {
				local := gpu.mesh_colliders[collider_index]
				lod_local_radius = local.radius
				world_center = mat4_transform_point(entity_world, local.center)
				world_radius = local.radius * instance_scale
			}

			dx := world_center.x - eye.x
			dy := world_center.y - eye.y
			dz := world_center.z - eye.z
			camera_distance := math.sqrt(dx * dx + dy * dy + dz * dz) * (use_camera ? 1.0 : 0.0)
			if model_alloc.cull_distance > 0 && camera_distance > model_alloc.cull_distance do continue

			mesh_lod := cpu_bridge_select_lod(
				gpu, model_alloc, mesh_slot, world_center, world_radius,
				lod_local_radius, camera_distance, active_camera,
				screen_w, screen_h, lod_count, force_lod0,
			)
			mesh_lod = rtao_resolve_mesh_lod(state, mesh_i, mesh_lod, lod_count)

			if cpu_base != INVALID_INDEX {
				slice_lod_count := min(lod_count, u32(ASSET_LOD_SLOTS))
				for slice_lod in 0 ..< slice_lod_count {
					slice := gpu.mesh_allocations.data[mesh_slot + int(slice_lod)]
					if slice.instance_count == 0 do continue
					start := int(cpu_base) + int(slice.instance_start)
					if start >= len(gpu.cpu_mesh_instances) do continue
					limit := min(start + int(slice.instance_count), len(gpu.cpu_mesh_instances))
					for k in start ..< limit {
						placement := gpu.cpu_mesh_instances[k]
						mask := placement.lod_mask
						if (mask & (u32(1) << slice_lod)) == 0 do continue
						// Each placement is duplicated across the LOD slices its mask
						// includes; emit it once from the lowest set bit.
						lowest: u32 = 0
						for (mask & (u32(1) << lowest)) == 0 do lowest += 1
						if lowest != slice_lod do continue

						single := (mask & (mask - 1)) == 0
						resolved_lod := mesh_lod
						if single {
							if mesh_lod == INVALID_INDEX || slice_lod != mesh_lod do continue
						} else {
							local_center := mth.Vec3{
								(placement.bounds_min[0] + placement.bounds_max[0]) * 0.5,
								(placement.bounds_min[1] + placement.bounds_max[1]) * 0.5,
								(placement.bounds_min[2] + placement.bounds_max[2]) * 0.5,
							}
							local_half := mth.Vec3{
								(placement.bounds_max[0] - placement.bounds_min[0]) * 0.5,
								(placement.bounds_max[1] - placement.bounds_min[1]) * 0.5,
								(placement.bounds_max[2] - placement.bounds_min[2]) * 0.5,
							}
							inst_center := mat4_transform_point(entity_world, local_center)
							inst_radius := mth.vec3_len(local_half) * instance_scale
							dx_i := inst_center.x - eye.x
							dy_i := inst_center.y - eye.y
							dz_i := inst_center.z - eye.z
							inst_distance := math.sqrt(dx_i * dx_i + dy_i * dy_i + dz_i * dz_i) * (use_camera ? 1.0 : 0.0)
							inst_lod := cpu_bridge_select_lod(
								gpu, model_alloc, mesh_slot, inst_center, inst_radius,
								inst_radius, inst_distance, active_camera,
								screen_w, screen_h, lod_count, force_lod0,
							)
							resolved_lod = rtao_resolve_lod_for_mask(state, mesh_i, mask, inst_lod, lod_count)
						}
						if resolved_lod == INVALID_INDEX do continue
						mesh_blas := state.meshes[mesh_i * int(ASSET_LOD_SLOTS) + int(resolved_lod)]
						if mesh_blas.accel == {} do continue
						if count >= capacity {
							overflow = true
							break
						}
						world := mat4_mul(entity_world, placement.transform)
						if !rtao_append_instance(buf, &count, capacity, world, mesh_blas.address) {
							overflow = true
							break
						}
						st.generated_lod_instances[resolved_lod] += 1
						hash = rtao_hash_mix(hash, u64(slot_i))
						hash = rtao_hash_mix(hash, u64(mesh_i))
						hash = rtao_hash_mix(hash, u64(resolved_lod))
					}
					if overflow && count >= capacity do break
				}
			} else {
				if mesh_lod == INVALID_INDEX do continue
				mesh_blas := state.meshes[mesh_i * int(ASSET_LOD_SLOTS) + int(mesh_lod)]
				if mesh_blas.accel == {} do continue
				if !rtao_append_instance(buf, &count, capacity, entity_world, mesh_blas.address) {
					overflow = true
				} else {
					st.generated_lod_instances[mesh_lod] += 1
				}
				hash = rtao_hash_mix(hash, u64(slot_i))
				hash = rtao_hash_mix(hash, u64(mesh_i))
				hash = rtao_hash_mix(hash, u64(mesh_lod))
			}
			if overflow && count >= capacity do break
		}
		if overflow && count >= capacity do break
	}
	if count > 0 {
		vulkan_buffer_host_flush(buf, 0, u64(count) * u64(size_of(vk.AccelerationStructureInstanceKHR)))
	}
	return count, overflow, hash
}

// Records BLAS builds for ready models, rebuilds the TLAS when needed, then runs
// the prepass / ray-query / filter compute chain. Returns false only when RTAO
// is not initialized so the caller can fall back to GTAO.
vulkan_rtao_record :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	settings: Post_Settings,
) -> bool {
	st := rtao_state()
	if !st.available || !st.set_valid || !st.pipelines_ready do return false
	if st.width == 0 || st.height == 0 do return false
	if cmd == {} || frame_ctx == nil do return false
	if gpu_low_tier() do return false

	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	if frame_addr == 0 do return false

	rtao_release_retired(st)

	gpu := &BF_GPU_STATE.module.gpu
	store := &BF_GPU_STATE.module.store
	scene := &BF_GPU_STATE.module.scene

	clear(&st.pending_builds)
	clear(&st.pending_geoms)
	clear(&st.pending_infos)
	clear(&st.pending_ranges)
	clear(&st.pending_range_ptrs)
	clear(&st.stale_model_keys)

	// Retire states whose model was evicted or replaced.
	for model_id, state in st.models {
		stale := int(u32(model_id)) >= len(store.models) ||
			store.models[u32(model_id)].rt_positions_addr == 0 ||
			store.models[u32(model_id)].rt_positions_addr != state.pos_addr
		if stale do append(&st.stale_model_keys, model_id)
	}
	for model_id in st.stale_model_keys {
		state, ok := st.models[model_id]
		if !ok do continue
		delete_key(&st.models, model_id)
		rtao_retire_model(st, state)
	}

	// Create BLAS states for ready models and queue builds for unbuilt ones.
	for model_index in 1 ..< len(store.models) {
		model_id := GPU_Model_ID(model_index)
		model := &store.models[model_index]
		if model.rt_positions_addr == 0 do continue
		if model_index >= len(gpu.model_addresses.data) do continue
		addr := &gpu.model_addresses.data[model_index]
		if addr.is_ready == 0 || addr.indices == 0 || addr.vertex_count == 0 do continue

		state, exists := st.models[model_id]
		if exists {
			if state.pos_addr != model.rt_positions_addr ||
			   state.index_addr != addr.indices ||
			   state.vertex_count != addr.vertex_count ||
			   state.mesh_count != model.meshes_count {
				delete_key(&st.models, model_id)
				rtao_retire_model(st, state)
				exists = false
			}
		}
		if !exists {
			created, ok := rtao_create_model_state(store, gpu, model_id)
			if !ok {
				if !st.no_geometry_logged {
					st.no_geometry_logged = true
					fmt.printfln("[BF_GPU/Vulkan] RTAO: model %d has no traceable geometry", model_id)
				}
				continue
			}
			st.models[model_id] = created
			st.blas_count += created.blas_count
			st.blas_bytes += created.blas_bytes
			state = created
		}
		if !state.built {
			rtao_collect_pending_builds(st, state)
		}
	}

	dirty := rtao_tlas_dirty(st)

	active_camera: ^Gpu_Camera = nil
	if gpu.frame_active_camera != INVALID_INDEX &&
	   int(gpu.frame_active_camera) < len(gpu.cameras.data) {
		active_camera = &gpu.cameras.data[gpu.frame_active_camera]
	}
	screen_w := f32(1)
	screen_h := f32(1)
	if extent := vulkan_traditional_render_extent(); extent.width > 0 && extent.height > 0 {
		screen_w = f32(extent.width)
		screen_h = f32(extent.height)
	} else {
		screen_w = BF_GPU_STATE.module.frame_ctx.frame_ctx.screen_width
		screen_h = BF_GPU_STATE.module.frame_ctx.frame_ctx.screen_height
		if screen_w <= 0 do screen_w = 1920
		if screen_h <= 0 do screen_h = 1080
	}
	lod_key := cpu_bridge_key(
		gpu, scene, active_camera, screen_w, screen_h,
		gpu.settings.lod_bias, lod_select_threshold_count(gpu.settings.lod_count),
		force_lod0_enabled(),
	)
	lod_changed := !st.lod_key_valid || st.lod_key != lod_key

	instance_count: u32 = 0
	tlas_build_needed := false
	generated := false
	selection_sig: u64
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if dirty || lod_changed {
		overflow: bool
		instance_count, overflow, selection_sig = rtao_generate_tlas_instances(st, slot)
		generated = true
		selection_changed := !st.lod_signature_valid || selection_sig != st.last_lod_signature
		tlas_build_needed = instance_count > 0 && (dirty || selection_changed)
		if overflow && !st.tlas_overflow_logged {
			st.tlas_overflow_logged = true
			fmt.printfln("[BF_GPU/Vulkan] RTAO: TLAS capped at %d instances", st.tlas_capacity)
		}
	}

	total_scratch: u64 = 0
	for pending in st.pending_builds {
		total_scratch = align_up_u64(total_scratch, st.scratch_alignment)
		total_scratch += u64(pending.scratch_size)
	}
	if tlas_build_needed {
		total_scratch = align_up_u64(total_scratch, st.scratch_alignment)
		total_scratch += u64(st.tlas_scratch_size)
	}

	builds_recorded := false
	tlas_recorded := false
	if total_scratch > 0 && rtao_ensure_scratch(st, vk.DeviceSize(total_scratch)) {
		scratch_addr := u64(st.build_scratch.device_address)
		scratch_cursor: u64 = 0

		if len(st.pending_builds) > 0 {
			for pending in st.pending_builds {
				append(&st.pending_geoms, rtao_geometry_triangles(
					pending.vertex_data,
					pending.max_vertex,
					pending.index_data,
					pending.primitive_count,
				))
				append(&st.pending_ranges, vk.AccelerationStructureBuildRangeInfoKHR {
					primitiveCount = pending.primitive_count,
				})
			}
			for pending, i in st.pending_builds {
				offset := align_up_u64(scratch_cursor, st.scratch_alignment)
				scratch_cursor = offset + u64(pending.scratch_size)
				append(&st.pending_infos, vk.AccelerationStructureBuildGeometryInfoKHR {
					sType                    = .ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
					type                     = .BOTTOM_LEVEL,
					flags                    = {.PREFER_FAST_TRACE},
					mode                     = .BUILD,
					dstAccelerationStructure = pending.dst,
					geometryCount            = 1,
					pGeometries              = cast([^]vk.AccelerationStructureGeometryKHR)&st.pending_geoms[i],
					scratchData              = vk.DeviceOrHostAddressKHR {
						deviceAddress = vk.DeviceAddress(scratch_addr + offset),
					},
				})
			}
			for i in 0 ..< len(st.pending_ranges) {
				append(&st.pending_range_ptrs, &st.pending_ranges[i])
			}
			vk.CmdBuildAccelerationStructuresKHR(
				cmd,
				u32(len(st.pending_infos)),
				raw_data(st.pending_infos),
				cast(^[^]vk.AccelerationStructureBuildRangeInfoKHR)raw_data(st.pending_range_ptrs),
			)
			for pending in st.pending_builds {
				state := st.models[pending.model_id]
				if !state.built {
					state.built = true
					st.models[pending.model_id] = state
				}
			}
			builds_recorded = true
		}

		if tlas_build_needed {
			offset := align_up_u64(scratch_cursor, st.scratch_alignment)
			if builds_recorded {
				rtao_acceleration_barrier(
					cmd,
					{.ACCELERATION_STRUCTURE_BUILD_KHR},
					{.ACCELERATION_STRUCTURE_READ_KHR, .ACCELERATION_STRUCTURE_WRITE_KHR},
				)
			}
			instance_addr := st.tlas_instances_buffer[slot].device_address
			tlas_geom := rtao_geometry_instances(u64(instance_addr))
			tlas_info := vk.AccelerationStructureBuildGeometryInfoKHR {
				sType                    = .ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
				type                     = .TOP_LEVEL,
				flags                    = {.PREFER_FAST_TRACE},
				mode                     = .BUILD,
				dstAccelerationStructure = st.tlas,
				geometryCount            = 1,
				pGeometries              = cast([^]vk.AccelerationStructureGeometryKHR)&tlas_geom,
				scratchData              = vk.DeviceOrHostAddressKHR {
					deviceAddress = vk.DeviceAddress(scratch_addr + offset),
				},
			}
			tlas_range := vk.AccelerationStructureBuildRangeInfoKHR {
				primitiveCount = instance_count,
			}
			range_ptr: [^]vk.AccelerationStructureBuildRangeInfoKHR =
				cast([^]vk.AccelerationStructureBuildRangeInfoKHR)&tlas_range
			vk.CmdBuildAccelerationStructuresKHR(
				cmd, 1, cast([^]vk.AccelerationStructureBuildGeometryInfoKHR)&tlas_info, &range_ptr,
			)
			st.tlas_built = true
			st.tlas_instances = instance_count
			st.tlas_lod_instances = st.generated_lod_instances
			st.tlas_builds += 1
			tlas_recorded = true
			rtao_acceleration_barrier(cmd, {.COMPUTE_SHADER}, {.ACCELERATION_STRUCTURE_READ_KHR})
			if !st.tlas_logged {
				st.tlas_logged = true
				fmt.printfln("[BF_GPU/Vulkan] RTAO TLAS built: instances=%d models=%d", instance_count, len(st.models))
			}
		}
	}

	if generated && !(tlas_build_needed && !tlas_recorded) {
		st.lod_key = lod_key
		st.lod_key_valid = true
		if tlas_build_needed {
			st.last_lod_signature = selection_sig
			st.lod_signature_valid = true
		}
		if instance_count == 0 {
			st.tlas_built = false
			st.tlas_instances = 0
			st.tlas_lod_instances = {}
		}
	}

	if dirty && (total_scratch == 0 || builds_recorded || tlas_recorded) {
		st.last_transform_epoch = scene.transform_epoch
		st.last_geometry_revision = store.geometry_revision
		st.last_live_count = scene.live_count
		st.tlas_built = tlas_build_needed && tlas_recorded
	} else if dirty && total_scratch > 0 && !tlas_recorded {
		// Scratch allocation / build failed; keep the previous TLAS and retry
		// on a later frame.
	}

	// Order the previous frame's composite / compute reads before this frame's
	// writes, like CORTAO.
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.FRAGMENT_SHADER, .COMPUTE_SHADER},
		srcAccessMask = {.SHADER_READ, .SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)

	rtao_transition_general(cmd, st.packed_image.image, &st.packed_layout)
	rtao_transition_general(cmd, st.raw_ao.image, &st.raw_ao.layout)
	rtao_transition_general(cmd, st.ao_out.image, &st.ao_out.layout)

	pipeline_prepass, layout_prepass := vulkan_pipeline_vk(st.pipeline_prepass)
	pipeline_main, layout_main := vulkan_pipeline_vk(st.pipeline_main)
	pipeline_filter, layout_filter := vulkan_pipeline_vk(st.pipeline_filter)
	if pipeline_prepass == {} || pipeline_main == {} || pipeline_filter == {} ||
	   layout_prepass == {} || layout_main == {} || layout_filter == {} {
		return false
	}
	sets := [1]vk.DescriptorSet{st.set}

	pc_pre := PC_Rtao_Prepass {
		frame_global_context_buffer_addr = frame_addr,
		width                            = st.width,
		height                           = st.height,
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline_prepass)
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout_prepass, 0, 1, &sets[0])
	vk.CmdPushConstants(cmd, layout_prepass, {.COMPUTE}, 0, u32(size_of(pc_pre)), transmute([^]u8)&pc_pre)
	vk.CmdDispatch(cmd, (st.width + 7) / 8, (st.height + 7) / 8, 1)
	post_chain_compute_barrier(cmd)

	pc_main := PC_Rtao_Main {
		frame_global_context_buffer_addr = frame_addr,
		radius                           = settings.ao_radius,
		intensity                        = settings.ao_intensity,
		power                            = settings.ao_power,
		width                            = st.trace_width,
		height                           = st.trace_height,
		tlas_valid                       = st.tlas_built ? u32(1) : u32(0),
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline_main)
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout_main, 0, 1, &sets[0])
	vk.CmdPushConstants(cmd, layout_main, {.COMPUTE}, 0, u32(size_of(pc_main)), transmute([^]u8)&pc_main)
	vk.CmdDispatch(cmd, (st.trace_width + 15) / 16, (st.trace_height + 15) / 16, 1)
	post_chain_compute_barrier(cmd)

	pc_filter := PC_Rtao_Filter {
		width              = st.width,
		height             = st.height,
		depth_sensitivity  = RTAO_FILTER_DEPTH_SENSITIVITY,
		normal_sensitivity = RTAO_FILTER_NORMAL_SENSITIVITY,
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline_filter)
	vulkan_descriptor_bind_classic_sets(cmd, .COMPUTE, layout_filter, 0, 1, &sets[0])
	vk.CmdPushConstants(cmd, layout_filter, {.COMPUTE}, 0, u32(size_of(pc_filter)), transmute([^]u8)&pc_filter)
	vk.CmdDispatch(cmd, (st.width + 7) / 8, (st.height + 7) / 8, 1)

	rtao_transition_sampled(cmd, st.raw_ao.image, &st.raw_ao.layout)
	rtao_transition_sampled(cmd, st.ao_out.image, &st.ao_out.layout)
	return true
}
