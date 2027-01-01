

#+feature dynamic-literals
package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:fmt"
import "core:log"
import "core:mem"
import "core:os"
import "core:sort"
import vk "vendor:vulkan"


// Vulkan_Buffer is the backend-side handle reached through VULKAN_BUFFER_MAP.
// arena != nil is a suballocation of arena.buffer at arena_offset; destroy
// calls gpu_arena_free instead of vma.DestroyBuffer.
Vulkan_Buffer :: struct {
	buffer:         vk.Buffer,
	allocation:     vma.Allocation,
	size:           vk.DeviceSize,
	device_address: vk.DeviceAddress,
	// Host mapping for UMA direct uploads; nil on discrete or for arena handles
	// (which use arena.mapped).
	mapped:         rawptr,
	// Host-side usage for upload attribution in diagnostics; zero if none.
	usage_flags:    Gpu_Buffer_Usage,
	// Arena backref (nil when this owns its own VkBuffer).
	arena:          ^GPU_Arena,
	arena_offset:   vk.DeviceSize,
	arena_size:     vk.DeviceSize,
}

// Integrated GPUs share memory with the host, so newly allocated GPU_ONLY
// buffers can be host-visible and mapped to let fresh asset/arena ranges skip
// the staging copy. BF_GPU_UMA_DIRECT=0 disables it for A/B runs.
@(private)
UMA_DIRECT_ENV_READ: bool
@(private)
UMA_DIRECT_DISABLED: bool
@(private)
UMA_DIRECT_WRITE_LOGGED: bool

// One-time log so a runtime session can confirm the direct path was exercised.
// fmt rather than log: upload runs on a DAG worker whose context.logger is silent.
vulkan_uma_direct_write_note :: proc(bytes: u64) {
	if UMA_DIRECT_WRITE_LOGGED do return
	UMA_DIRECT_WRITE_LOGGED = true
	fmt.printfln("[BF_GPU/UMA] direct host upload active (first write: %d bytes)", bytes)
}

vulkan_uma_direct_uploads :: proc() -> bool {
	if !BF_GPU_STATE.vulkan.integrated_gpu do return false
	if !UMA_DIRECT_ENV_READ {
		UMA_DIRECT_ENV_READ = true
		env := os.get_env_alloc("BF_GPU_UMA_DIRECT", context.temp_allocator)
		switch string(env) {
		case "0", "off", "false":
			UMA_DIRECT_DISABLED = true
		}

	}
	return !UMA_DIRECT_DISABLED
}

// Returns a CPU pointer to [offset, offset+size) inside a mapped allocation, or
// nil when the range is not directly host-writable.
vulkan_buffer_host_ptr :: proc(entry: ^Vulkan_Buffer, offset, size: u64) -> rawptr {
	if entry == nil do return nil
	base: rawptr
	limit: u64
	if entry.arena != nil {
		if entry.arena.mapped == nil do return nil
		base = rawptr(uintptr(entry.arena.mapped) + uintptr(entry.arena_offset))
		limit = u64(entry.arena_size)
	} else {
		if entry.mapped == nil do return nil
		base = entry.mapped
		limit = u64(entry.size)
	}
	if offset > limit || size > limit - offset do return nil
	return rawptr(uintptr(base) + uintptr(offset))
}

// Publishes a host write into a mapped allocation. No-op for coherent memory.
vulkan_buffer_host_flush :: proc(entry: ^Vulkan_Buffer, offset, size: u64) {
	if entry == nil || entry.allocation == nil || size == 0 do return
	if BF_GPU_STATE.vulkan.allocator == nil do return
	base: u64 = 0
	if entry.arena != nil do base = u64(entry.arena_offset)
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		entry.allocation,
		vk.DeviceSize(base + offset),
		vk.DeviceSize(size),
	)
}

Gpu_Buffer_Description :: struct {
	size:         vk.DeviceSize,
	capacity:     u64,
	stride:       u32,
	usage:        vk.BufferUsageFlags,
	memory_usage: vma.MemoryUsage,
}

// Per-kind stride + initial capacity. .stride must match the shader-side
// buffer_reference declarations (tests_scene_upload.odin checks parity).

@(private)
VULKAN_BUFFER_LAYOUT: map[Gpu_Buffer_Kind]Gpu_Buffer_Description

@(private = "file")
vulkan_buffer_layout_validate :: proc() -> bool {
	ok := true
	for i in 0 ..< int(Gpu_Buffer_Kind.COUNT) {
		kind := Gpu_Buffer_Kind(i)
		desc, found := VULKAN_BUFFER_LAYOUT[kind]
		if !found || desc.stride == 0 {
			log.errorf("[BF_GPU/Vulkan] missing buffer layout entry for %v", kind)
			ok = false
		}
	}
	return ok
}

@(private)
vulkan_buffer_layout_init :: proc() {
	// Re-init safe: clears storage so dynamic-literal assignment doesn't leak.
	clear(&VULKAN_BUFFER_LAYOUT)
	VULKAN_BUFFER_LAYOUT = {
		// Pre-sized to Scene.odin's STREAM_* floors. Mid-stream growth reallocates
		// and invalidates the other frame slot's device address.
		.Global_Instance_Index                  = {capacity = 1_048_576, stride = 4},
		.Global_Instance_Meta                   = {capacity = 1_048_576, stride = size_of(Gpu_Instance_Meta)},
		.Global_Indirect_Command                = {capacity = 65_536, stride = size_of(GPU_Indirect_Command)},
		.Global_Indirect_Command_Descriptor     = {capacity = 65_536, stride = size_of(Gpu_Mesh_Draw_Descriptor)},
		.Global_Meshlet_Indirect_Command        = {capacity = 4_096, stride = size_of(GPU_Meshlet_Indirect_Command)},
		.Global_Meshlet_Draw_Descriptor         = {capacity = 4_096, stride = size_of(Gpu_Mesh_Draw_Descriptor)},
		.Global_Draw_Count                      = {capacity = 1,    stride = 4},

		.Global_Model_Allocation                = {capacity = 16_384, stride = size_of(Gpu_Model_Allocation)},
		.Global_Mesh_Allocation                 = {capacity = 65_536, stride = size_of(Gpu_Mesh_Allocation)},

		.Global_Compact_Indirect_Command        = {capacity = 131_072, stride = size_of(GPU_Indirect_Command)},
		// Main compact descriptors occupy [0, SHADOW_COMPACT_DESCRIPTOR_BASE);
		// shadow compact descriptors follow in the same buffer.
		.Global_Compact_Indirect_Command_Descriptor = {
			capacity = u64(SHADOW_COMPACT_DESCRIPTOR_BASE) + u64(SHADOW_COMPACT_CLASS_COUNT) * u64(SHADOW_COMPACT_CLASS_CAPACITY),
			stride   = 4,
		},
		.Global_Compact_Draw_Count              = {capacity = u64(COMPACT_DRAW_CLASS_COUNT), stride = 4},
		.Global_Shadow_Compact_Indirect_Command = {
			capacity = u64(SHADOW_COMPACT_CLASS_COUNT) * u64(SHADOW_COMPACT_CLASS_CAPACITY),
			stride   = size_of(GPU_Indirect_Command),
		},
		.Global_Shadow_Compact_Draw_Count       = {capacity = u64(SHADOW_COMPACT_CLASS_COUNT), stride = 4},
		// One per (mesh, material, lod, raster, pipeline, domain); a Bistro-scale
		// map has ~19k. Mid-stream resize corrupts in-flight GPU state.
		.Global_Draw_Group                      = {capacity = 65_536, stride = size_of(Gpu_Draw_Group)},

		.Camera_Visible_Index                  = {capacity = 64,   stride = 4},
		.Camera_Pool                            = {capacity = 16,   stride = size_of(Gpu_Camera)},
		.Camera_Sparse_Map                      = {capacity = 4096, stride = 4},

		.Transform_Pool                        = {capacity = 16_384, stride = size_of(Gpu_Transform_Component)},
		.Transform_Sparse_Map                   = {capacity = 65_536, stride = 4},
		.Transform_Model_Link                   = {capacity = 16_384, stride = size_of(Gpu_Transform_Model_Link)},
		.Foliage_Wind_Plant                     = {capacity = 16_384, stride = size_of(Gpu_Foliage_Wind_Plant)},

		.Static_Chunk_Data                      = {capacity = 256,  stride = size_of(Gpu_Static_Chunk)},
		.Static_Chunk_Visible_Index             = {capacity = 256,  stride = 4},
		.Static_Chunk_Count                     = {capacity = 1,    stride = 4},
		.Static_Chunk_Instance_Index            = {capacity = 65_536, stride = 4},
		.Static_Chunk_Claim                     = {capacity = 16_384, stride = 4},
		.Static_Chunk_Candidate_Index           = {capacity = 512,  stride = 4},

		.Model_Address                         = {capacity = 16_384, stride = size_of(Gpu_Model_Addresses)},
		.Model_Pool                             = {capacity = 16_384, stride = size_of(Gpu_Model_Component)},
		.Model_Sparse_Map                       = {capacity = 65_536, stride = 4},
		.Model_Count                           = {capacity = 1,    stride = 4},
		.Model_Visible_Index                    = {capacity = 16_384, stride = size_of(Gpu_Visible_Model)},

		.Animation_Address                     = {capacity = 64,   stride = size_of(Gpu_Animation_Addresses)},
		.Animation_Pool                         = {capacity = 64,   stride = size_of(Gpu_Animation_Component)},
		.Animation_Sparse_Map                   = {capacity = 4096, stride = 4},

		// Skin table and shared palette blocks. The palette holds one mat3x4 per
		// joint; the compute pass writes it and the vertex shader reads it
		// through each model entry's palette address.
		.Skin_Model                             = {capacity = 64,   stride = size_of(Gpu_Skin_Model)},
		.Skin_Palette                           = {capacity = 4096, stride = size_of(Gpu_Skin_Palette)},
		.Skin_Clip                              = {capacity = 256,  stride = size_of(Gpu_Skin_Clip)},
		.Skin_Instance                          = {capacity = 4096, stride = size_of(Gpu_Skin_Instance)},
		.Skin_Instance_Sparse_Map               = {capacity = 4096, stride = 4},
		.Skin_Slot_List                         = {capacity = 4096, stride = 4},
		.Anim_Params                            = {capacity = 4096, stride = size_of(Gpu_Anim_Params)},
		.Anim_Graph                             = {capacity = 64,   stride = size_of(Gpu_Anim_Graph)},
		.Anim_State_Input                       = {capacity = 4096, stride = size_of(Gpu_Anim_State_Input)},
		.Anim_Runtime_State                     = {capacity = 4096, stride = size_of(Gpu_Anim_Runtime_State)},

		// Rig graph command lists, chain bones and per-slot pose blocks. The
		// GPU pose pass writes Rig_Bone_Pose; cpu_required graphs upload
		// Rig_CPU_Pose and physics bodies / query results enter compactly.
		.Rig_Graph                              = {capacity = 64,   stride = size_of(Gpu_Rig_Graph)},
		.Rig_Chain_Bones                        = {capacity = 4096, stride = 4},
		.Rig_Instance                           = {capacity = 4096, stride = size_of(Gpu_Rig_Instance)},
		.Rig_Bone_Pose                          = {capacity = 4096, stride = size_of(Gpu_Bone_Pose)},
		.Rig_CPU_Pose                           = {capacity = 4096, stride = size_of(Gpu_Bone_Pose)},
		.Rig_Physics_Body                       = {capacity = 4096, stride = size_of(Gpu_Rig_Physics_Body)},
		.Rig_Query_Result                       = {capacity = 1024, stride = size_of(Gpu_Rig_Query_Result)},

		// Material / pipeline lookup get one entry per (model, mesh); ~21k meshes
		// in a Bistro-scale map.
		.Material_Pool                          = {capacity = 4096, stride = size_of(Gpu_Material)},
		.Material_Lookup                        = {capacity = 65_536, stride = 4},
		.Pipeline_Lookup                        = {capacity = 65_536, stride = 4},

		// Forward+ lights; 64-byte structs keep the std430 array stride 16-byte aligned.
		.Direction_Light_Pool                   = {capacity = 64,   stride = size_of(Gpu_Directional_Light)},
		.Point_Light_Pool                       = {capacity = 256,  stride = size_of(Gpu_Point_Light)},
		.Spot_Light_Pool                        = {capacity = 256,  stride = size_of(Gpu_Spot_Light)},
		.Light_Sparse_Map                       = {capacity = 4096, stride = 4},
		// Emitter pool is host-uploaded; instance/indirect buffers are GPU-written
		// by the simulation pass.
		.Particle_Emitter_Pool                  = {capacity = 64, stride = size_of(Gpu_Particle_Emitter)},
		.Particle_Instance                      = {capacity = PARTICLE_INSTANCE_CAPACITY, stride = size_of(Gpu_Particle_Instance)},
		.Particle_Indirect                      = {capacity = 2, stride = size_of(Gpu_Particle_Draw_Command)},
		// Clustered Forward+: one range entry per (tile, depth slice). Index pools
		// are sized by per-cluster factors so dense clusters can exceed their
		// share; upload pass grows them on viewport change. 8192 tiles x 16
		// slices covers 1920x1080 (120x68).
		.Forward_Plus_Cluster_Range           = {capacity = 8192 * 16, stride = size_of(Gpu_Cluster_Light_Range)},
		.Forward_Plus_Cluster_Point_Indices   = {capacity = 8192 * 16 * u64(FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR), stride = 4},
		.Forward_Plus_Cluster_Spot_Indices    = {capacity = 8192 * 16 * u64(FORWARD_PLUS_CLUSTER_SPOT_LIST_FACTOR),  stride = 4},
		.Forward_Plus_Overflow_Count          = {capacity = 1,    stride = 4},
		.Forward_Plus_Cluster_Total_Count     = {capacity = 2,    stride = 4},

		.Scene_AABB                             = {capacity = 1,    stride = size_of(Gpu_Scene_AABB)},

		.Morton_Keys                            = {capacity = 65_536, stride = 8}, // uvec2 (key, dense index)
		.Morton_Values                          = {capacity = 1,    stride = 4}, // compaction counter
		.Morton_Chunk_Data                      = {capacity = 128,  stride = size_of(Gpu_Static_Chunk)},
		.Morton_Chunk_Indirect_Dispatch         = {capacity = 1,    stride = 12},
		.Morton_Chunk_Indirect_Draw             = {capacity = 128,  stride = size_of(GPU_Indirect_Command)},
		.Morton_Chunk_Visible_Indirect_Dispatch = {capacity = 1,    stride = 12},
		.Morton_Chunk_Visible_Index             = {capacity = 128,  stride = 4},
		.Morton_Chunk_Transforms_Index          = {capacity = 65_536, stride = 4},

		.Frame_Global_Context                   = {capacity = 1, stride = size_of(Gpu_Frame_Global_Context)},
		.Extension_View_Frame_Context          = {capacity = 1, stride = size_of(Gpu_Frame_Global_Context)},

		// Post chain: 256 luminance bins plus sample counter; one exposure state.
		.Exposure_Histogram                     = {capacity = 257, stride = 4},
		.Exposure_State                         = {capacity = 1, stride = 16},
	}
	if !vulkan_buffer_layout_validate() {
		assert(false)
	}
}

// Missing kinds fall back to 4-byte scratch so a new enum entry is still usable.
gpu_buffer_descriptions :: proc(kind: Gpu_Buffer_Kind) -> Gpu_Buffer_Description {
	desc, ok := VULKAN_BUFFER_LAYOUT[kind]
	if !ok || desc.stride == 0 {
		desc = Gpu_Buffer_Description{capacity = 16, stride = 4}
	}
	desc.size = vk.DeviceSize(desc.capacity * u64(desc.stride))
	return desc
}

// Allocates a power-of-two capacity buffer for `kind` and returns it with the
// rounded capacity. Caller swaps VULKAN_BUFFER_MAP / frame.buffers and retires
// the old buffer through the deferred queue.
vulkan_resize_buffer :: proc(kind: Gpu_Buffer_Kind, new_capacity: u64) -> (Vulkan_Buffer, u64, bool) {
	if !BF_GPU_STATE.vulkan.initialized || BF_GPU_STATE.vulkan.allocator == nil do return {}, 0, false
	desc := gpu_buffer_descriptions(kind)
	stride := u64(desc.stride)
	if stride == 0 do stride = 4

	capacity := max(new_capacity, 16)
	p: u64 = 1
	for p < capacity do p <<= 1
	capacity = p

	new_size := vk.DeviceSize(capacity * stride)
	if msg := vulkan_validate_buffer_size(kind, u64(new_size), desc.stride); msg != "" {
		log.errorf("[BF_GPU/Vulkan] resize_buffer rejected: %s", msg)
		return {}, 0, false
	}

	vbuf, ok := vulkan_create_buffer(
		new_size,
		vulkan_persistent_buffer_usage(kind),
		.GPU_ONLY,
	)
	if !ok do return {}, 0, false

	return vbuf, capacity, true
}

// init creates every per-kind buffer and populates the frame address mirror;
// destroy releases them (vkDeviceWaitIdle already issued).

// Dirty_Range is a half-open element range [first, last) inside a pool; the
// upload path records one vkCmdCopyBuffer per range.
Dirty_Range :: struct {
	first: u32, // inclusive element index
	last:  u32, // exclusive element index
}

// Per-pool upload cursor. Host copy writes [0, dense_used); first upload copies
// the full range, later uploads touch dirty slots / entities plus the grown
// tail [last_uploaded_to, dense_used). Resize resets the cursor.
// dirty_slots is for Transform_Pool / Model_Pool; dirty_entities for sparse maps.
@(private)
Vulkan_Upload_Cursor :: struct {
	dense_used:      u32,
	capacity:        u64, // == frame.buffers[kind].capacity
	last_uploaded_to: u32, // exclusive
	// Compared against GPU_Scene.kind_revision[kind] to skip unchanged
	// static / streaming copies. ~0 forces the first upload.
	revision:        u64,
	dirty_slots:     [dynamic]u32,
	dirty_entities:  [dynamic]u32,
	// Host-marked ranges (chunk mirrors and other array pools).
	dirty_ranges:    [dynamic]Dirty_Range,
	ranges:          [dynamic]Dirty_Range, // diagnostics
	// Reused per-upload scratch so the hot path doesn't allocate per pool per frame.
	scratch_ranges:  [dynamic]Dirty_Range,
	bytes:           u64, // diagnostics
	copies:          u32, // vkCmdCopyBuffer calls (diagnostics)
	// Last host bytes copied for a Per_Frame kind; unchanged pools skip the
	// staging copy + barrier. Invalidated on resize and by vulkan_reset_dirty.
	last_upload:        [dynamic]u8,
	last_upload_stride: u32,
}


// Must stay in lockstep with frame_context_swap_slot_buffers so each cursor
// describes the physical buffer it belongs to.
vulkan_upload_swap_slot_cursors :: proc() {
	for kind in Gpu_Buffer_Kind {
		if kind == .COUNT {break}
		if !gpu_buffer_is_per_slot(kind) || !persistent_buffers_double_buffered() do continue
		BF_GPU_STATE.vulkan.upload_cursors[kind], BF_GPU_STATE.vulkan.upload_cursors_other[kind] =
			BF_GPU_STATE.vulkan.upload_cursors_other[kind], BF_GPU_STATE.vulkan.upload_cursors[kind]
	}
}

// Invariant: after each upload last_uploaded_to <= dense_used.
@(private)
vulkan_persistent_buffer_usage :: proc(kind: Gpu_Buffer_Kind) -> vk.BufferUsageFlags {
	usage := vk.BufferUsageFlags{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .TRANSFER_DST, .TRANSFER_SRC}
	#partial switch kind {
	case .Global_Indirect_Command,
	     .Global_Meshlet_Indirect_Command,
	     .Global_Draw_Count,
	     .Global_Compact_Indirect_Command,
	     .Global_Compact_Draw_Count,
	     .Global_Shadow_Compact_Indirect_Command,
	     .Global_Shadow_Compact_Draw_Count,
	     .Morton_Chunk_Indirect_Dispatch,
	     .Morton_Chunk_Indirect_Draw,
	     .Morton_Chunk_Visible_Indirect_Dispatch,
	     .Static_Chunk_Count,
	     .Model_Count,
	     .Particle_Indirect:
		usage += {.INDIRECT_BUFFER}
	case:
	}
	return usage
}

@(private)
vulkan_init_renderer_buffers :: proc(frame: ^Frame_Context_State) -> bool {
	if frame == nil do return false

	for kind in Gpu_Buffer_Kind {
		if kind == .COUNT {break}
		if !vulkan_create_persistent_buffer(kind, &frame.buffers[kind], &BF_GPU_STATE.vulkan.upload_cursors[kind]) {
			return false
		}
		if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
			if !vulkan_create_persistent_buffer(kind, &frame.buffers_other[kind], &BF_GPU_STATE.vulkan.upload_cursors_other[kind]) {
				return false
			}
		}
	}
	refresh_frame_addresses(frame)
	log.infof(
		"[BF_GPU/Vulkan] initialised %d persistent buffer kinds (%d physical buffers)",
		int(Gpu_Buffer_Kind.COUNT),
		vulkan_persistent_buffer_count(),
	)
	return true
}

// Called once per kind per frame slot at startup.
@(private)
vulkan_create_persistent_buffer :: proc(
	kind: Gpu_Buffer_Kind,
	entry_out: ^Gpu_Buffer_Entry,
	cursor_out: ^Vulkan_Upload_Cursor,
) -> bool {
	desc := gpu_buffer_descriptions(kind)

	// Shaders read these through buffer_reference (needs storage + device address).
	vbuf, ok := vulkan_create_buffer(
		desc.size,
		vulkan_persistent_buffer_usage(kind),
		.GPU_ONLY,
	)
	if !ok {
		log.errorf("[BF_GPU/Vulkan] failed creating persistent buffer %v", kind)
		return false
	}

	handle := Gpu_Buffer_Handle(VULKAN_BUFFER_NEXT_ID)
	VULKAN_BUFFER_NEXT_ID += 1
	entry := new(Vulkan_Buffer)
	entry^ = vbuf
	VULKAN_BUFFER_MAP[handle] = entry

	entry_out^ = Gpu_Buffer_Entry {
		handle      = handle,
		device_addr = u64(vbuf.device_address),
		size        = u64(desc.size),
		capacity    = desc.capacity,
		stride      = desc.stride,
	}
	cursor_out^ = Vulkan_Upload_Cursor {
		dense_used      = 0,
		capacity        = desc.capacity,
		last_uploaded_to= 0,
		revision        = ~u64(0), // force the first upload
		dirty_slots     = make([dynamic]u32, 0, 256, context.allocator),
		dirty_entities  = make([dynamic]u32, 0, 256, context.allocator),
		dirty_ranges    = make([dynamic]Dirty_Range, 0, 64, context.allocator),
		ranges          = make([dynamic]Dirty_Range, 0, 64, context.allocator),
		scratch_ranges  = make([dynamic]Dirty_Range, 0, 64, context.allocator),
		bytes           = 0,
		copies          = 0,
		last_upload     = make([dynamic]u8, 0, 0, context.allocator),
	}
	return true
}

@(private)
vulkan_persistent_buffer_count :: proc() -> int {
	count := 0
	for kind in Gpu_Buffer_Kind {
		if kind == .COUNT {break}
		count += (gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered()) ? 2 : 1
	}
	return count
}

vulkan_destroy_renderer_buffers :: proc(frame: ^Frame_Context_State) {
	// Reverse order so upload cursors can be cleared safely.
	for i := int(Gpu_Buffer_Kind.COUNT) - 1; i >= 0; i -= 1 {
		kind := Gpu_Buffer_Kind(i)
		entry_handle := frame.buffers[kind].handle
		if entry_handle == Gpu_Buffer_Handle(0) {continue}
		vulkan_backend_destroy_buffer(entry_handle)
		frame.buffers[kind] = {}
		cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
		delete(cursor.dirty_slots)
		delete(cursor.dirty_entities)
		delete(cursor.dirty_ranges)
		delete(cursor.ranges)
		delete(cursor.scratch_ranges)
		delete(cursor.last_upload)
		cursor^ = {}

		other_handle := frame.buffers_other[kind].handle
		if other_handle != Gpu_Buffer_Handle(0) {
			vulkan_backend_destroy_buffer(other_handle)
		}
		frame.buffers_other[kind] = {}
		other := &BF_GPU_STATE.vulkan.upload_cursors_other[kind]
		delete(other.dirty_slots)
		delete(other.dirty_entities)
		delete(other.ranges)
		delete(other.scratch_ranges)
		delete(other.last_upload)
		other^ = {}
	}
}

// Slot-indexed kinds only (Transform_Pool, Model_Pool).
vulkan_mark_slot_dirty :: proc(kind: Gpu_Buffer_Kind, slot: u32) {
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
	ensure_cursor_dirty_alloc(cursor)
	append(&cursor.dirty_slots, slot)
	// Per-slot kinds own two physical buffers, so the mark must reach both.
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &BF_GPU_STATE.vulkan.upload_cursors_other[kind]
		ensure_cursor_dirty_alloc(other)
		append(&other.dirty_slots, slot)
	}
}

// Marks [first, last) of an array pool; used by chunk mirrors where changed
// entries are contiguous but not addressed by slot or entity index.
vulkan_mark_range_dirty :: proc(kind: Gpu_Buffer_Kind, first, last: u32) {
	if first >= last do return
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
	ensure_cursor_dirty_alloc(cursor)
	append(&cursor.dirty_ranges, Dirty_Range{first = first, last = last})
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &BF_GPU_STATE.vulkan.upload_cursors_other[kind]
		ensure_cursor_dirty_alloc(other)
		append(&other.dirty_ranges, Dirty_Range{first = first, last = last})
	}
}

vulkan_mark_entity_dirty :: proc(kind: Gpu_Buffer_Kind, entity: u32) {
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
	ensure_cursor_dirty_alloc(cursor)
	append(&cursor.dirty_entities, entity)
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &BF_GPU_STATE.vulkan.upload_cursors_other[kind]
		ensure_cursor_dirty_alloc(other)
		append(&other.dirty_entities, entity)
	}
}

@(private = "file")
cursor_clear_dirty :: proc(cursor: ^Vulkan_Upload_Cursor) {
	clear(&cursor.dirty_slots)
	clear(&cursor.dirty_entities)
	clear(&cursor.dirty_ranges)
	clear(&cursor.ranges)
	cursor.bytes = 0
	cursor.copies = 0
}

// Install context.allocator on uninitialised dirty arrays (test paths / before
// vulkan_init) so the memory tracker sees matching allocator use.
@(private)
ensure_cursor_dirty_alloc :: proc(cursor: ^Vulkan_Upload_Cursor) {
	if cursor.dirty_slots.allocator.procedure == nil {
		cursor.dirty_slots.allocator = context.allocator
	}
	if cursor.dirty_entities.allocator.procedure == nil {
		cursor.dirty_entities.allocator = context.allocator
	}
	if cursor.dirty_ranges.allocator.procedure == nil {
		cursor.dirty_ranges.allocator = context.allocator
	}
	if cursor.ranges.allocator.procedure == nil {
		cursor.ranges.allocator = context.allocator
	}
	if cursor.scratch_ranges.allocator.procedure == nil {
		cursor.scratch_ranges.allocator = context.allocator
	}
}

// Drops the content mirror and resets the revision so the next upload copies all.
@(private)
upload_cache_invalidate :: proc(cursor: ^Vulkan_Upload_Cursor) {
	clear(&cursor.last_upload)
	cursor.last_upload_stride = 0
	cursor.revision = ~u64(0)
}

// Clears dirty marks without flushing; used by tests and wholesale repopulation.
vulkan_reset_dirty :: proc(kind: Gpu_Buffer_Kind) {
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
	clear(&cursor.dirty_slots)
	clear(&cursor.dirty_entities)
	clear(&cursor.dirty_ranges)
	clear(&cursor.ranges)
	cursor.bytes = 0
	cursor.copies = 0
	upload_cache_invalidate(cursor)
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &BF_GPU_STATE.vulkan.upload_cursors_other[kind]
		clear(&other.dirty_slots)
		clear(&other.dirty_entities)
		clear(&other.ranges)
		other.bytes = 0
		other.copies = 0
		upload_cache_invalidate(other)
	}
}


vulkan_last_upload_ranges :: proc(kind: Gpu_Buffer_Kind) -> []Dirty_Range {
	cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
	return cursor.ranges[:]
}


vulkan_last_upload_bytes :: proc(kind: Gpu_Buffer_Kind) -> u64 {
	return BF_GPU_STATE.vulkan.upload_cursors[kind].bytes
}

// Per-frame scene upload; command buffer must already be recording (vulkan_frame
// owns begin / end / submit).

// Zero per-kind telemetry so skipped kinds don't report last frame's bytes.
@(private)
vulkan_upload_begin_frame :: proc() {
	for kind in Gpu_Buffer_Kind {
		if kind == .COUNT do break
		cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
		cursor.bytes = 0
		cursor.copies = 0
	}
}

// Set while recording into the compute queue, whose barriers may not name
// graphics-only stages. The graphics submit's wait on compute_timeline
// publishes the writes instead.
@(private)
VULKAN_UPLOAD_COMPUTE_TARGET: bool

// Destination stage mask for an upload barrier on the queue currently recording.
@(private)
vulkan_upload_barrier_stages :: proc() -> vk.PipelineStageFlags2 {
	if VULKAN_UPLOAD_COMPUTE_TARGET {
		if BF_GPU_STATE.vulkan.ray_tracing_available {
			return {.COMPUTE_SHADER, .DRAW_INDIRECT, .ACCELERATION_STRUCTURE_BUILD_KHR}
		}
		return {.COMPUTE_SHADER, .DRAW_INDIRECT}
	}
	if BF_GPU_STATE.vulkan.ray_tracing_available {
		return {.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT, .ACCELERATION_STRUCTURE_BUILD_KHR}
	}
	return {.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT}
}

// Publishes transfer writes into a buffer to the shader / indirect stages.
@(private)
record_buffer_upload_barrier :: proc(
	cmd_buffer: vk.CommandBuffer,
	buffer: vk.Buffer,
	offset, size: vk.DeviceSize,
) {
	barrier := vk.BufferMemoryBarrier2 {
		sType               = .BUFFER_MEMORY_BARRIER_2,
		srcStageMask        = {.COPY},
		srcAccessMask       = {.TRANSFER_WRITE},
		dstStageMask        = vulkan_upload_barrier_stages(),
		dstAccessMask       = {.SHADER_READ, .INDIRECT_COMMAND_READ},
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		buffer              = buffer,
		offset              = offset,
		size                = size,
	}
	dep := vk.DependencyInfo {
		sType                    = .DEPENDENCY_INFO,
		bufferMemoryBarrierCount = 1,
		pBufferMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &dep)
}

// Copies data[0..count) into the persistent kind buffer per its Upload_Policy;
// false on resize failure.
vulkan_record_pool_upload :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	kind: Gpu_Buffer_Kind,
	data: rawptr,
	count: u32,
	stride: u32,
) -> bool {
	if cmd_buffer == nil || data == nil || count == 0 || stride == 0 do return true
	if frame == nil do return false

	cursor := &BF_GPU_STATE.vulkan.upload_cursors[kind]
	grew := count > cursor.dense_used
	cursor.dense_used = max(cursor.dense_used, count)

	asset_revision: u64 = 0
	if gpu != nil do asset_revision = gpu.kind_revision[kind]


	if u64(count) > cursor.capacity {
		vbuf, capacity, ok := vulkan_resize_buffer(kind, u64(count) * 2)
		if !ok do return false

		// Retire through the deferred queue so in-flight work using its device
		// address finishes before VMA frees it; tagged with graphics_timeline_value.
		old_handle := frame.buffers[kind].handle
		old_entry := VULKAN_BUFFER_MAP[old_handle]
		if old_entry != nil {
			delete_key(&VULKAN_BUFFER_MAP, old_handle)
			vulkan_defer_buffer_destruction(
				old_entry,
				BF_GPU_STATE.vulkan.graphics_timeline_value,
			)
		}

		new_handle := Gpu_Buffer_Handle(VULKAN_BUFFER_NEXT_ID)
		VULKAN_BUFFER_NEXT_ID += 1
		new_entry := new(Vulkan_Buffer)
		new_entry^ = vbuf
		VULKAN_BUFFER_MAP[new_handle] = new_entry

		frame.buffers[kind] = Gpu_Buffer_Entry {
			handle      = new_handle,
			device_addr = u64(vbuf.device_address),
			size        = u64(vbuf.size),
			capacity    = capacity,
			stride      = stride,
		}
		cursor.capacity = capacity
		cursor.last_uploaded_to = 0
		upload_cache_invalidate(cursor)
		refresh_frame_addresses(frame)
		return vulkan_record_pool_upload(cmd_buffer, frame, gpu, kind, data, count, stride)
	}

	policy := effective_upload_policy(gpu, kind)

	// GPU-owned pools: culling reset / shading passes write these each frame.
	if policy == .Gpu_Written {
		cursor_clear_dirty(cursor)
		frame.buffers[kind].capacity = cursor.capacity
		return true
	}

	// Static / residency pools test the asset revision; a grown pool also forces
	// the copy.
	if policy == .Asset_Revision || policy == .Residency {
		if !grew && cursor.revision == asset_revision {
			cursor.bytes = 0
			cursor.copies = 0
			cursor.last_uploaded_to = max(cursor.last_uploaded_to, count)
			frame.buffers[kind].capacity = cursor.capacity
			return true
		}
	}

	// Skip staging copy + barrier when host bytes match the last copy.
	if policy == .Per_Frame {
		byte_count := int(count) * int(stride)
		src := mem.byte_slice(data, byte_count)
		if cursor.last_upload_stride == stride &&
		   len(cursor.last_upload) == byte_count &&
		   mem.compare(cursor.last_upload[:], src) == 0 {
			cursor_clear_dirty(cursor)
			cursor.last_uploaded_to = max(cursor.last_uploaded_to, count)
			frame.buffers[kind].capacity = cursor.capacity
			return true
		}
		resize(&cursor.last_upload, byte_count)
		copy(cursor.last_upload[:], src)
		cursor.last_upload_stride = stride
	}

	// Dirty slots/entities plus grown tail [last_uploaded_to, count); whole-range
	// policies upload [0, count). Scratch lives on the cursor to avoid per-pool
	// allocation in the hot path.
	ranges_buf := &cursor.scratch_ranges
	clear(ranges_buf)

	whole := policy == .Per_Frame || policy == .Asset_Revision || policy == .Residency
	if whole {
		append(ranges_buf, Dirty_Range{first = 0, last = count})
	} else if count > cursor.last_uploaded_to {
		append(ranges_buf, Dirty_Range{first = cursor.last_uploaded_to, last = count})
	}

	if len(cursor.dirty_slots) > 0 {
		append_ranges_from_dirty_indices(ranges_buf, cursor.dirty_slots[:])
	}
	if len(cursor.dirty_entities) > 0 {
		append_ranges_from_dirty_indices(ranges_buf, cursor.dirty_entities[:])
	}
	if len(cursor.dirty_ranges) > 0 {
		append(ranges_buf, ..cursor.dirty_ranges[:])
	}

	// Cap stale dirty indices to the live pool.
	for &r in ranges_buf {
		if r.last > count do r.last = count
	}

	if len(ranges_buf) > 1 {
		merge_overlapping_ranges(ranges_buf)
	}

	if len(ranges_buf) == 0 {
		cursor_clear_dirty(cursor)
		cursor.revision = asset_revision
		cursor.last_uploaded_to = max(cursor.last_uploaded_to, count)
		frame.buffers[kind].capacity = cursor.capacity
		return true
	}

	dst_entry := VULKAN_BUFFER_MAP[frame.buffers[kind].handle]
	if dst_entry == nil || dst_entry.buffer == {} {
		log.errorf("[BF_GPU/Vulkan] missing destination buffer for %v", kind)
		return false
	}

	// One vkCmdCopyBuffer per range avoids staging the whole pool.
	total_bytes: u64 = 0
	issued: u32 = 0
	for r in ranges_buf {
		bc := u64(r.last - r.first) * u64(stride)
		if bc == 0 do continue
		total_bytes += bc
		issued += 1

		ring_size := align_up_u64(bc, 4)
		ring_slot := u32(BF_GPU_STATE.vulkan.frame_index)
		src_buffer, src_offset, src_ptr, ring_ok := vulkan_upload_ring_alloc(
			ring_slot,
			ring_size,
			4,
		)
		if ring_ok {
			src_base := rawptr(uintptr(data) + uintptr(r.first) * uintptr(stride))
			mem.copy(src_ptr, src_base, int(bc))
			} else {
				// Cold path: staging buffer must outlive the frame command buffer's
				// submission; destroying it here freed it before the GPU read it.
				src_base := rawptr(uintptr(data) + uintptr(r.first) * uintptr(stride))
				staging, staging_alloc, staging_ok := vulkan_create_staging_buffer(
					src_base,
					bc,
				)
				if !staging_ok do return false
				vulkan_asset_staging_defer(
					staging, staging_alloc, bc,
					BF_GPU_STATE.vulkan.graphics_timeline_value + 1, true,
				)
				src_buffer = staging
				src_offset = 0
			}

		copy := vk.BufferCopy {
			srcOffset = src_offset,
			dstOffset = vk.DeviceSize(u64(r.first) * u64(stride)),
			size      = vk.DeviceSize(bc),
		}
		vk.CmdCopyBuffer(cmd_buffer, src_buffer, dst_entry.buffer, 1, &copy)
	}

	// One dependency edge covers every dirty range in this pool.
	record_buffer_upload_barrier(cmd_buffer, dst_entry.buffer, 0, vk.DeviceSize(u64(count) * u64(stride)))


	clear(&cursor.ranges)
	for r in ranges_buf do append(&cursor.ranges, r)
	cursor.bytes = total_bytes
	cursor.copies = issued
	cursor.revision = asset_revision
	cursor.last_uploaded_to = max(cursor.last_uploaded_to, count)
	clear(&cursor.dirty_slots)
	clear(&cursor.dirty_entities)
	clear(&cursor.dirty_ranges)


	frame.buffers[kind].capacity = cursor.capacity
	gpu_scene_record_domain_upload(
		gpu,
		gpu_buffer_domain(kind),
		total_bytes,
		u64(issued),
	)
	diag_record_upload_bandwidth_with_kind(
		.Frame_Transient,
		BF_GPU_STATE.module.frame_ctx.frame_idx,
		total_bytes,
	)
	return true
}


vulkan_record_scalar_upload :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	kind: Gpu_Buffer_Kind,
	value: u32,
) -> bool {
	local := value
	return vulkan_record_pool_upload(
		cmd_buffer,
		frame,
		gpu,
		kind,
		&local,
		1,
		4,
	)
}

// Grows a GPU-written pool without uploading; marker pointer is never read.
@(private)
vulkan_pool_reserve :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	kind: Gpu_Buffer_Kind,
	count: u32,
	stride: u32,
) -> bool {
	if count == 0 do return true
	marker: u32
	return vulkan_record_pool_upload(cmd_buffer, frame, gpu, kind, &marker, count, stride)
}

// Device-local heap usage and budget (VK_EXT_memory_budget or VMA estimate).
// The asset loader admits reduced-mip textures when headroom is low. ok=false
// when no device-local heap is known.
vulkan_device_local_budget :: proc() -> (used: u64, budget: u64, ok: bool) {
	if BF_GPU_STATE.vulkan.allocator == nil || BF_GPU_STATE.vulkan.physical_device == nil do return 0, 0, false

	mem2 := vk.PhysicalDeviceMemoryProperties2 {
		sType = .PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
	}
	vk.GetPhysicalDeviceMemoryProperties2(BF_GPU_STATE.vulkan.physical_device, &mem2)
	mem := mem2.memoryProperties

	budgets: [vk.MAX_MEMORY_HEAPS]vma.Budget
	vma.GetHeapBudgets(BF_GPU_STATE.vulkan.allocator, &budgets[0])

	for i in 0 ..< int(mem.memoryHeapCount) {
		if .DEVICE_LOCAL not_in mem.memoryHeaps[i].flags do continue
		b := &budgets[i]
		used = max(u64(b.usage), u64(b.statistics.blockBytes))
		budget = u64(b.budget)
		if budget == 0 do budget = u64(mem.memoryHeaps[i].size)
		return used, budget, true
	}
	return 0, 0, false
}

@(private = "file")
Upload_Pool_Entry :: struct {
	kind:   Gpu_Buffer_Kind,
	data:   rawptr,
	count:  u32,
	stride: u32,
}

@(private = "file")
upload_pool_entry :: proc(kind: Gpu_Buffer_Kind, data: []$T) -> Upload_Pool_Entry {
	return {kind = kind, data = raw_data(data), count = u32(len(data)), stride = u32(size_of(T))}
}

// upload_pool_entry_count uploads only `count` leading elements of `data`; used
// for the instance tables whose backing pool is pre-sized to a fixed capacity
// while only the assigned range cursor is live.
@(private = "file")
upload_pool_entry_count :: proc(kind: Gpu_Buffer_Kind, data: []$T, count: int) -> Upload_Pool_Entry {
	n := clamp(count, 0, len(data))
	return {kind = kind, data = raw_data(data), count = u32(n), stride = u32(size_of(T))}
}

@(private = "file")
upload_pool_entries :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	entries: []Upload_Pool_Entry,
) -> bool {
	ok := true
	for entry in entries {
		ok &= vulkan_record_pool_upload(cmd_buffer, frame, gpu, entry.kind, entry.data, entry.count, entry.stride)
	}
	return ok
}

// Mirrors floatToSortableUint in AtomicFloatUtils.glsl: preserves float
// ordering under unsigned comparison for the culling shaders' atomic AABB
// min/max.
@(private)
sortable_u32_from_f32 :: proc(v: f32) -> u32 {
	bits := transmute(u32)v
	mask := u32(0x80000000)
	if (bits >> 31) != 0 {
		mask = 0xFFFFFFFF
	}
	return bits ~ mask
}

vulkan_upload_scene :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	compute_target: bool = false,
) -> bool {
	if cmd_buffer == nil || frame == nil || gpu == nil do return false
	if !BF_GPU_STATE.vulkan.initialized do return false

	// Flag applies to this call only so it cannot leak into other upload sites.
	previous_compute_target := VULKAN_UPLOAD_COMPUTE_TARGET
	VULKAN_UPLOAD_COMPUTE_TARGET = compute_target
	defer VULKAN_UPLOAD_COMPUTE_TARGET = previous_compute_target


	gpu_arena_record_used_to_diagnostics()


	gpu_scene_begin_domain_frame(gpu)
	vulkan_upload_begin_frame()

	// The geometry reset shader also clears these, but the CPU visibility bridge
	// skips that pass, so counters must start at zero either way.
	vulkan_culling_stats_clear(int(BF_GPU_STATE.vulkan.frame_index))


	frame.frame_ctx.culling_stats_buffer_addr = vulkan_culling_stats_addr(int(BF_GPU_STATE.vulkan.frame_index))

	// Material shaders append page requests during shading; sampled next time
	// the slot completes. The page table carries the per-texture LOD clamp.
	vulkan_vt_feedback_clear(int(BF_GPU_STATE.vulkan.frame_index))
	frame.frame_ctx.vt_feedback_buffer_addr = vulkan_vt_feedback_addr(int(BF_GPU_STATE.vulkan.frame_index))
	frame.frame_ctx.vt_page_table_buffer_addr = vulkan_vt_page_table_addr(int(BF_GPU_STATE.vulkan.frame_index))
	frame.frame_ctx.vt_residency_buffer_addr = vulkan_vt_residency_addr(int(BF_GPU_STATE.vulkan.frame_index))

	// Per-frame shadow and post routing for the compact traditional/post PC.
	fid := int(BF_GPU_STATE.vulkan.frame_index)
	frame.frame_ctx.shadow_cascade_buffer_addr = vulkan_shadow_cascade_buffer_addr(fid)
	frame.frame_ctx.shadow_pcf_taps = shadow_shader_pcf_taps()
	frame.frame_ctx.shadow_enabled = VULKAN_SHADOW_STATE.initialized && VULKAN_SHADOW_STATE.pipeline != nil ? 1 : 0
	frame.frame_ctx.has_dynamic_shadow_casters = shadow_has_dynamic_map_samples() ? 1 : 0
	if indirect_count_compaction_active(frame) {
		frame.frame_ctx.compact_descriptor_buffer_addr =
			frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command_Descriptor].device_addr
	} else {
		frame.frame_ctx.compact_descriptor_buffer_addr = 0
	}
	post := post_settings_sanitize(BF_GPU_STATE.module.settings.post)
	frame.frame_ctx.post_color_saturation = post.color_saturation
	frame.frame_ctx.post_color_contrast = post.color_contrast
	frame.frame_ctx.post_color_brightness = post.color_brightness
	frame.frame_ctx.post_color_gamma = post.color_gamma
	frame.frame_ctx.post_vignette_intensity = post.vignette_intensity
	frame.frame_ctx.post_vignette_radius = post.vignette_radius
	frame.frame_ctx.post_color_tint_r = post.color_tint[0]
	frame.frame_ctx.post_color_tint_g = post.color_tint[1]
	frame.frame_ctx.post_color_tint_b = post.color_tint[2]
	if !VT_FB_ADDR_LOGGED {
		VT_FB_ADDR_LOGGED = true
		fmt.printfln(
			"[BF_GPU/VT] feedback addr=0x%X page_table addr=0x%X residency addr=0x%X",
			frame.frame_ctx.vt_feedback_buffer_addr,
			frame.frame_ctx.vt_page_table_buffer_addr,
			frame.frame_ctx.vt_residency_buffer_addr,
		)
	}

	// Streamed tile / dirty page copies from the pump; no separate submit.
	vulkan_vt_record_frame_uploads(cmd_buffer)

	ok := true

	uploads := [?]Upload_Pool_Entry {
		upload_pool_entry(.Transform_Pool, gpu.transforms.data[:]),
		// Sparse maps hold one u32 per entity id; slots >= entity_count read as
		// INVALID_INDEX on the shader side.
		upload_pool_entry(.Transform_Sparse_Map, gpu.sparse.transforms.entity_to_dense[:]),
		upload_pool_entry(.Model_Pool, gpu.models.data[:]),
		upload_pool_entry(.Model_Sparse_Map, gpu.sparse.models.entity_to_dense[:]),
		upload_pool_entry(.Camera_Pool, gpu.cameras.data[:]),
		upload_pool_entry(.Camera_Sparse_Map, gpu.sparse.cameras.entity_to_dense[:]),
		// Rebuilt every frame; content comparison skips the copy when lights are static.
		upload_pool_entry(.Direction_Light_Pool, gpu.directional_lights[:]),
		upload_pool_entry(.Point_Light_Pool, gpu.point_lights[:]),
		upload_pool_entry(.Spot_Light_Pool, gpu.spot_lights[:]),
		upload_pool_entry(.Particle_Emitter_Pool, gpu.particle_emitters[:]),
		upload_pool_entry(.Light_Sparse_Map, gpu.light_sparse_map[:]),
		// Chunks are small (<= 256 entries), so uploaded wholesale.
		upload_pool_entry(.Static_Chunk_Data, gpu.static_chunks[:]),
		upload_pool_entry(.Static_Chunk_Instance_Index, gpu.chunk_instances[:]),
		upload_pool_entry(.Material_Pool, gpu.materials.data[:]),
		upload_pool_entry(.Material_Lookup, gpu.material_lookup.data[:]),
		upload_pool_entry(.Pipeline_Lookup, gpu.pipeline_lookup.data[:]),
		// Per-model pointer slab populated when the asset upload resolved.
		upload_pool_entry(.Model_Address, gpu.model_addresses.data[:]),
		// Skin tables. The palette is GPU-written by the skinning pass, so only its
		// capacity is seeded.
		upload_pool_entry(.Skin_Clip, gpu.skin_clip_table[:]),
		upload_pool_entry(.Skin_Model, gpu.skin_models[:]),
		upload_pool_entry(.Skin_Instance_Sparse_Map, gpu.skin_instance_sparse[:]),
		upload_pool_entry(.Skin_Slot_List, gpu.skin_slot_list[:]),
		upload_pool_entry(.Anim_Params, gpu.anim_params[:]),
		upload_pool_entry(.Anim_Graph, gpu.anim_graphs[:]),
		upload_pool_entry(.Anim_State_Input, gpu.anim_state_inputs[:]),
		// Rig graph tables and pose bridges.
		upload_pool_entry(.Rig_Graph, gpu.rig_graphs[:]),
		upload_pool_entry(.Rig_Chain_Bones, gpu.rig_chain_bones[:]),
		upload_pool_entry(.Rig_Instance, gpu.rig_instances[:]),
		upload_pool_entry(.Rig_CPU_Pose, gpu.rig_cpu_poses[:]),
		upload_pool_entry(.Rig_Physics_Body, gpu.rig_physics_bodies[:]),
		upload_pool_entry(.Rig_Query_Result, gpu.rig_query_results[:]),
		// Culling shaders resolve mesh allocation ranges through this table.
		upload_pool_entry(.Global_Model_Allocation, gpu.model_allocations.data[:]),
		// Four LOD slots per (model, mesh); mesh culling reads it and atomicAdds
		// per-command instance counts through it.
		upload_pool_entry(.Global_Mesh_Allocation, gpu.mesh_allocations.data[:]),
		// One command per (mesh, lod) cluster range; culling atomicAdds groupCountX,
		// loader seeds groupCountY (cluster blocks).
		upload_pool_entry(.Global_Meshlet_Indirect_Command, gpu.meshlet_indirect_commands[:]),
		upload_pool_entry(.Global_Meshlet_Draw_Descriptor, gpu.meshlet_draw_descriptors[:]),
		// Consumed by the compaction pass. The per-slot mapping is host-only.
		upload_pool_entry(.Global_Draw_Group, gpu.draw_groups.table[:]),
		// GPU culling writes these; CPU visibility bridge fills them on devices
		// without device-scope atomics. Only the assigned range cursor is live.
		upload_pool_entry_count(.Global_Instance_Index, gpu.instance_indices[:], int(gpu.instance_cursor)),
		// Indexed by gl_DrawID; append order must match indirect-command order.
		upload_pool_entry(.Global_Indirect_Command_Descriptor, gpu.draw_descriptors.data[:]),
		// Per transform dense slot; culling shaders resolve the model through it.
		upload_pool_entry(.Transform_Model_Link, gpu.transform_model_links[:]),
	}
	table_ok := upload_pool_entries(cmd_buffer, frame, gpu, uploads[:])
	ok = ok && table_ok
	if gpu.cpu_visibility {
		meta_count := min(int(gpu.instance_cursor), len(gpu.instance_meta))
		if meta_count > 0 {
			ok = ok && vulkan_record_pool_upload(
				cmd_buffer, frame, gpu, .Global_Instance_Meta,
				raw_data(gpu.instance_meta), u32(meta_count), u32(size_of(Gpu_Instance_Meta)),
			)
		}
	} else {
		// GPU culling and shadow compaction write the meta table; only its
		// capacity follows the instance range cursor.
		ok = ok && vulkan_pool_reserve(
			cmd_buffer, frame, gpu, .Global_Instance_Meta,
			gpu.instance_cursor, size_of(Gpu_Instance_Meta),
		)
	}

	ok &= vulkan_record_scalar_upload(
		cmd_buffer,
		frame,
		gpu,
		.Static_Chunk_Count,
		u32(len(gpu.static_chunks)),
	)

	// Multi-cell claim table: GPU-owned, only sized here; reset pass clears it.
	if gpu.frame_instance_slots > 0 {
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu, .Static_Chunk_Claim, gpu.frame_instance_slots, 4,
		)
		// One visible-model entry per render slot (two u32 per entry). Gpu_Written
		// so only capacity grows; the culling reset clears the count each frame.
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu, .Model_Visible_Index,
			gpu.frame_instance_slots, size_of(Gpu_Visible_Model),
		)
	}
	frame.frame_ctx.static_chunk_claim_count = gpu.frame_instance_slots

	// Shader falls back to direct indexing when the enabled flag is zero.
	{
		fc := &frame.frame_ctx
		fc.static_chunk_hierarchy_enabled = gpu.frame_chunk_hierarchy ? 1 : 0
		fc.static_chunk_candidate_count = gpu.frame_chunk_candidates
		if gpu.frame_chunk_hierarchy && gpu.frame_chunk_candidates > 0 {
			ok &= vulkan_record_pool_upload(
				cmd_buffer,
				frame,
				gpu,
				.Static_Chunk_Candidate_Index,
				raw_data(gpu.chunk_candidates),
				gpu.frame_chunk_candidates,
				4,
			)
		}
	}
	ok &= vulkan_record_scalar_upload(
		cmd_buffer,
		frame,
		gpu,
		.Model_Count,
		gpu.frame_model_count,
	)

	// Host uploads the conservative ceiling for a brand-new frame; the reset +
	// culling chain overwrites the same slot with the true compacted count. The
	// draw call comes after both writes. Shared maxDrawCount also covers meshlets
	// since each draw command sizes its region by stride.
	if frame.buffers[Gpu_Buffer_Kind.Global_Draw_Count].handle != 0 {
		draw_count := max(
			gpu.frame_traditional_draw_count,
			gpu.frame_meshlet_draw_count,
		)
		draw_count = max(draw_count, 1)
		ok &= vulkan_record_scalar_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Draw_Count,
			draw_count,
		)
	}


	if gpu.skin_instance_count > 0 && len(gpu.skin_instances) >= int(gpu.skin_instance_count) {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Skin_Instance,
			raw_data(gpu.skin_instances),
			gpu.skin_instance_count,
			size_of(Gpu_Skin_Instance),
		)
	}
	if len(gpu.skin_slot_list) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Skin_Slot_List,
			raw_data(gpu.skin_slot_list),
			u32(len(gpu.skin_slot_list)),
			4,
		)
	}
	if gpu.skin_instance_count > 0 {
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu,
			.Anim_Runtime_State, gpu.skin_instance_count, size_of(Gpu_Anim_Runtime_State),
		)
	}
	if gpu.skin_palette_joints > 0 {
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu,
			.Skin_Palette, gpu.skin_palette_joints, size_of(Gpu_Skin_Palette),
		)
	}
	if gpu.rig_bone_pose_joints > 0 {
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu,
			.Rig_Bone_Pose, gpu.rig_bone_pose_joints, size_of(Gpu_Bone_Pose),
		)
	}
	// Without the palette pass a zero address makes the vertex shader fall back
	// to the undeformed vertex instead of reading an unwritten block.
	if !vulkan_skin_initialized() do frame.frame_ctx.skin_palette_buffer_addr = 0

	// Loader seeds indexCount / firstIndex; culling owns instanceCount.
	// Uploaded whole so a newly loaded model is drawable in the same frame.
	if len(gpu.indirect_commands) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Indirect_Command,
			raw_data(gpu.indirect_commands),
			u32(len(gpu.indirect_commands)),
			size_of(GPU_Indirect_Command),
		)

		// Capacity seed for GPU-written compaction outputs: Gpu_Written skips the
		// copy, so compaction starts from last frame's output. Command and
		// descriptor lists hold one region per material class. On the CPU
		// visibility bridge these pools are host-written and never compacted, so
		// keep the seed at the in-bounds command count there.
		command_count := u32(len(gpu.indirect_commands))
		compact_seed := command_count
		if !gpu.cpu_visibility do compact_seed = command_count * COMPACT_DRAW_CLASS_COUNT
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Compact_Indirect_Command,
			raw_data(gpu.indirect_commands),
			compact_seed,
			size_of(GPU_Indirect_Command),
		)
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Compact_Indirect_Command_Descriptor,
			raw_data(gpu.indirect_commands),
			compact_seed,
			4,
		)
		count_seed: u32 = 1
		if !gpu.cpu_visibility do count_seed = COMPACT_DRAW_CLASS_COUNT
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Compact_Draw_Count,
			raw_data(gpu.indirect_commands),
			count_seed,
			4,
		)
	}

	// Asset payloads queued by the loader; copied before any culling / shading
	// dispatch in this command buffer. Counted as Streaming, not a scene pool.
	asset_bytes: u64 = 0
	asset_copies: u64 = 0
	if len(gpu.pending_asset_uploads) > 0 {
		ring_slot := u32(BF_GPU_STATE.vulkan.frame_index)
		ring_ready := VULKAN_UPLOAD_RING.slot_size > 0 && VULKAN_UPLOAD_RING.buffer != {} &&
		              int(ring_slot) < len(VULKAN_UPLOAD_RING.cursors)
		slot_bytes := u64(VULKAN_UPLOAD_RING.slot_size)
		for &pending in gpu.pending_asset_uploads {
			if pending.data == nil do continue
			entry, found := VULKAN_BUFFER_MAP[pending.buffer]
			if !found || entry == nil {
				// Destination gone (model evicted): drop copy, leave address table not-ready.
				model_upload_release(gpu, pending.ready_model, false)
				delete(pending.data, gpu.allocator)
				pending.data = nil
				continue
			}
			total := u64(len(pending.data))
			remaining := total - pending.offset
			if remaining == 0 {
				model_upload_release(gpu, pending.ready_model, true)
				delete(pending.data, gpu.allocator)
				pending.data = nil
				continue
			}
			dst_base := entry.arena != nil ? entry.arena_offset : vk.DeviceSize(0)

			// UMA direct upload: the arena range belongs to a model that is not
			// published as ready yet, so no in-flight submission references it.
			if direct_ptr := vulkan_buffer_host_ptr(entry, pending.offset, remaining); direct_ptr != nil {
				vulkan_uma_direct_write_note(remaining)
				src := rawptr(uintptr(raw_data(pending.data)) + uintptr(pending.offset))
				mem.copy(direct_ptr, src, int(remaining))
				vulkan_buffer_host_flush(entry, pending.offset, remaining)
				asset_bytes += remaining
				asset_copies += 1
				pending.offset = total
				model_upload_release(gpu, pending.ready_model, true)
				delete(pending.data, gpu.allocator)
				pending.data = nil
				continue
			}

			if !ring_ready {
				// No persistent ring: staging must outlive submission. Using the current
				// timeline value (one submit early) freed it before the GPU read it.
				chunk := remaining
				staging, staging_alloc, staging_ok := vulkan_create_staging_buffer(
					rawptr(uintptr(raw_data(pending.data)) + uintptr(pending.offset)),
					chunk,
				)
				if !staging_ok do continue
				vulkan_asset_staging_defer(
					staging, staging_alloc, chunk,
					BF_GPU_STATE.vulkan.graphics_timeline_value + 1, true,
				)
				copy := vk.BufferCopy {
					srcOffset = 0,
					dstOffset = dst_base + vk.DeviceSize(pending.offset),
					size      = vk.DeviceSize(chunk),
				}
				vk.CmdCopyBuffer(cmd_buffer, staging, entry.buffer, 1, &copy)
				record_buffer_upload_barrier(cmd_buffer, entry.buffer, copy.dstOffset, vk.DeviceSize(chunk))
				asset_bytes += chunk
				asset_copies += 1
				pending.offset += chunk
				if pending.offset >= total {
					model_upload_release(gpu, pending.ready_model, true)
					delete(pending.data, gpu.allocator)
					pending.data = nil
				}
				continue
			}

			// Copy what fits in this frame's ring slot. Larger payloads stream over
			// several frames; the slot survives until the next frame's timeline wait.
			cursor := u64(VULKAN_UPLOAD_RING.cursors[ring_slot])
			aligned := align_up_u64(cursor, 4)
			if aligned >= slot_bytes do continue
			avail := slot_bytes - aligned
			chunk := remaining
			if chunk > avail do chunk = avail

			src_buffer, src_offset, src_ptr, ring_ok := vulkan_upload_ring_alloc(
				ring_slot, chunk, 4,
			)
			if !ring_ok do continue
			mem.copy(src_ptr, rawptr(uintptr(raw_data(pending.data)) + uintptr(pending.offset)), int(chunk))

			copy := vk.BufferCopy {
				srcOffset = src_offset,
				dstOffset = dst_base + vk.DeviceSize(pending.offset),
				size      = vk.DeviceSize(chunk),
			}
			vk.CmdCopyBuffer(cmd_buffer, src_buffer, entry.buffer, 1, &copy)
			asset_bytes += chunk
			asset_copies += 1
			record_buffer_upload_barrier(cmd_buffer, entry.buffer, copy.dstOffset, vk.DeviceSize(chunk))

			pending.offset += chunk
			if pending.offset >= total {
				// Recorded and ordered before any culling reads it, so it no longer
				// blocks its model's address table being ready.
				model_upload_release(gpu, pending.ready_model, true)
				delete(pending.data, gpu.allocator)
				pending.data = nil
			}
		}

		// Unfinished copies stay queued for next frame.
		write: int = 0
		for pending in gpu.pending_asset_uploads {
			if pending.data == nil do continue
			gpu.pending_asset_uploads[write] = pending
			write += 1
		}
		resize(&gpu.pending_asset_uploads, write)
	}

	// Sortable-uint encode for the shaders' atomic min/max; fall back to a box
	// around the origin so a first frame cannot divide by zero extent.
	scene_aabb := Gpu_Scene_AABB {
		min_x = sortable_u32_from_f32(-1e4),
		min_y = sortable_u32_from_f32(-1e4),
		min_z = sortable_u32_from_f32(-1e4),
		max_x = sortable_u32_from_f32(1e4),
		max_y = sortable_u32_from_f32(1e4),
		max_z = sortable_u32_from_f32(1e4),
	}
	if BF_GPU_STATE.module.scene_bounds_valid {
		scene_aabb = Gpu_Scene_AABB {
			min_x = sortable_u32_from_f32(BF_GPU_STATE.module.scene_bounds_min.x),
			min_y = sortable_u32_from_f32(BF_GPU_STATE.module.scene_bounds_min.y),
			min_z = sortable_u32_from_f32(BF_GPU_STATE.module.scene_bounds_min.z),
			max_x = sortable_u32_from_f32(BF_GPU_STATE.module.scene_bounds_max.x),
			max_y = sortable_u32_from_f32(BF_GPU_STATE.module.scene_bounds_max.y),
			max_z = sortable_u32_from_f32(BF_GPU_STATE.module.scene_bounds_max.z),
		}
	}
	ok &= vulkan_record_pool_upload(
		cmd_buffer,
		frame,
		gpu,
		.Scene_AABB,
		&scene_aabb,
		1,
		size_of(Gpu_Scene_AABB),
	)

	// Host only sizes cluster buffers to the grid and zeroes the two counters.
	// Counters are GPU-written, so the upload cache would mask a plain upload.
	cluster_count := forward_plus_cluster_count(
		frame.frame_ctx.tile_count_x,
		frame.frame_ctx.tile_count_y,
		frame.frame_ctx.cluster_slice_count,
	)
	if cluster_count > 0 {
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu,
			.Forward_Plus_Cluster_Range,
			cluster_count,
			size_of(Gpu_Cluster_Light_Range),
		)
		// Sized to the shader's per-cluster budget so over-budget results are
		// deterministic rather than atomic-order dependent.
		point_budget := forward_plus_cluster_light_budget(
			frame.frame_ctx.point_light_count,
			FORWARD_PLUS_CLUSTER_POINT_LIST_FACTOR,
			FORWARD_PLUS_CLUSTER_POINT_LIST_MAX,
		)
		spot_budget := forward_plus_cluster_light_budget(
			frame.frame_ctx.spot_light_count,
			FORWARD_PLUS_CLUSTER_SPOT_LIST_FACTOR,
			FORWARD_PLUS_CLUSTER_SPOT_LIST_MAX,
		)
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu,
			.Forward_Plus_Cluster_Point_Indices,
			cluster_count * point_budget,
			4,
		)
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu,
			.Forward_Plus_Cluster_Spot_Indices,
			cluster_count * spot_budget,
			4,
		)
	}
	counter_resets := []struct{ kind: Gpu_Buffer_Kind, size: vk.DeviceSize }{
		{.Forward_Plus_Overflow_Count, 4},
		{.Forward_Plus_Cluster_Total_Count, 8},
	}
	for reset in counter_resets {
		if entry, found := VULKAN_BUFFER_MAP[frame.buffers[reset.kind].handle];
		   found && entry != nil && entry.buffer != {} {
			vulkan_cmd_fill_buffer(cmd_buffer, entry.buffer, 0, reset.size, 0)
			frame_recorder_buffer_barrier(
				cmd_buffer,
				entry.buffer,
				0,
				reset.size,
				{.COPY},
				{.TRANSFER_WRITE},
				{.COMPUTE_SHADER},
				{.SHADER_READ, .SHADER_WRITE},
			)
		}
	}

	// Read through pc.frameGlobalContextBufferAddr. Uploaded last so every
	// device address it carries is final for this frame.
	if frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].handle != 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Frame_Global_Context,
			&frame.frame_ctx,
			1,
			size_of(Gpu_Frame_Global_Context),
		)
	}

	// Streaming payloads are not persistent pools; counted separately.
	gpu_scene_record_domain_upload(gpu, .Streaming, asset_bytes, asset_copies)
	diag_record_domain_uploads(gpu.domain_stats[:])

	return ok
}

// Command buffer lifecycle shared by upload and render passes; kept here so
// Vk_Frame.odin can use them without dragging the layout table along.

vulkan_begin_command_buffer :: proc(cmd_buffer: vk.CommandBuffer) -> bool {
	result := vk.ResetCommandBuffer(cmd_buffer, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkResetCommandBuffer failed: %v", result)
		BF_GPU_STATE.vulkan.last_record_fail_code = i32(result)
		return false
	}
	// Reset discards the descriptor buffer binding, so invalidate bind-elision.
	vulkan_descriptor_buffer_bind_cache_invalidate(cmd_buffer)
	vulkan_cmd_bind_cache_reset(cmd_buffer)
	begin_info := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	result = vk.BeginCommandBuffer(cmd_buffer, &begin_info)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkBeginCommandBuffer failed: %v", result)
		BF_GPU_STATE.vulkan.last_record_fail_code = i32(result)
		return false
	}
	return true
}

vulkan_end_command_buffer :: proc(cmd_buffer: vk.CommandBuffer) -> bool {
	result := vk.EndCommandBuffer(cmd_buffer)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkEndCommandBuffer failed: %v", result)
		BF_GPU_STATE.vulkan.last_record_fail_code = i32(result)
		return false
	}
	return true
}

// append_ranges_from_dirty_indices turns an unsorted, deduplicated index list
// into one Dirty_Range per element; merge_overlapping_ranges sorts, dedupes and
// coalesces touching/overlapping ranges into the minimal disjoint set (O(N) on
// sorted input).

@(private)
append_ranges_from_dirty_indices :: proc(out: ^[dynamic]Dirty_Range, dirty: []u32) {
	for slot in dirty {
		append(out, Dirty_Range{first = slot, last = slot + 1})
	}
}

@(private)
merge_overlapping_ranges :: proc(ranges: ^[dynamic]Dirty_Range) {
	if len(ranges) <= 1 do return

	sort_dirty_ranges(ranges)

	write := 1
	for read in 1 ..< len(ranges) {
		prev := &ranges[write - 1]
		cur := &ranges[read]
		if cur.first <= prev.last {
			if cur.last > prev.last do prev.last = cur.last
		} else {
			if write != read do ranges[write] = cur^
			write += 1
		}
	}

	resize(ranges, write)
}

@(private)
sort_dirty_ranges :: proc(ranges: ^[dynamic]Dirty_Range) {
	// Heap sort is iterative: quick_sort_proc recurses O(n) on adversarial
	// orders and overflows the worker stack on a full-scene first upload.
	sort.heap_sort_proc(ranges[:], proc(a, b: Dirty_Range) -> int {
		return int(a.first) - int(b.first)
	})
}

// Persistent upload ring: one mapped buffer with a slot per in-flight frame,
// each owned by its frame until the GPU catches up. Transient staging remains
// the fallback for uploads that outlive the next frame.

VULKAN_UPLOAD_RING_DEFAULT_SLOT_BYTES :: vk.DeviceSize(16 * 1024 * 1024) // 16 MiB / frame

// Ring geometry plus high-water cursor; a slot routinely near slot_size means
// the ring is the upload bottleneck.
Vulkan_Upload_Ring_Stats :: struct {
	slot_size:    u64,
	total_size:   u64,
	slot_count:   u32,
	max_slot_used: u64,
}

vulkan_upload_ring_stats :: proc() -> Vulkan_Upload_Ring_Stats {
	ring := &VULKAN_UPLOAD_RING
	stats := Vulkan_Upload_Ring_Stats {
		slot_size   = u64(ring.slot_size),
		total_size  = u64(ring.total_size),
		slot_count  = ring.slot_count,
	}
	for cursor in ring.cursors {
		stats.max_slot_used = max(stats.max_slot_used, u64(cursor))
	}
	return stats
}

Vulkan_Upload_Ring :: struct {
	buffer:     vk.Buffer,
	allocation: vma.Allocation,
	mapped:     rawptr,
	total_size: vk.DeviceSize,
	slot_size:  vk.DeviceSize,
	slot_count: u32,
	cursors:    []vk.DeviceSize, // per-slot bytes used
}

@(private)
VULKAN_UPLOAD_RING: Vulkan_Upload_Ring

vulkan_upload_ring_init :: proc(slot_size: vk.DeviceSize, slot_count: u32) -> bool {
	if BF_GPU_STATE.vulkan.allocator == nil do return false
	slot_size_eff := slot_size
	slot_count_eff := slot_count
	if slot_size_eff == 0 do slot_size_eff = VULKAN_UPLOAD_RING_DEFAULT_SLOT_BYTES
	if slot_count_eff == 0 do slot_count_eff = MAX_FRAMES_IN_FLIGHT

	ring := &VULKAN_UPLOAD_RING
	ring.slot_size = slot_size_eff
	ring.slot_count = slot_count_eff
	ring.total_size = slot_size_eff * vk.DeviceSize(slot_count_eff)

	// Shared with every family that records copies (compute queue when async
	// compute is active).
	sharing_mode, sharing_count, sharing_families := vulkan_resource_sharing()
	create_info := vk.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = ring.total_size,
		usage                 = {.TRANSFER_SRC},
		sharingMode           = sharing_mode,
		queueFamilyIndexCount = sharing_count,
		pQueueFamilyIndices   = &sharing_families[0] if sharing_count > 0 else nil,
	}
	alloc_info := vma.AllocationCreateInfo {
		usage         = .CPU_ONLY,
		requiredFlags = {.HOST_VISIBLE, .HOST_COHERENT},
		flags         = {.MAPPED, .HOST_ACCESS_SEQUENTIAL_WRITE},
	}
	result := vma.CreateBuffer(
		BF_GPU_STATE.vulkan.allocator,
		create_info,
		alloc_info,
		&ring.buffer,
		&ring.allocation,
		nil,
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] upload ring create failed: %v", result)
		return false
	}
	vulkan_diag_set_object_name(u64(ring.buffer), .BUFFER, "Upload.Ring")
	// SEQUENTIAL_WRITE+MAPPED maps at create time; verify the pointer landed.
	if ring.mapped == nil {
		map_result := vma.MapMemory(BF_GPU_STATE.vulkan.allocator, ring.allocation, &ring.mapped)
		if map_result != .SUCCESS || ring.mapped == nil {
			log.errorf("[BF_GPU/Vulkan] upload ring map failed: %v", map_result)
			vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, ring.buffer, ring.allocation)
			ring^ = {}
			return false
		}
	}

	ring.cursors = make([]vk.DeviceSize, slot_count_eff)
	for i in 0 ..< slot_count_eff {
		ring.cursors[i] = 0
	}
	log.infof(
		"[BF_GPU/Vulkan] upload ring ready: %d slots x %d MiB = %d MiB",
		slot_count_eff,
		int(slot_size_eff / (1024 * 1024)),
		int(ring.total_size / (1024 * 1024)),
	)
	return true
}

vulkan_upload_ring_shutdown :: proc() {
	ring := &VULKAN_UPLOAD_RING
	if ring.allocation != nil {
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, ring.buffer, ring.allocation)
	}
	delete(ring.cursors)
	ring^ = {}
}

// frame N can safely overwrite slot[N mod slot_count] because the GPU is at
// most MAX_FRAMES_IN_FLIGHT frames behind and slot_count matches it.
vulkan_upload_ring_reset_slot :: proc(slot: u32) {
	ring := &VULKAN_UPLOAD_RING
	if slot >= ring.slot_count do return
	ring.cursors[slot] = 0
}

// Returns the buffer, device offset (srcOffset), and mapped CPU pointer.
// ok=false means the slot is exhausted; callers fall back to staging.
vulkan_upload_ring_alloc :: proc(
	slot: u32,
	size: u64,
	alignment: u64,
) -> (
	buffer: vk.Buffer,
	offset: vk.DeviceSize,
	ptr: rawptr,
	ok: bool,
) {
	ring := &VULKAN_UPLOAD_RING
	if size == 0 do return {}, 0, nil, false
	if slot >= ring.slot_count do return {}, 0, nil, false
	if ring.buffer == {} || ring.mapped == nil do return {}, 0, nil, false

	cursor := &ring.cursors[slot]
	cursor_val := u64(cursor^)
	aligned := align_up_u64(cursor_val, alignment)
	if aligned + size > u64(ring.slot_size) do return {}, 0, nil, false

	cursor^ = vk.DeviceSize(aligned + size)
	slot_base := vk.DeviceSize(slot) * ring.slot_size
	return ring.buffer, slot_base + vk.DeviceSize(aligned), rawptr(uintptr(ring.mapped) + uintptr(slot_base) + uintptr(aligned)), true
}

// alignment must be a power of two.
@(private)
align_up_u64 :: proc(value, alignment: u64) -> u64 {
	if alignment <= 1 do return value
	return (value + alignment - 1) & ~(alignment - 1)
}

// Cold path for allocations larger than the ring slot or needing a dedicated
// source buffer. Staging uses a dedicated VMA pool so defragmentation can
// target it without touching device-address-published buffers.
@(private)
STAGING_POOL: vma.Pool

@(private)
STAGING_POOL_READY: bool

// Asset staging buffers outlive their recording frame (deferred until the
// transfer timeline passes), so they get a separate long-lived pool to compact
// without walking one-shot staging churn.
@(private)
ASSET_STAGING_POOL: vma.Pool

@(private)
ASSET_STAGING_POOL_READY: bool

// Maps a live staging allocation to its current VkBuffer. A defrag move
// recreates the buffer, so this handle wins over stale caller handles.
@(private)
STAGING_REGISTRY: map[vma.Allocation]vk.Buffer

@(private)
vulkan_staging_buffer_create_info :: proc(size: u64, families: ^[3]u32) -> vk.BufferCreateInfo {
	// Copies run on transfer (or compute) queue, so share with those families.
	sharing_mode, sharing_count, sharing := vulkan_resource_sharing()
	families^ = sharing
	return vk.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = vk.DeviceSize(size),
		usage                 = {.TRANSFER_SRC},
		sharingMode           = sharing_mode,
		queueFamilyIndexCount = sharing_count,
		pQueueFamilyIndices   = &families[0] if sharing_count > 0 else nil,
	}
}

vulkan_staging_pool_init :: proc() -> bool {
	if BF_GPU_STATE.vulkan.allocator == nil do return false
	if !STAGING_POOL_READY {
		if vulkan_staging_pool_create(&STAGING_POOL) {
			STAGING_POOL_READY = true
		}
	}
	if !ASSET_STAGING_POOL_READY {
		if vulkan_staging_pool_create(&ASSET_STAGING_POOL) {
			ASSET_STAGING_POOL_READY = true
		}
	}
	if STAGING_REGISTRY.allocator.procedure == nil {
		STAGING_REGISTRY = make(map[vma.Allocation]vk.Buffer, 64, context.allocator)
	}
	return STAGING_POOL_READY && ASSET_STAGING_POOL_READY
}

@(private)
vulkan_staging_pool_create :: proc(out: ^vma.Pool) -> bool {
	families: [3]u32
	probe := vulkan_staging_buffer_create_info(1, &families)
	alloc_info := vma.AllocationCreateInfo {
		usage         = .CPU_ONLY,
		requiredFlags = {.HOST_VISIBLE, .HOST_COHERENT},
	}
	mem_type: u32
	if vma.FindMemoryTypeIndexForBufferInfo(BF_GPU_STATE.vulkan.allocator, probe, alloc_info, &mem_type) != .SUCCESS {
		return false
	}
	// Let VMA size blocks: a fixed blockSize would cap large one-shot uploads
	// (an HDR env cube is ~48 MiB).
	pool_info := vma.PoolCreateInfo {
		memoryTypeIndex = mem_type,
	}
	return vma.CreatePool(BF_GPU_STATE.vulkan.allocator, pool_info, out) == .SUCCESS
}

vulkan_staging_pool_shutdown :: proc() {
	if BF_GPU_STATE.vulkan.allocator == nil {
		delete(STAGING_REGISTRY)
		STAGING_REGISTRY = {}
		STAGING_POOL = nil
		STAGING_POOL_READY = false
		ASSET_STAGING_POOL = nil
		ASSET_STAGING_POOL_READY = false
		return
	}
	// Anything still registered outlived its owner; device is idle here.
	for allocation, buffer in STAGING_REGISTRY {
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, buffer, allocation)
	}
	delete(STAGING_REGISTRY)
	STAGING_REGISTRY = {}
	if STAGING_POOL != nil {
		vma.DestroyPool(BF_GPU_STATE.vulkan.allocator, STAGING_POOL)
		STAGING_POOL = nil
	}
	if ASSET_STAGING_POOL != nil {
		vma.DestroyPool(BF_GPU_STATE.vulkan.allocator, ASSET_STAGING_POOL)
		ASSET_STAGING_POOL = nil
	}
	STAGING_POOL_READY = false
	ASSET_STAGING_POOL_READY = false
}

// Registry handle wins over the caller's possibly stale one after defrag move.
vulkan_destroy_staging_buffer :: proc(buffer: vk.Buffer, allocation: vma.Allocation) {
	to_destroy := buffer
	if allocation != nil {
		if current, ok := STAGING_REGISTRY[allocation]; ok {
			to_destroy = current
			delete_key(&STAGING_REGISTRY, allocation)
		}
	}
	if to_destroy != {} || allocation != nil {
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, to_destroy, allocation)
	}
}

vulkan_create_staging_buffer :: proc(data: rawptr, size: u64) -> (vk.Buffer, vma.Allocation, bool) {
	return vulkan_create_staging_buffer_from(data, size, STAGING_POOL_READY ? STAGING_POOL : nil, "Staging")
}

// Long-lived pool lets defrag compact asset staging without one-shot churn.
// Huge one-off uploads (an HDR env cube is ~48 MiB) bypass the pool: retained
// VMA pool blocks would pin that memory forever.
ASSET_STAGING_POOL_MAX_ALLOCATION :: 16 * 1024 * 1024

vulkan_create_asset_staging_buffer :: proc(data: rawptr, size: u64) -> (vk.Buffer, vma.Allocation, bool) {
	pool: vma.Pool
	if ASSET_STAGING_POOL_READY && size <= ASSET_STAGING_POOL_MAX_ALLOCATION {
		pool = ASSET_STAGING_POOL
	}
	return vulkan_create_staging_buffer_from(data, size, pool, "Staging.Asset")
}

@(private)
vulkan_create_staging_buffer_from :: proc(data: rawptr, size: u64, pool: vma.Pool, debug_name: string) -> (vk.Buffer, vma.Allocation, bool) {
	if size == 0 || data == nil do return {}, {}, false
	families: [3]u32
	create_info := vulkan_staging_buffer_create_info(size, &families)
	alloc_info := vma.AllocationCreateInfo {
		usage         = .CPU_ONLY,
		requiredFlags = {.HOST_VISIBLE, .HOST_COHERENT},
	}
	if pool != nil {
		alloc_info.pool = pool
	}
	buffer: vk.Buffer = {}
	allocation: vma.Allocation = {}
	result := vma.CreateBuffer(BF_GPU_STATE.vulkan.allocator, create_info, alloc_info, &buffer, &allocation, nil)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] staging buffer create failed: %v", result)
		return {}, {}, false
	}
	vulkan_diag_set_object_name(u64(buffer), .BUFFER, debug_name)
	if STAGING_POOL_READY || ASSET_STAGING_POOL_READY {
		STAGING_REGISTRY[allocation] = buffer
	}
	mapped: rawptr
	map_result := vma.MapMemory(BF_GPU_STATE.vulkan.allocator, allocation, &mapped)
	if map_result != .SUCCESS || mapped == nil {
		vulkan_destroy_staging_buffer(buffer, allocation)
		log.errorf("[BF_GPU/Vulkan] staging buffer map failed: %v", map_result)
		return {}, {}, false
	}
	mem.copy(mapped, data, int(size))
	vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, allocation)
	return buffer, allocation, true
}

// CONCURRENT over {graphics, transfer} and, when async compute culling is
// requested, the compute family too, avoiding per-frame ownership transfers.
// Barriers stay QUEUE_FAMILY_IGNORED, which recorded barriers assume.
@(private)
vulkan_resource_sharing :: proc() -> (mode: vk.SharingMode, count: u32, families: [3]u32) {
	families = {BF_GPU_STATE.vulkan.queues.graphics, BF_GPU_STATE.vulkan.queues.transfer, 0}

	compute_family := BF_GPU_STATE.vulkan.queues.compute
	include_compute := BF_GPU_STATE.vulkan.async_compute_requested &&
		BF_GPU_STATE.vulkan.dedicated_compute_queue_available &&
		compute_family != BF_GPU_STATE.vulkan.queues.graphics &&
		compute_family != BF_GPU_STATE.vulkan.queues.transfer

	if BF_GPU_STATE.vulkan.dedicated_transfer_queue_available &&
	   BF_GPU_STATE.vulkan.queues.graphics != BF_GPU_STATE.vulkan.queues.transfer {
		if include_compute {
			families[2] = compute_family
			return .CONCURRENT, 3, families
		}
		return .CONCURRENT, 2, families
	}
	if include_compute {
		families[1] = compute_family
		return .CONCURRENT, 2, families
	}
	return .EXCLUSIVE, 0, families
}

// GPU-resident device-local buffers are split into priority buckets so render
// and storage data outrank transfer-only or host-visible allocations when
// VK_EXT_pageable_device_local_memory evicts memory.
@(private)
BUFFER_POOLS: [32][3]vma.Pool

@(private)
BUFFER_POOL_PRIORITIES: [3]f32 = {0.25, 0.5, 1.0}

@(private)
vulkan_buffer_priority_bucket :: proc(usage: vk.BufferUsageFlags, memory_usage: vma.MemoryUsage, host_direct: bool) -> int {
	if host_direct || memory_usage == .CPU_ONLY || memory_usage == .CPU_TO_GPU || memory_usage == .GPU_TO_CPU {
		return 0
	}
	if .STORAGE_BUFFER in usage || .VERTEX_BUFFER in usage || .INDEX_BUFFER in usage || .INDIRECT_BUFFER in usage {
		return 2
	}
	if .TRANSFER_SRC in usage || .TRANSFER_DST in usage {
		return 0
	}
	return 1
}

@(private)
vulkan_buffer_pool_for :: proc(create_info: vk.BufferCreateInfo, alloc_info: vma.AllocationCreateInfo, bucket: int) -> vma.Pool {
	if BF_GPU_STATE.vulkan.allocator == nil do return nil
	mem_type: u32
	if vma.FindMemoryTypeIndexForBufferInfo(BF_GPU_STATE.vulkan.allocator, create_info, alloc_info, &mem_type) != .SUCCESS {
		return nil
	}
	if int(mem_type) >= len(BUFFER_POOLS) do return nil
	bucket_index := clamp(bucket, 0, len(BUFFER_POOLS[0]) - 1)
	if BUFFER_POOLS[mem_type][bucket_index] != nil do return BUFFER_POOLS[mem_type][bucket_index]
	pool_info := vma.PoolCreateInfo {
		memoryTypeIndex = mem_type,
		priority        = BUFFER_POOL_PRIORITIES[bucket_index],
	}
	pool: vma.Pool
	if vma.CreatePool(BF_GPU_STATE.vulkan.allocator, pool_info, &pool) != .SUCCESS {
		return nil
	}
	BUFFER_POOLS[mem_type][bucket_index] = pool
	return pool
}

vulkan_buffer_pools_shutdown :: proc() {
	if BF_GPU_STATE.vulkan.allocator == nil {
		BUFFER_POOLS = {}
		return
	}
	for i in 0 ..< len(BUFFER_POOLS) {
		for b in 0 ..< len(BUFFER_POOLS[i]) {
			if BUFFER_POOLS[i][b] != nil do vma.DestroyPool(BF_GPU_STATE.vulkan.allocator, BUFFER_POOLS[i][b])
		}
	}
	BUFFER_POOLS = {}
}

vulkan_create_buffer :: proc(
	size: vk.DeviceSize,
	usage: vk.BufferUsageFlags,
	memory_usage: vma.MemoryUsage,
	host_direct: bool = false,
) -> (
	Vulkan_Buffer,
	bool,
) {
	result := Vulkan_Buffer{}
	original_usage := memory_usage
	// AUTO_PREFER_DEVICE allows host-visible device-local memory on UMA / ReBAR;
	// GPU_ONLY is deprecated and equivalent on discrete GPUs.
	usage_mode := memory_usage
	if usage_mode == .GPU_ONLY {
		usage_mode = .AUTO_PREFER_DEVICE
	}
	// Mapped host buffers must not probe the device-local host-visible heap:
	// CPU_TO_GPU prefers DEVICE_LOCAL, and on discrete GPUs with a small BAR
	// window a large request fails OOM before VMA falls back to system memory.
	// CPU_ONLY guarantees coherent host-visible memory without the preference.
	if usage_mode == .CPU_TO_GPU {
		usage_mode = .CPU_ONLY
	}
	sharing_mode, sharing_count, sharing_families := vulkan_resource_sharing()
	create_info := vk.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = size,
		usage                 = usage,
		sharingMode           = sharing_mode,
		queueFamilyIndexCount = sharing_count,
		pQueueFamilyIndices   = &sharing_families[0] if sharing_count > 0 else nil,
	}
	bucket := vulkan_buffer_priority_bucket(usage, original_usage, host_direct)
	allocation_info := vma.AllocationCreateInfo {
		usage = usage_mode,
		priority = BUFFER_POOL_PRIORITIES[bucket],
	}
	allocation_info.requiredFlags = {}
	if host_direct {
		allocation_info.requiredFlags = {.HOST_VISIBLE}
		allocation_info.flags = {.MAPPED, .HOST_ACCESS_SEQUENTIAL_WRITE}
	}
	if BF_GPU_STATE.vulkan.memory_priority_available && original_usage == .GPU_ONLY && !host_direct {
		if pool := vulkan_buffer_pool_for(create_info, allocation_info, bucket); pool != nil {
			allocation_info.pool = pool
		}
	}

	vk_result := vma.CreateBuffer(BF_GPU_STATE.vulkan.allocator, create_info, allocation_info, &result.buffer, &result.allocation, nil)
	if vk_result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] Failed to create buffer! %v", vk_result)
		return result, false
	}

	result.size = size
	if host_direct {
		info := vma.AllocationInfo{}
		vma.GetAllocationInfo(BF_GPU_STATE.vulkan.allocator, result.allocation, &info)
		result.mapped = info.pMappedData
		if result.mapped == nil {
			_ = vma.MapMemory(BF_GPU_STATE.vulkan.allocator, result.allocation, &result.mapped)
		}
	}

	// Querying a buffer without SHADER_DEVICE_ADDRESS is a validation error.
	if .SHADER_DEVICE_ADDRESS in usage {
		address_info := vk.BufferDeviceAddressInfo {
			sType = .BUFFER_DEVICE_ADDRESS_INFO,
			buffer = result.buffer,
		}
		result.device_address = vk.GetBufferDeviceAddress(BF_GPU_STATE.vulkan.device, &address_info)
	}
	return result, true
}

// Immediate release for the deferred-destruction queue and idle shutdown paths.
// Safe to call with a zeroed Vulkan_Buffer.
vulkan_destroy_buffer_now :: proc(buf: ^Vulkan_Buffer) {
	if buf == nil do return
	if buf.buffer != {} && BF_GPU_STATE.vulkan.allocator != nil {
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, buf.buffer, buf.allocation)
	}
	buf^ = {}
}
