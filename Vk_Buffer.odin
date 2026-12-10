// BF_GPU/Vk_Buffer.odin
//
// Persistent GPU buffer lifecycle. Each Gpu_Buffer_Kind maps to a stride and
// initial element capacity in VULKAN_BUFFER_LAYOUT; the shader side reads the
// pool through a buffer_reference whose stride must match, so a drift between
// the Odin struct and the GLSL declaration is a hard error.
//
// vulkan_upload_scene runs once per frame and copies the live Render_Scene
// pools according to each kind's Upload_Policy (static revision-gated, dirty
// ranges, GPU-written, or per-frame). Capacity growth resizes through the
// deferred-destruction queue and refreshes the frame address mirror.

#+feature dynamic-literals
package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:fmt"
import "core:log"
import "core:mem"
import "core:sort"
import vk "vendor:vulkan"


// Vulkan_Buffer is the backend-side handle reached through VULKAN_BUFFER_MAP.
//
// When `arena != nil` the entry is a suballocation: `buffer == arena.buffer`,
// `allocation == arena.allocation`, and `device_address == arena.device_address
// + arena_offset`. Uploads copy into `arena.buffer` at `arena_offset`; destroy
// calls gpu_arena_free instead of vma.DestroyBuffer.
Vulkan_Buffer :: struct {
	buffer:         vk.Buffer,
	allocation:     vma.Allocation,
	size:           vk.DeviceSize,
	device_address: vk.DeviceAddress,
	// Host-side usage from create_asset_buffer, for upload attribution in
	// diagnostics. Zero for buffers created without a host-side kind.
	usage_flags:    Gpu_Buffer_Usage,
	// Arena backref (nil for buffers with their own VkBuffer).
	arena:          ^GPU_Arena,
	arena_offset:   vk.DeviceSize,
	arena_size:     vk.DeviceSize,
}

Gpu_Buffer_Description :: struct {
	size:         vk.DeviceSize,
	capacity:     u64,
	stride:       u32,
	usage:        vk.BufferUsageFlags,
	memory_usage: vma.MemoryUsage,
}

// Layout table: per-kind stride + initial capacity. The shader-side
// buffer_reference stride must match .stride; see tests_scene_upload.odin for
// the parity assertions.

@(private)
VULKAN_BUFFER_LAYOUT: map[Gpu_Buffer_Kind]Gpu_Buffer_Description

@(private)
vulkan_buffer_layout_init :: proc() {
	// Re-init safe: clear the underlying storage so a repeated
	// dynamic-literal assignment doesn't leak the previous hash map.
	clear(&VULKAN_BUFFER_LAYOUT)
	VULKAN_BUFFER_LAYOUT = {
		// Streaming pools are pre-sized to the same floors as Scene.odin's
		// STREAM_* constants. Growing these mid-stream reallocates the GPU
		// buffer and invalidates the other frame slot's device address.
		.Global_Instance_Index                  = {capacity = 1_048_576, stride = 4},
		.Global_Instance_Meta                   = {capacity = 1_048_576, stride = size_of(Gpu_Instance_Meta)},
		.Global_Indirect_Command                = {capacity = 65_536, stride = size_of(GPU_Indirect_Command)},
		.Global_Indirect_Command_Descriptor     = {capacity = 65_536, stride = size_of(Gpu_Mesh_Draw_Descriptor)},
		.Global_Meshlet_Indirect_Command        = {capacity = 4_096, stride = size_of(GPU_Meshlet_Indirect_Command)},
		.Global_Meshlet_Draw_Descriptor         = {capacity = 4_096, stride = size_of(Gpu_Mesh_Draw_Descriptor)},
		.Global_Draw_Count                      = {capacity = 1,    stride = 4},

		.Global_Model_Allocation                = {capacity = 16_384, stride = size_of(Gpu_Model_Allocation)},
		.Global_Mesh_Allocation                 = {capacity = 65_536, stride = size_of(Gpu_Mesh_Allocation)},

		.Global_Compact_Indirect_Command        = {capacity = 65_536, stride = size_of(GPU_Indirect_Command)},
		.Global_Compact_Indirect_Command_Descriptor = {capacity = 65_536, stride = 4},
		.Global_Compact_Draw_Count              = {capacity = u64(COMPACT_DRAW_CLASS_COUNT), stride = 4},
		// One draw group per (mesh, material, lod, raster, pipeline, domain); a
		// Bistro-class map has ~19k. The old 4096 floor resized mid-stream, which
		// corrupts in-flight GPU state (driver crash inside nvoglv64).
		.Global_Draw_Group                      = {capacity = 65_536, stride = size_of(Gpu_Draw_Group)},

		.Camera_Visible_Index                  = {capacity = 64,   stride = 4},
		.Camera_Pool                            = {capacity = 16,   stride = size_of(Gpu_Camera)},
		.Camera_Sparse_Map                      = {capacity = 4096, stride = 4},

		.Transform_Pool                        = {capacity = 16_384, stride = size_of(Gpu_Transform_Component)},
		.Transform_Sparse_Map                   = {capacity = 65_536, stride = 4},
		.Transform_Model_Link                   = {capacity = 16_384, stride = size_of(Gpu_Transform_Model_Link)},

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
		.Model_Visible_Index                    = {capacity = 16_384, stride = 4},

		.Animation_Address                     = {capacity = 64,   stride = size_of(Gpu_Animation_Addresses)},
		.Animation_Pool                         = {capacity = 64,   stride = size_of(Gpu_Animation_Component)},
		.Animation_Sparse_Map                   = {capacity = 4096, stride = 4},

		// Skinned-model table and the shared palette blocks. The palette is
		// grown by the upload pass to hold one mat3x4 per joint across every
		// skinned asset; the compute pass writes it and the vertex shader reads
		// it through each model entry's palette address.
		.Skin_Model                             = {capacity = 64,   stride = size_of(Gpu_Skin_Model)},
		.Skin_Palette                           = {capacity = 4096, stride = size_of(Gpu_Skin_Palette)},
		.Skin_Clip                              = {capacity = 256,  stride = size_of(Gpu_Skin_Clip)},
		.Skin_Instance                          = {capacity = 4096, stride = size_of(Gpu_Skin_Instance)},
		.Skin_Instance_Sparse_Map               = {capacity = 4096, stride = 4},
		.Anim_Params                            = {capacity = 4096, stride = size_of(Gpu_Anim_Params)},
		.Anim_Graph                             = {capacity = 64,   stride = size_of(Gpu_Anim_Graph)},
		.Anim_State_Input                       = {capacity = 4096, stride = size_of(Gpu_Anim_State_Input)},
		.Anim_Runtime_State                     = {capacity = 4096, stride = size_of(Gpu_Anim_Runtime_State)},

		// Material / pipeline lookup get one entry per (model, mesh). A Bistro-class
		// map has ~21k meshes, so the old 4096 floor resized mid-stream around the
		// 600th model.
		.Material_Pool                          = {capacity = 4096, stride = size_of(Gpu_Material)},
		.Material_Lookup                        = {capacity = 65_536, stride = 4},
		.Pipeline_Lookup                        = {capacity = 65_536, stride = 4},

		// Forward+ lights (Stage 6). The 64-byte light structs keep the
		// std430 array stride 16-byte aligned.
		.Direction_Light_Pool                   = {capacity = 64,   stride = size_of(Gpu_Directional_Light)},
		.Point_Light_Pool                       = {capacity = 256,  stride = size_of(Gpu_Point_Light)},
		.Spot_Light_Pool                        = {capacity = 256,  stride = size_of(Gpu_Spot_Light)},
		.Light_Sparse_Map                       = {capacity = 4096, stride = 4},
		// GPU particles (Stage 22). The emitter pool is host-uploaded; the
		// instance/indirect buffers are GPU-written by the simulation pass.
		.Particle_Emitter_Pool                  = {capacity = 64, stride = size_of(Gpu_Particle_Emitter)},
		.Particle_Instance                      = {capacity = PARTICLE_INSTANCE_CAPACITY, stride = size_of(Gpu_Particle_Instance)},
		.Particle_Indirect                      = {capacity = 2, stride = size_of(Gpu_Particle_Draw_Command)},
		// Clustered Forward+ (Stage 9b). Range entries are one per
		// (tile, depth slice); the index pools are sized by the per-cluster
		// factors so a dense cluster can draw on more than its share of the
		// global list. The upload pass grows these when the viewport changes.
		// 8192 tiles x 16 slices covers 1920x1080 (120x68).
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

		// Stage 7 post chain. The histogram holds 256 luminance bins plus a
		// sample counter; the state buffer is one Gpu_Exposure_State.
		.Exposure_Histogram                     = {capacity = 257, stride = 4},
		.Exposure_State                         = {capacity = 1, stride = 16},
	}
}

// gpu_buffer_descriptions returns the real per-kind layout. A missing kind
// falls back to 4-byte scratch so a new enum entry still yields a usable buffer.
gpu_buffer_descriptions :: proc(kind: Gpu_Buffer_Kind) -> Gpu_Buffer_Description {
	desc, ok := VULKAN_BUFFER_LAYOUT[kind]
	if !ok || desc.stride == 0 {
		desc = Gpu_Buffer_Description{capacity = 16, stride = 4}
	}
	desc.size = vk.DeviceSize(desc.capacity * u64(desc.stride))
	return desc
}

// vulkan_resize_buffer allocates a new persistent buffer for `kind` sized to
// at least new_capacity elements (rounded up to a power of two) and returns it.
// The caller swaps VULKAN_BUFFER_MAP / frame.buffers and is responsible for
// retiring the old buffer through the deferred queue.
vulkan_resize_buffer :: proc(kind: Gpu_Buffer_Kind, new_capacity: u64) -> (Vulkan_Buffer, bool) {
	if !VULKAN_STATE.initialized || VULKAN_STATE.allocator == nil do return {}, false
	desc := gpu_buffer_descriptions(kind)
	stride := u64(desc.stride)
	if stride == 0 do stride = 4

	// Round up to the next power of two so allocator behaviour is
	// predictable and reallocations after small growths don't churn.
	capacity := max(new_capacity, 16)
	if (capacity & (capacity - 1)) != 0 {
		capacity *= 2
		for (capacity & (capacity - 1)) != 0 do capacity += 1
	}

	new_size := vk.DeviceSize(capacity * stride)
	if msg := vulkan_validate_buffer_size(kind, u64(new_size), desc.stride); msg != "" {
		log.errorf("[BF_GPU/Vulkan] resize_buffer rejected: %s", msg)
		return {}, false
	}

	vbuf, ok := vulkan_create_buffer(
		new_size,
		vulkan_persistent_buffer_usage(kind),
		.GPU_ONLY,
	)
	if !ok do return {}, false

	// Swap: the caller holds the OLD handle in VULKAN_BUFFER_MAP and updates
	// it after flushing the old contents into the new buffer.
	_ = desc
	return vbuf, true
}

// Lifecycle. init creates every per-kind buffer and populates the frame address
// mirror; destroy releases them (with vkDeviceWaitIdle already issued).

// Dirty_Range is a half-open element range [first, last) inside a pool; the
// upload path records one vkCmdCopyBuffer per range.
Dirty_Range :: struct {
	first: u32, // inclusive element index
	last:  u32, // exclusive element index
}

// Per-pool upload cursor. The host copy writes [0, dense_used); the GPU buffer
// is sized to capacity elements. First upload (last_uploaded_to == 0) copies
// the full range; later uploads touch only dirty slots / entities plus the
// grown tail [last_uploaded_to, dense_used). Resize resets the cursor.
//
// dirty_slots is used by Transform_Pool / Model_Pool; dirty_entities by the
// entity-indexed sparse maps. ranges / bytes / copies are diagnostics from the
// last upload. last_upload mirrors the GPU contents of a Per_Frame kind.
@(private)
Vulkan_Upload_Cursor :: struct {
	dense_used:      u32, // last GPU-side element count
	capacity:        u64, // current GPU buffer element capacity (== frame.buffers[kind].capacity)
	last_uploaded_to: u32, // exclusive end of the last per-frame range
	// Asset-side revision this pool was last uploaded at. Static / streaming
	// pools compare it against GPU_Scene.kind_revision[kind] and skip the copy
	// when nothing changed. ~0 forces the first upload.
	revision:        u64,
	dirty_slots:     [dynamic]u32, // slot indices needing upload
	dirty_entities:  [dynamic]u32, // entity indices needing upload
	// Arbitrary host-marked ranges (chunk mirrors and other array pools).
	dirty_ranges:    [dynamic]Dirty_Range,
	ranges:          [dynamic]Dirty_Range, // last computed ranges (diagnostics)
	// Reused per-upload range scratch. Kept on the cursor so the hot path does
	// not allocate a temporary list for every pool every frame.
	scratch_ranges:  [dynamic]Dirty_Range,
	bytes:           u64, // bytes uploaded by the last call (diagnostics)
	copies:          u32, // vkCmdCopyBuffer calls issued by the last call
	// Mirror of the last host bytes copied for a Per_Frame kind. An unchanged
	// pool skips the staging copy + barrier entirely; invalidated on resize
	// and by vulkan_reset_dirty.
	last_upload:        [dynamic]u8,
	last_upload_stride: u32,
}

@(private)
VULKAN_UPLOAD_CURSORS: [Gpu_Buffer_Kind.COUNT]Vulkan_Upload_Cursor

// Second cursor set, swapped with VULKAN_UPLOAD_CURSORS each frame alongside
// the physical buffers (vulkan_upload_swap_slot_cursors).
@(private)
VULKAN_UPLOAD_CURSORS_OTHER: [Gpu_Buffer_Kind.COUNT]Vulkan_Upload_Cursor

// vulkan_upload_swap_slot_cursors exchanges the active and other cursor sets.
// Must stay in lockstep with frame_context_swap_slot_buffers so each cursor
// describes the physical buffer it belongs to.
vulkan_upload_swap_slot_cursors :: proc() {
	for kind in Gpu_Buffer_Kind {
		if kind == .COUNT {break}
		if !gpu_buffer_is_per_slot(kind) || !persistent_buffers_double_buffered() do continue
		VULKAN_UPLOAD_CURSORS[kind], VULKAN_UPLOAD_CURSORS_OTHER[kind] =
			VULKAN_UPLOAD_CURSORS_OTHER[kind], VULKAN_UPLOAD_CURSORS[kind]
	}
}

// Dirty-range table mirrors the per-frame added/updated/removed sets from
// Render_Scene. Invariant: after each upload last_uploaded_to <= dense_used.
@(private)
vulkan_persistent_buffer_usage :: proc(kind: Gpu_Buffer_Kind) -> vk.BufferUsageFlags {
	usage := vk.BufferUsageFlags{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .TRANSFER_DST, .TRANSFER_SRC}
	#partial switch kind {
	case .Global_Indirect_Command,
	     .Global_Meshlet_Indirect_Command,
	     .Global_Draw_Count,
	     .Global_Compact_Indirect_Command,
	     .Global_Compact_Draw_Count,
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
		if !vulkan_create_persistent_buffer(kind, &frame.buffers[kind], &VULKAN_UPLOAD_CURSORS[kind]) {
			return false
		}
		if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
			if !vulkan_create_persistent_buffer(kind, &frame.buffers_other[kind], &VULKAN_UPLOAD_CURSORS_OTHER[kind]) {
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

// vulkan_create_persistent_buffer creates one physical buffer for `kind`.
// Called once per kind per frame slot at startup.
@(private)
vulkan_create_persistent_buffer :: proc(
	kind: Gpu_Buffer_Kind,
	entry_out: ^Gpu_Buffer_Entry,
	cursor_out: ^Vulkan_Upload_Cursor,
) -> bool {
	desc := gpu_buffer_descriptions(kind)

	// Storage + device-address usage: the compute / mesh / vertex pipelines
	// read these through buffer_reference.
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
	// Reverse order so the upload cursors can be cleared safely.
	for i := int(Gpu_Buffer_Kind.COUNT) - 1; i >= 0; i -= 1 {
		kind := Gpu_Buffer_Kind(i)
		entry_handle := frame.buffers[kind].handle
		if entry_handle == Gpu_Buffer_Handle(0) {continue}
		vulkan_backend_destroy_buffer(entry_handle)
		frame.buffers[kind] = {}
		cursor := &VULKAN_UPLOAD_CURSORS[kind]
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
		other := &VULKAN_UPLOAD_CURSORS_OTHER[kind]
		delete(other.dirty_slots)
		delete(other.dirty_entities)
		delete(other.ranges)
		delete(other.scratch_ranges)
		delete(other.last_upload)
		other^ = {}
	}
}

// vulkan_mark_slot_dirty records a slot index to re-upload for `kind`. Use only
// for slot-indexed kinds (Transform_Pool, Model_Pool).
vulkan_mark_slot_dirty :: proc(kind: Gpu_Buffer_Kind, slot: u32) {
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &VULKAN_UPLOAD_CURSORS[kind]
	ensure_cursor_dirty_alloc(cursor)
	append(&cursor.dirty_slots, slot)
	// Per-slot kinds own two physical buffers, so the mark must reach both.
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &VULKAN_UPLOAD_CURSORS_OTHER[kind]
		ensure_cursor_dirty_alloc(other)
		append(&other.dirty_slots, slot)
	}
}

// vulkan_mark_entity_dirty records an entity index to re-upload for `kind`. Use
// only for entity-indexed kinds (Transform_Sparse_Map, Model_Sparse_Map).
// vulkan_mark_range_dirty marks [first, last) of an array pool for upload.
// Used by the chunk mirrors, where the changed entries are contiguous but are
// not addressed by slot or entity index.
vulkan_mark_range_dirty :: proc(kind: Gpu_Buffer_Kind, first, last: u32) {
	if first >= last do return
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &VULKAN_UPLOAD_CURSORS[kind]
	ensure_cursor_dirty_alloc(cursor)
	append(&cursor.dirty_ranges, Dirty_Range{first = first, last = last})
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &VULKAN_UPLOAD_CURSORS_OTHER[kind]
		ensure_cursor_dirty_alloc(other)
		append(&other.dirty_ranges, Dirty_Range{first = first, last = last})
	}
}

vulkan_mark_entity_dirty :: proc(kind: Gpu_Buffer_Kind, entity: u32) {
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &VULKAN_UPLOAD_CURSORS[kind]
	ensure_cursor_dirty_alloc(cursor)
	append(&cursor.dirty_entities, entity)
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &VULKAN_UPLOAD_CURSORS_OTHER[kind]
		ensure_cursor_dirty_alloc(other)
		append(&other.dirty_entities, entity)
	}
}

// ensure_cursor_dirty_alloc installs context.allocator on uninitialised dirty
// arrays (test paths / before vulkan_init) so the memory tracker sees matching
// allocator use.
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

// upload_cache_invalidate drops the content mirror and resets the asset revision
// so the next upload copies the full range again.
@(private)
upload_cache_invalidate :: proc(cursor: ^Vulkan_Upload_Cursor) {
	clear(&cursor.last_upload)
	cursor.last_upload_stride = 0
	cursor.revision = ~u64(0)
}

// vulkan_reset_dirty clears every dirty mark on a single kind without
// flushing. Used by tests and when a pool is wholesale-repopulated.
vulkan_reset_dirty :: proc(kind: Gpu_Buffer_Kind) {
	if int(kind) < 0 || int(kind) >= int(Gpu_Buffer_Kind.COUNT) do return
	cursor := &VULKAN_UPLOAD_CURSORS[kind]
	clear(&cursor.dirty_slots)
	clear(&cursor.dirty_entities)
	clear(&cursor.dirty_ranges)
	clear(&cursor.ranges)
	cursor.bytes = 0
	cursor.copies = 0
	upload_cache_invalidate(cursor)
	if gpu_buffer_is_per_slot(kind) && persistent_buffers_double_buffered() {
		other := &VULKAN_UPLOAD_CURSORS_OTHER[kind]
		clear(&other.dirty_slots)
		clear(&other.dirty_entities)
		clear(&other.ranges)
		other.bytes = 0
		other.copies = 0
		upload_cache_invalidate(other)
	}
}

// vulkan_last_upload_ranges returns the ranges[] emitted by the last upload.
vulkan_last_upload_ranges :: proc(kind: Gpu_Buffer_Kind) -> []Dirty_Range {
	cursor := &VULKAN_UPLOAD_CURSORS[kind]
	return cursor.ranges[:]
}

// vulkan_last_upload_bytes returns the byte count of the last upload.
vulkan_last_upload_bytes :: proc(kind: Gpu_Buffer_Kind) -> u64 {
	return VULKAN_UPLOAD_CURSORS[kind].bytes
}

// Per-frame scene upload. The command buffer must already be recording;
// vulkan_frame owns begin / end / submit.

// vulkan_upload_begin_frame zeroes per-kind telemetry so skipped kinds do not
// report last frame's bytes.
@(private)
vulkan_upload_begin_frame :: proc() {
	for kind in Gpu_Buffer_Kind {
		if kind == .COUNT do break
		cursor := &VULKAN_UPLOAD_CURSORS[kind]
		cursor.bytes = 0
		cursor.copies = 0
	}
}

// VULKAN_UPLOAD_COMPUTE_TARGET is set while vulkan_upload_scene records into
// the compute queue, whose barriers may not name graphics-only stages. The
// graphics submit's wait on compute_timeline publishes the writes instead.
@(private)
VULKAN_UPLOAD_COMPUTE_TARGET: bool

// vulkan_upload_barrier_stages returns the destination stage mask for an
// upload availability barrier on the queue currently recording.
@(private)
vulkan_upload_barrier_stages :: proc() -> vk.PipelineStageFlags2 {
	if VULKAN_UPLOAD_COMPUTE_TARGET do return {.COMPUTE_SHADER, .DRAW_INDIRECT}
	return {.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT}
}

// record_buffer_upload_barrier publishes transfer writes into a buffer to the
// shader / indirect stages that read it.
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

// vulkan_record_pool_upload copies `data[0..count)` into the persistent `kind`
// buffer according to the pool's Upload_Policy (Asset_Revision / Residency,
// Dirty_Ranges, Gpu_Written, Per_Frame). Returns false on resize failure.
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

	cursor := &VULKAN_UPLOAD_CURSORS[kind]
	grew := count > cursor.dense_used
	cursor.dense_used = max(cursor.dense_used, count)

	asset_revision: u64 = 0
	if gpu != nil do asset_revision = gpu.kind_revision[kind]

	// Resize if the persistent buffer no longer fits.
	if u64(count) > cursor.capacity {
		new_capacity := u64(count) * 2
		vbuf, ok := vulkan_resize_buffer(kind, new_capacity)
		if !ok do return false

		// Retire the old buffer through the deferred queue so in-flight work
		// still using its device address can finish before VMA frees the memory.
		// Tag with graphics_timeline_value; vulkan_collect_garbage reaps it once
		// the GPU reaches that value.
		old_handle := frame.buffers[kind].handle
		old_entry := VULKAN_BUFFER_MAP[old_handle]
		if old_entry != nil {
			delete_key(&VULKAN_BUFFER_MAP, old_handle)
			vulkan_defer_buffer_destruction(
				old_entry,
				VULKAN_STATE.graphics_timeline_value,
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
			capacity    = cursor.capacity + (cursor.capacity >> 1), // approx; real value lives in resizer
			stride      = stride,
		}
		// The resizer records the real capacity via the buffer entry,
		// not the cursor. Sync the cursor so subsequent resize checks
		// use the correct floor.
		cursor.capacity = u64(count) * 2
		cursor.last_uploaded_to = 0 // full-range copy next
		upload_cache_invalidate(cursor) // new buffer has no contents
		refresh_frame_addresses(frame)
		return vulkan_record_pool_upload(cmd_buffer, frame, gpu, kind, data, count, stride)
	}

	policy := effective_upload_policy(gpu, kind)

	// GPU-owned pools: the culling reset / shading passes write these every
	// frame, so the host has nothing to copy once the buffer fits.
	if policy == .Gpu_Written {
		clear(&cursor.dirty_slots)
		clear(&cursor.dirty_entities)
		clear(&cursor.dirty_ranges)
		clear(&cursor.ranges)
		cursor.bytes = 0
		cursor.copies = 0
		frame.buffers[kind].capacity = cursor.capacity
		return true
	}

	// Static / residency pools test the asset revision (bumped by
	// gpu_scene_mark_asset_dirty); a grown pool also forces the copy.
	if policy == .Asset_Revision || policy == .Residency {
		if !grew && cursor.revision == asset_revision {
			cursor.bytes = 0
			cursor.copies = 0
			cursor.last_uploaded_to = max(cursor.last_uploaded_to, count)
			frame.buffers[kind].capacity = cursor.capacity
			return true
		}
	}

	// Per-frame pools compare the host bytes against the last copy written and
	// skip the staging copy + barrier when identical (resize invalidated it).
	if policy == .Per_Frame {
		byte_count := int(count) * int(stride)
		src := mem.byte_slice(data, byte_count)
		if cursor.last_upload_stride == stride &&
		   len(cursor.last_upload) == byte_count &&
		   mem.compare(cursor.last_upload[:], src) == 0 {
			clear(&cursor.dirty_slots)
			clear(&cursor.dirty_entities)
			clear(&cursor.dirty_ranges)
			clear(&cursor.ranges)
			cursor.bytes = 0
			cursor.copies = 0
			cursor.last_uploaded_to = max(cursor.last_uploaded_to, count)
			frame.buffers[kind].capacity = cursor.capacity
			return true
		}
		resize(&cursor.last_upload, byte_count)
		copy(cursor.last_upload[:], src)
		cursor.last_upload_stride = stride
	}

	// Build the dirty range set from dirty slots, dirty entities, and the
	// grown tail [last_uploaded_to, count). Whole-range policies upload
	// [0, count) directly. The scratch list lives on the cursor so this hot
	// path does not allocate a fresh list for every pool every frame.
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

	// Cap to the live pool so a stale dirty index cannot push past the buffer.
	for &r in ranges_buf {
		if r.last > count do r.last = count
	}

	if len(ranges_buf) > 1 {
		merge_overlapping_ranges(ranges_buf)
	}

	if len(ranges_buf) == 0 {
		// Nothing changed this frame.
		clear(&cursor.dirty_slots)
		clear(&cursor.dirty_entities)
		clear(&cursor.dirty_ranges)
		clear(&cursor.ranges)
		cursor.bytes = 0
		cursor.copies = 0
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

	// One vkCmdCopyBuffer per range keeps dirty granularity at the range level
	// instead of staging the whole pool.
	total_bytes: u64 = 0
	issued: u32 = 0
	for r in ranges_buf {
		bc := u64(r.last - r.first) * u64(stride)
		if bc == 0 do continue
		total_bytes += bc
		issued += 1

		ring_size := align_up_u64(bc, 4)
		ring_slot := u32(VULKAN_STATE.frame_index)
		src_buffer, src_offset, src_ptr, ring_ok := vulkan_upload_ring_alloc(
			ring_slot,
			ring_size,
			4,
		)
		if ring_ok {
			src_base := rawptr(uintptr(data) + uintptr(r.first) * uintptr(stride))
			mem.copy(src_ptr, src_base, int(bc))
			} else {
				// Cold path: one-shot staging buffer for this range only. The copy is
				// recorded into the frame command buffer, which is submitted after this
				// function returns, so the staging buffer must outlive that submission.
				// Destroying it here (as before) freed it before the GPU read it.
				src_base := rawptr(uintptr(data) + uintptr(r.first) * uintptr(stride))
				staging, staging_alloc, staging_ok := vulkan_create_staging_buffer(
					src_base,
					bc,
				)
				if !staging_ok do return false
				vulkan_asset_staging_defer(
					staging, staging_alloc, bc,
					VULKAN_STATE.graphics_timeline_value + 1, true,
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

	// Diagnostics + cursor housekeeping.
	clear(&cursor.ranges)
	for r in ranges_buf do append(&cursor.ranges, r)
	cursor.bytes = total_bytes
	cursor.copies = issued
	cursor.revision = asset_revision
	cursor.last_uploaded_to = max(cursor.last_uploaded_to, count)
	clear(&cursor.dirty_slots)
	clear(&cursor.dirty_entities)
	clear(&cursor.dirty_ranges)

	// Update live metric on the entry; reflect the current dense count.
	frame.buffers[kind].capacity = cursor.capacity
	gpu_scene_record_domain_upload(
		gpu,
		gpu_buffer_domain(kind),
		total_bytes,
		u64(issued),
	)
	diag_record_upload_bandwidth_with_kind(
		.Frame_Transient,
		MODULE_STATE_VALUE.frame_ctx.frame_idx,
		total_bytes,
	)
	return true
}

// vulkan_record_scalar_upload records a single 32-bit value (count = 1) into a
// *_Count buffer.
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

// vulkan_pool_reserve grows a GPU-written pool to at least `count` elements
// without uploading anything. Its marker pointer is never read.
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

// vulkan_device_local_budget returns the device-local heap's current usage and
// budget in bytes (VK_EXT_memory_budget when enabled, otherwise VMA's own
// allocation estimate against the heap size). The asset loader uses the
// difference to admit reduced-mip textures when VRAM headroom is low instead of
// exhausting the device. ok=false when no device-local heap is known.
vulkan_device_local_budget :: proc() -> (used: u64, budget: u64, ok: bool) {
	if VULKAN_STATE.allocator == nil || VULKAN_STATE.physical_device == nil do return 0, 0, false

	mem: vk.PhysicalDeviceMemoryProperties
	vk.GetPhysicalDeviceMemoryProperties(VULKAN_STATE.physical_device, &mem)

	budgets: [vk.MAX_MEMORY_HEAPS]vma.Budget
	vma.GetHeapBudgets(VULKAN_STATE.allocator, &budgets[0])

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

// vulkan_upload_scene flushes every populated pool into the persistent GPU
// buffers. Returns false on allocation failure (caller logs and skips).
// sortable_u32_from_f32 mirrors floatToSortableUint in AtomicFloatUtils.glsl:
// the encoding preserves float ordering under unsigned comparison, which the
// culling shaders' atomic min/max on the scene AABB rely on.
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
	if !VULKAN_STATE.initialized do return false

	// Record into the compute queue's barrier vocabulary for this call only, so
	// the flag cannot leak into other upload sites.
	previous_compute_target := VULKAN_UPLOAD_COMPUTE_TARGET
	VULKAN_UPLOAD_COMPUTE_TARGET = compute_target
	defer VULKAN_UPLOAD_COMPUTE_TARGET = previous_compute_target

	// Snapshot arena stats into diagnostics (cheap; no command-buffer effect).
	gpu_arena_record_used_to_diagnostics()

	// Start this frame's per-domain upload accounting from zero.
	gpu_scene_begin_domain_frame(gpu)
	vulkan_upload_begin_frame()

	// Zero this slot's GPU culling counters. The geometry reset shader also
	// clears them on the GPU culling path, but the CPU visibility bridge skips
	// that pass, so the Forward+ light slots must start at zero either way.
	vulkan_culling_stats_clear(int(VULKAN_STATE.frame_index))

	// Point the counters at this frame slot's host-visible array.
	frame.frame_ctx.culling_stats_buffer_addr = vulkan_culling_stats_addr(int(VULKAN_STATE.frame_index))

	// Reset this slot's VT feedback header and publish its address; material
	// shaders append page requests during shading, sampled next time the slot
	// completes. The page table carries the per-texture LOD clamp.
	vulkan_vt_feedback_clear(int(VULKAN_STATE.frame_index))
	frame.frame_ctx.vt_feedback_buffer_addr = vulkan_vt_feedback_addr(int(VULKAN_STATE.frame_index))
	frame.frame_ctx.vt_page_table_buffer_addr = vulkan_vt_page_table_addr(int(VULKAN_STATE.frame_index))
	frame.frame_ctx.vt_residency_buffer_addr = vulkan_vt_residency_addr(int(VULKAN_STATE.frame_index))
	if !VT_FB_ADDR_LOGGED {
		VT_FB_ADDR_LOGGED = true
		fmt.printfln(
			"[BF_GPU/VT] feedback addr=0x%X page_table addr=0x%X residency addr=0x%X",
			frame.frame_ctx.vt_feedback_buffer_addr,
			frame.frame_ctx.vt_page_table_buffer_addr,
			frame.frame_ctx.vt_residency_buffer_addr,
		)
	}

	// Record the streamed tile and dirty page-table/residency copies the pump
	// staged into this upload pass; no separate submit is made for them.
	vulkan_vt_record_frame_uploads(cmd_buffer)

	ok := true

	// Transform pool + sparse map.
	if len(gpu.transforms.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Transform_Pool,
			raw_data(gpu.transforms.data),
			u32(len(gpu.transforms.data)),
			size_of(Gpu_Transform_Component),
		)
	}
	if len(gpu.sparse.transforms.entity_to_dense) > 0 {
		// Sparse maps hold one u32 per entity id; slots >= entity_count read
		// as INVALID_INDEX on the shader side.
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Transform_Sparse_Map,
			raw_data(gpu.sparse.transforms.entity_to_dense),
			u32(len(gpu.sparse.transforms.entity_to_dense)),
			4,
		)
	}

	// Model pool + sparse map.
	if len(gpu.models.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Model_Pool,
			raw_data(gpu.models.data),
			u32(len(gpu.models.data)),
			size_of(Gpu_Model_Component),
		)
	}
	if len(gpu.sparse.models.entity_to_dense) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Model_Sparse_Map,
			raw_data(gpu.sparse.models.entity_to_dense),
			u32(len(gpu.sparse.models.entity_to_dense)),
			4,
		)
	}

	// Cameras.
	if len(gpu.cameras.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Camera_Pool,
			raw_data(gpu.cameras.data),
			u32(len(gpu.cameras.data)),
			size_of(Gpu_Camera),
		)
	}
	if len(gpu.sparse.cameras.entity_to_dense) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Camera_Sparse_Map,
			raw_data(gpu.sparse.cameras.entity_to_dense),
			u32(len(gpu.sparse.cameras.entity_to_dense)),
			4,
		)
	}

	// Forward+ light pools and the entity lookup. Rebuilt every frame; the
	// per-frame content comparison skips the copy when the lights are static.
	if len(gpu.directional_lights) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Direction_Light_Pool,
			raw_data(gpu.directional_lights),
			u32(len(gpu.directional_lights)),
			size_of(Gpu_Directional_Light),
		)
	}
	if len(gpu.point_lights) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Point_Light_Pool,
			raw_data(gpu.point_lights),
			u32(len(gpu.point_lights)),
			size_of(Gpu_Point_Light),
		)
	}
	if len(gpu.spot_lights) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Spot_Light_Pool,
			raw_data(gpu.spot_lights),
			u32(len(gpu.spot_lights)),
			size_of(Gpu_Spot_Light),
		)
	}
	if len(gpu.particle_emitters) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Particle_Emitter_Pool,
			raw_data(gpu.particle_emitters),
			u32(len(gpu.particle_emitters)),
			size_of(Gpu_Particle_Emitter),
		)
	}
	if len(gpu.light_sparse_map) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Light_Sparse_Map,
			raw_data(gpu.light_sparse_map),
			u32(len(gpu.light_sparse_map)),
			4,
		)
	}

	// Static chunks. Uploaded wholesale; chunks are small (<= 256 entries).
	if len(gpu.static_chunks) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Static_Chunk_Data,
			raw_data(gpu.static_chunks),
			u32(len(gpu.static_chunks)),
			size_of(Gpu_Static_Chunk),
		)
	}
	ok &= vulkan_record_scalar_upload(
		cmd_buffer,
		frame,
		gpu,
		.Static_Chunk_Count,
		u32(len(gpu.static_chunks)),
	)
	// Chunk-local -> render-slot list the static-model culling pass reads.
	if len(gpu.chunk_instances) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Static_Chunk_Instance_Index,
			raw_data(gpu.chunk_instances),
			u32(len(gpu.chunk_instances)),
			4,
		)
	}
	// Multi-cell claim table: one u32 per render slot. GPU-owned, so only the
	// backing buffer is sized here; the reset pass clears it every cull run.
	if gpu.frame_instance_slots > 0 {
		ok &= vulkan_pool_reserve(
			cmd_buffer, frame, gpu, .Static_Chunk_Claim, gpu.frame_instance_slots, 4,
		)
	}
	frame.frame_ctx.static_chunk_claim_count = gpu.frame_instance_slots

	// Hierarchical chunk candidates, decided in render_upload_scene_step. The
	// shader falls back to direct indexing when the enabled flag is zero.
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

	// Indirect-count buffer (prompt 05). .Global_Draw_Count is the
	// single u32 the indirect-count draw commands read to decide
	// how many per-bucket draws to issue. The host-side estimate is
	// the count of non-empty traditional buckets, which is also a
	// valid maxDrawCount for the meshlet pass (the draw command
	// itself sizes the per-call region by stride, so a single shared
	// value is fine).
	//
	// We upload the conservative ceiling here so a brand-new frame
	// (where the culling reset has not yet run) issues the right
	// number of draws; the reset + culling chain immediately
	// overwrites the same slot with the true compacted count. The
	// draw call comes AFTER both writes so the value the GPU reads
	// is the culling-chain output, not the host-side value.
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

	// Materials / pipeline lookup.
	if len(gpu.materials.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Material_Pool,
			raw_data(gpu.materials.data),
			u32(len(gpu.materials.data)),
			size_of(Gpu_Material),
		)
	}
	if len(gpu.material_lookup.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Material_Lookup,
			raw_data(gpu.material_lookup.data),
			u32(len(gpu.material_lookup.data)),
			4,
		)
	}
	if len(gpu.pipeline_lookup.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Pipeline_Lookup,
			raw_data(gpu.pipeline_lookup.data),
			u32(len(gpu.pipeline_lookup.data)),
			4,
		)
	}

	// Model addresses. The (entity) sparse + slot index already live in
	// the model sparse map; the addresses buffer carries the per-model
	// pointer slab populated when the asset upload resolved.
	if len(gpu.model_addresses.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Model_Address,
			raw_data(gpu.model_addresses.data),
			u32(len(gpu.model_addresses.data)),
			size_of(Gpu_Model_Addresses),
		)
	}

	// Skinned assets: global clip table, per-asset model table, per-slot
	// instance table and the entity -> slot sparse map. The palette buffer is
	// GPU-written by the skinning pass, so only its capacity is seeded.
	if len(gpu.skin_clip_table) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Skin_Clip,
			raw_data(gpu.skin_clip_table),
			u32(len(gpu.skin_clip_table)),
			size_of(Gpu_Skin_Clip),
		)
	}
	if len(gpu.skin_models) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Skin_Model,
			raw_data(gpu.skin_models),
			u32(len(gpu.skin_models)),
			size_of(Gpu_Skin_Model),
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
	if len(gpu.skin_instance_sparse) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Skin_Instance_Sparse_Map,
			raw_data(gpu.skin_instance_sparse),
			u32(len(gpu.skin_instance_sparse)),
			4,
		)
	}
	if len(gpu.anim_params) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Anim_Params,
			raw_data(gpu.anim_params),
			u32(len(gpu.anim_params)),
			size_of(Gpu_Anim_Params),
		)
	}
	if len(gpu.anim_graphs) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Anim_Graph,
			raw_data(gpu.anim_graphs),
			u32(len(gpu.anim_graphs)),
			size_of(Gpu_Anim_Graph),
		)
	}
	if len(gpu.anim_state_inputs) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer, frame, gpu,
			.Anim_State_Input,
			raw_data(gpu.anim_state_inputs),
			u32(len(gpu.anim_state_inputs)),
			size_of(Gpu_Anim_State_Input),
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
	// Without the palette pass the vertex shader must not read an unwritten
	// palette block; a zero address makes it fall back to the undeformed vertex.
	if !vulkan_skin_initialized() do frame.frame_ctx.skin_palette_buffer_addr = 0

	// Model allocation table. The culling shaders read it via
	// GET_MODEL_ALLOC(globalModelAllocationBufferAddr, modelIndex); without
	// it the mesh allocation range is garbage.
	if len(gpu.model_allocations.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Model_Allocation,
			raw_data(gpu.model_allocations.data),
			u32(len(gpu.model_allocations.data)),
			size_of(Gpu_Model_Allocation),
		)
	}

	// Mesh allocation table: four LOD slots per (model, mesh). The mesh
	// culling shader both reads it and atomicAdds the per-command instance
	// counts through it.
	if len(gpu.mesh_allocations.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Mesh_Allocation,
			raw_data(gpu.mesh_allocations.data),
			u32(len(gpu.mesh_allocations.data)),
			size_of(Gpu_Mesh_Allocation),
		)
	}

	// Meshlet commands / draw descriptors. One command per (mesh, lod) cluster
	// range; the culling pass atomicAdds groupCountX (instance count), the
	// loader seeds groupCountY (cluster blocks).
	if len(gpu.meshlet_indirect_commands) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Meshlet_Indirect_Command,
			raw_data(gpu.meshlet_indirect_commands),
			u32(len(gpu.meshlet_indirect_commands)),
			size_of(GPU_Meshlet_Indirect_Command),
		)
	}
	if len(gpu.meshlet_draw_descriptors) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Meshlet_Draw_Descriptor,
			raw_data(gpu.meshlet_draw_descriptors),
			u32(len(gpu.meshlet_draw_descriptors)),
			size_of(Gpu_Mesh_Draw_Descriptor),
		)
	}

	// Indirect commands. Their indexCount / firstIndex come from the
	// loader (cooked LOD chain); the culling reset + atomicAdds own
	// instanceCount. Uploaded whole so a newly loaded model is drawable in
	// the same frame.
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

		// Capacity seed for the GPU-written compaction outputs. The
		// upload helper grows the backing buffers but the Gpu_Written
		// policy skips the copy, so the compact list starts each frame
		// from whatever the compaction pass wrote. The command and
		// descriptor lists hold one region per material class, so size
		// them for twice the sparse command count. On the CPU visibility
		// bridge these pools are host-written instead and never compacted,
		// so keep the seed equal to the (in-bounds) command count there.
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

	// Draw group table consumed by the compaction pass. The per-slot mapping is
	// host-only (diagnostics) and is not uploaded.
	if len(gpu.draw_groups.table) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Draw_Group,
			raw_data(gpu.draw_groups.table),
			u32(len(gpu.draw_groups.table)),
			size_of(Gpu_Draw_Group),
		)
	}

	// Instance ids for the traditional vertex shader. GPU culling writes
	// these; the CPU visibility bridge fills the same buffer on devices
	// without device-scope atomics.
	if len(gpu.instance_indices) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Instance_Index,
			raw_data(gpu.instance_indices),
			u32(len(gpu.instance_indices)),
			4,
		)
	}

	// Draw descriptors. Indexed by gl_DrawID in the traditional shader, so
	// the append order must match the indirect-command order exactly.
	if len(gpu.draw_descriptors.data) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Global_Indirect_Command_Descriptor,
			raw_data(gpu.draw_descriptors.data),
			u32(len(gpu.draw_descriptors.data)),
			size_of(Gpu_Mesh_Draw_Descriptor),
		)
	}

	// Transform -> model link. Per transform dense slot; the culling
	// shaders resolve the model component through it.
	if len(gpu.transform_model_links) > 0 {
		ok &= vulkan_record_pool_upload(
			cmd_buffer,
			frame,
			gpu,
			.Transform_Model_Link,
			raw_data(gpu.transform_model_links),
			u32(len(gpu.transform_model_links)),
			size_of(Gpu_Transform_Model_Link),
		)
	}

	// Asset payloads queued by the loader on the submit worker. They are
	// copied at the top of the next frame, before any culling / shading
	// dispatch recorded later in this command buffer. These are the
	// Streaming domain's uploads: geometry residency arriving from an
	// asset load, not a persistent scene pool.
	asset_bytes: u64 = 0
	asset_copies: u64 = 0
	if len(gpu.pending_asset_uploads) > 0 {
		ring_slot := u32(VULKAN_STATE.frame_index)
		ring_ready := VULKAN_UPLOAD_RING.slot_size > 0 && VULKAN_UPLOAD_RING.buffer != {} &&
		              int(ring_slot) < len(VULKAN_UPLOAD_RING.cursors)
		slot_bytes := u64(VULKAN_UPLOAD_RING.slot_size)
		for &pending in gpu.pending_asset_uploads {
			if pending.data == nil do continue
			entry, found := VULKAN_BUFFER_MAP[pending.buffer]
			if !found || entry == nil {
				// The destination is gone (model evicted); drop the copy and leave the
				// model's address table not-ready.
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

			if !ring_ready {
				// No persistent ring: stage the remaining bytes and hold the buffer
				// until the frame that records this copy has been submitted. Using the
				// current timeline value (one submit early) freed it before the GPU read
				// it, which faulted the device.
				chunk := remaining
				staging, staging_alloc, staging_ok := vulkan_create_staging_buffer(
					rawptr(uintptr(raw_data(pending.data)) + uintptr(pending.offset)),
					chunk,
				)
				if !staging_ok do continue
				vulkan_asset_staging_defer(
					staging, staging_alloc, chunk,
					VULKAN_STATE.graphics_timeline_value + 1, true,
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

			// Copy only what still fits in this frame's ring slot. A payload larger
			// than the slot streams over several frames; the ring slot (and its
			// contents) survive until the next frame's timeline wait, so no staging
			// buffer and no fragile lifetime guess are needed.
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
				// The whole payload is recorded and ordered before any culling that
				// reads it, so it no longer blocks its model's address table being ready.
				model_upload_release(gpu, pending.ready_model, true)
				delete(pending.data, gpu.allocator)
				pending.data = nil
			}
		}

		// Compact: entries whose copy is not finished stay queued for next frame.
		write: int = 0
		for pending in gpu.pending_asset_uploads {
			if pending.data == nil do continue
			gpu.pending_asset_uploads[write] = pending
			write += 1
		}
		resize(&gpu.pending_asset_uploads, write)
	}

	// Morton clustering normalizes transform centres into the scene AABB, and
	// the host already computes it during extraction. Encode min/max in the
	// sortable-uint form the shaders' atomic min/max use; fall back to a box
	// around the origin so a first frame cannot divide by a zero extent.
	scene_aabb := Gpu_Scene_AABB {
		min_x = sortable_u32_from_f32(-1e4),
		min_y = sortable_u32_from_f32(-1e4),
		min_z = sortable_u32_from_f32(-1e4),
		max_x = sortable_u32_from_f32(1e4),
		max_y = sortable_u32_from_f32(1e4),
		max_z = sortable_u32_from_f32(1e4),
	}
	if MODULE_STATE_VALUE.scene_bounds_valid {
		scene_aabb = Gpu_Scene_AABB {
			min_x = sortable_u32_from_f32(MODULE_STATE_VALUE.scene_bounds_min.x),
			min_y = sortable_u32_from_f32(MODULE_STATE_VALUE.scene_bounds_min.y),
			min_z = sortable_u32_from_f32(MODULE_STATE_VALUE.scene_bounds_min.z),
			max_x = sortable_u32_from_f32(MODULE_STATE_VALUE.scene_bounds_max.x),
			max_y = sortable_u32_from_f32(MODULE_STATE_VALUE.scene_bounds_max.y),
			max_z = sortable_u32_from_f32(MODULE_STATE_VALUE.scene_bounds_max.z),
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

	// Forward+ cluster buffers. The light culling pass overwrites every range
	// entry each frame and atomically allocates into the global index pools, so
	// the host only sizes them to the current cluster grid and zeroes the two
	// counters. The counters are GPU-written, so a fill is required: the
	// per-frame upload cache would otherwise mask the zero after the first frame.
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
		// The pool is sized to the same per-cluster budget the shader clamps
		// to, so total demand never exceeds the buffer and the over-budget
		// result is deterministic rather than atomic-order dependent.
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
			vk.CmdFillBuffer(cmd_buffer, entry.buffer, 0, reset.size, 0)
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

	// Single-element SSBO the culling / HiZ / shading shaders read every frame
	// through the push constant (pc.frameGlobalContextBufferAddr). Uploaded
	// last so every device address it carries is final for this frame.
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

	// Streaming asset payloads are not persistent pools; they are counted
	// separately so the Streaming domain still reflects residency traffic.
	gpu_scene_record_domain_upload(gpu, .Streaming, asset_bytes, asset_copies)
	diag_record_domain_uploads(gpu.domain_stats[:])

	return ok
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

// vulkan_begin_command_buffer / vulkan_end_command_buffer are the
// minimal command buffer lifecycle the upload + render passes share.
// Kept here so Vk_Frame.odin can import them without dragging the
// layout table along.

vulkan_begin_command_buffer :: proc(cmd_buffer: vk.CommandBuffer) -> bool {
	result := vk.ResetCommandBuffer(cmd_buffer, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkResetCommandBuffer failed: %v", result)
		VULKAN_STATE.last_record_fail_code = i32(result)
		return false
	}
	// Reset discards the recorded descriptor buffer binding, so drop the
	// bind-elision cache entry for this command buffer.
	vulkan_descriptor_buffer_bind_cache_invalidate(cmd_buffer)
	begin_info := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	result = vk.BeginCommandBuffer(cmd_buffer, &begin_info)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkBeginCommandBuffer failed: %v", result)
		VULKAN_STATE.last_record_fail_code = i32(result)
		return false
	}
	return true
}

vulkan_end_command_buffer :: proc(cmd_buffer: vk.CommandBuffer) -> bool {
	result := vk.EndCommandBuffer(cmd_buffer)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkEndCommandBuffer failed: %v", result)
		VULKAN_STATE.last_record_fail_code = i32(result)
		return false
	}
	return true
}

// ---------------------------------------------------------------------------
// Dirty-range helpers.
//
// append_ranges_from_dirty_indices consumes an unsorted, deduplicated
// list of u32 indices (slot or entity) and pushes one Dirty_Range per
// element. Sorting and merging into disjoint ranges happens later in
// merge_overlapping_ranges; this proc just translates the "dirty set"
// into a flat range list the merge step can reason about.
//
// merge_overlapping_ranges sorts + dedupes a range list in place and
// coalesces any touching or overlapping ranges into the minimal
// disjoint set. Stable on already-sorted input (O(N)) in that case.
// ---------------------------------------------------------------------------

@(private)
append_ranges_from_dirty_indices :: proc(out: ^[dynamic]Dirty_Range, dirty: []u32) {
	for slot in dirty {
		append(out, Dirty_Range{first = slot, last = slot + 1})
	}
}

@(private)
merge_overlapping_ranges :: proc(ranges: ^[dynamic]Dirty_Range) {
	if len(ranges) <= 1 do return

	// Sort by .first.
	sort_dirty_ranges(ranges)

	// Coalesce.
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

	// Trim.
	resize(ranges, write)
}

@(private)
sort_dirty_ranges :: proc(ranges: ^[dynamic]Dirty_Range) {
	// Ranges only need ordering by their start; ties coalesce anyway. Heap sort
	// is in-place and iterative: quick_sort_proc recurses O(n) on adversarial
	// orders and overflows the worker stack on a full-scene first upload.
	sort.heap_sort_proc(ranges[:], proc(a, b: Dirty_Range) -> int {
		return int(a.first) - int(b.first)
	})
}

// ---------------------------------------------------------------------------
// Persistent upload ring.
//
// The previous vulkan_create_staging_buffer path allocated a fresh
// HOST_VISIBLE buffer per upload and immediately unmapped + destroyed it
// after the CPU-side copy. Per-frame scene uploads trigger ~10 such
// allocations, which thrashes the VMA sub-allocator and burns CPU time
// on vkMapMemory / vkUnmapMemory round-trips.
//
// The ring replaces that path with one persistently-mapped buffer of
// `slot_count * slot_size` bytes (defaults: MAX_FRAMES_IN_FLIGHT slots at
// 16 MiB each = 32 MiB on a 2-FIF setup). Each frame owns one slot; the
// cursor for that slot is reset at the top of the frame and is consumed
// by the GPU MAX_FRAMES_IN_FLIGHT frames later, so a slot is safe to
// overwrite when the index wraps.
//
// Allocations come out as a (buffer, offset, mapped_ptr) tuple the caller
// passes to vkCmdCopyBuffer without any per-call allocation. The fallback
// to transient staging is preserved for paths that genuinely need a
// dedicated buffer (e.g. uploads that must outlive the next frame).
// ---------------------------------------------------------------------------

VULKAN_UPLOAD_RING_DEFAULT_SLOT_BYTES :: vk.DeviceSize(16 * 1024 * 1024) // 16 MiB / frame

// Vulkan_Upload_Ring_Stats is the tuning snapshot the diagnostics report:
// the ring geometry plus the high-water cursor across its slots. A slot that
// routinely sits near slot_size means the ring is the upload bottleneck.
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
	cursors:    []vk.DeviceSize, // per-slot head cursor (bytes used)
}

@(private)
VULKAN_UPLOAD_RING: Vulkan_Upload_Ring

vulkan_upload_ring_init :: proc(slot_size: vk.DeviceSize, slot_count: u32) -> bool {
	if VULKAN_STATE.allocator == nil do return false
	slot_size_eff := slot_size
	slot_count_eff := slot_count
	if slot_size_eff == 0 do slot_size_eff = VULKAN_UPLOAD_RING_DEFAULT_SLOT_BYTES
	if slot_count_eff == 0 do slot_count_eff = MAX_FRAMES_IN_FLIGHT

	ring := &VULKAN_UPLOAD_RING
	ring.slot_size = slot_size_eff
	ring.slot_count = slot_count_eff
	ring.total_size = slot_size_eff * vk.DeviceSize(slot_count_eff)

	// The ring is a copy source for the upload pass. That pass runs on the
	// compute queue when async compute is active, so the ring has to be shared
	// with every family that records the copies (same policy as scene buffers).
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
		VULKAN_STATE.allocator,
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
	// SEQUENTIAL_WRITE+MAPPED maps at create time; double-check the
	// pointer landed on a usable address.
	if ring.mapped == nil {
		map_result := vma.MapMemory(VULKAN_STATE.allocator, ring.allocation, &ring.mapped)
		if map_result != .SUCCESS || ring.mapped == nil {
			log.errorf("[BF_GPU/Vulkan] upload ring map failed: %v", map_result)
			vma.DestroyBuffer(VULKAN_STATE.allocator, ring.buffer, ring.allocation)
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
		vma.DestroyBuffer(VULKAN_STATE.allocator, ring.buffer, ring.allocation)
	}
	delete(ring.cursors)
	ring^ = {}
}

// vulkan_upload_ring_reset_slot zeroes the cursor for `slot`, marking
// the slot's previous contents as safe to overwrite. The renderer calls
// this at the top of each frame with `slot = frame_index`. The
// invariant (frame N can safely overwrite slot[N mod slot_count]) holds
// because the GPU is at most MAX_FRAMES_IN_FLIGHT frames behind and
// `slot_count` matches MAX_FRAMES_IN_FLIGHT.
vulkan_upload_ring_reset_slot :: proc(slot: u32) {
	ring := &VULKAN_UPLOAD_RING
	if slot >= ring.slot_count do return
	ring.cursors[slot] = 0
}

// vulkan_upload_ring_alloc reserves `size` bytes at `alignment` within
// `slot` and returns the buffer, the device-side offset (use this as the
// srcOffset of vkCmdCopyBuffer), and the mapped CPU pointer to write
// through. ok=false means the slot is exhausted; callers fall back to
// vulkan_create_staging_buffer for that allocation.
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

// align_up_u64 rounds `value` up to the next multiple of `alignment`.
// alignment must be a power of two; matches the alignment requirements
// every Vulkan buffer / copy obeys on the target hardware.
@(private)
align_up_u64 :: proc(value, alignment: u64) -> u64 {
	if alignment <= 1 do return value
	return (value + alignment - 1) & ~(alignment - 1)
}

// vulkan_create_staging_buffer remains as the overflow path for
// allocations larger than the ring slot, or for callers that need a
// dedicated source buffer. The persistent upload ring is the fast path;
// this is the cold path.
//
// Staging buffers come from a dedicated VMA pool so defragmentation can
// target them without touching long-lived, device-address-published buffers.
@(private)
STAGING_POOL: vma.Pool

@(private)
STAGING_POOL_READY: bool

// Asset staging buffers outlive the frame that recorded their copy (they are
// deferred until the transfer timeline passes), so they live in their own pool.
// Keeping them apart from the one-shot staging buffers gives defragmentation a
// long-lived pool to compact without walking short-lived churn.
@(private)
ASSET_STAGING_POOL: vma.Pool

@(private)
ASSET_STAGING_POOL_READY: bool

// STAGING_REGISTRY maps a live staging allocation to its current VkBuffer. A
// defrag move recreates the buffer at the new place, so the handle here is the
// authority; owners that still hold an old handle destroy through
// vulkan_destroy_staging_buffer, which looks the allocation up here.
@(private)
STAGING_REGISTRY: map[vma.Allocation]vk.Buffer

@(private)
vulkan_staging_buffer_create_info :: proc(size: u64, families: ^[3]u32) -> vk.BufferCreateInfo {
	// Staging copies are recorded on the transfer queue (or on the compute
	// queue when async compute owns the upload pass), so the buffer is shared
	// with those families rather than owned by one of them.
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
	if VULKAN_STATE.allocator == nil do return false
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
	if vma.FindMemoryTypeIndexForBufferInfo(VULKAN_STATE.allocator, probe, alloc_info, &mem_type) != .SUCCESS {
		return false
	}
	// Let VMA size blocks: a fixed blockSize caps a single allocation, and the
	// asset pool must accept large one-shot uploads (an HDR env cube is ~48 MiB).
	pool_info := vma.PoolCreateInfo {
		memoryTypeIndex = mem_type,
	}
	return vma.CreatePool(VULKAN_STATE.allocator, pool_info, out) == .SUCCESS
}

vulkan_staging_pool_shutdown :: proc() {
	if VULKAN_STATE.allocator == nil {
		delete(STAGING_REGISTRY)
		STAGING_REGISTRY = {}
		STAGING_POOL = nil
		STAGING_POOL_READY = false
		ASSET_STAGING_POOL = nil
		ASSET_STAGING_POOL_READY = false
		return
	}
	// Anything still registered outlived its owner; the device is idle here, so
	// release it before the pool goes away.
	for allocation, buffer in STAGING_REGISTRY {
		vma.DestroyBuffer(VULKAN_STATE.allocator, buffer, allocation)
	}
	delete(STAGING_REGISTRY)
	STAGING_REGISTRY = {}
	if STAGING_POOL != nil {
		vma.DestroyPool(VULKAN_STATE.allocator, STAGING_POOL)
		STAGING_POOL = nil
	}
	if ASSET_STAGING_POOL != nil {
		vma.DestroyPool(VULKAN_STATE.allocator, ASSET_STAGING_POOL)
		ASSET_STAGING_POOL = nil
	}
	STAGING_POOL_READY = false
	ASSET_STAGING_POOL_READY = false
}

// vulkan_destroy_staging_buffer frees a staging buffer. The allocation may have
// been moved by defragmentation, so the registry's current handle wins over the
// caller's possibly stale one.
vulkan_destroy_staging_buffer :: proc(buffer: vk.Buffer, allocation: vma.Allocation) {
	to_destroy := buffer
	if allocation != nil {
		if current, ok := STAGING_REGISTRY[allocation]; ok {
			to_destroy = current
			delete_key(&STAGING_REGISTRY, allocation)
		}
	}
	if to_destroy != {} || allocation != nil {
		vma.DestroyBuffer(VULKAN_STATE.allocator, to_destroy, allocation)
	}
}

vulkan_create_staging_buffer :: proc(data: rawptr, size: u64) -> (vk.Buffer, vma.Allocation, bool) {
	return vulkan_create_staging_buffer_from(data, size, STAGING_POOL_READY ? STAGING_POOL : nil)
}

// vulkan_create_asset_staging_buffer allocates from the long-lived asset pool so
// the defrag pass can compact it without touching one-shot staging churn.
// Huge one-off uploads (an HDR env cube is ~48 MiB) bypass the pool: VMA pool
// blocks are retained, so keeping them there would pin that memory forever.
ASSET_STAGING_POOL_MAX_ALLOCATION :: 16 * 1024 * 1024

vulkan_create_asset_staging_buffer :: proc(data: rawptr, size: u64) -> (vk.Buffer, vma.Allocation, bool) {
	pool: vma.Pool
	if ASSET_STAGING_POOL_READY && size <= ASSET_STAGING_POOL_MAX_ALLOCATION {
		pool = ASSET_STAGING_POOL
	}
	return vulkan_create_staging_buffer_from(data, size, pool)
}

@(private)
vulkan_create_staging_buffer_from :: proc(data: rawptr, size: u64, pool: vma.Pool) -> (vk.Buffer, vma.Allocation, bool) {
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
	result := vma.CreateBuffer(VULKAN_STATE.allocator, create_info, alloc_info, &buffer, &allocation, nil)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] staging buffer create failed: %v", result)
		return {}, {}, false
	}
	if STAGING_POOL_READY || ASSET_STAGING_POOL_READY {
		STAGING_REGISTRY[allocation] = buffer
	}
	mapped: rawptr
	map_result := vma.MapMemory(VULKAN_STATE.allocator, allocation, &mapped)
	if map_result != .SUCCESS || mapped == nil {
		vulkan_destroy_staging_buffer(buffer, allocation)
		log.errorf("[BF_GPU/Vulkan] staging buffer map failed: %v", map_result)
		return {}, {}, false
	}
	mem.copy(mapped, data, int(size))
	vma.UnmapMemory(VULKAN_STATE.allocator, allocation)
	return buffer, allocation, true
}

// vulkan_create_buffer is a thin wrapper over vma.CreateBuffer that
// captures the device address into the returned Vulkan_Buffer. The
// validate step is shared with the GPU_Backend vtable.
// vulkan_resource_sharing returns the sharing mode for VMA buffers/images.
// When a dedicated transfer family exists, resources are created CONCURRENT
// over {graphics, transfer} so asset copies can run on the transfer queue
// without queue-family ownership transfers. When async compute culling is
// requested, the compute family joins the set for the same reason: the
// leading compute segment reads and writes the per-frame buffers the culling
// chain consumes, and an ownership transfer per buffer per frame would cost
// far more than concurrent sharing. Barriers stay QUEUE_FAMILY_IGNORED in
// that case, which is exactly what every existing recorded barrier assumes.
@(private)
vulkan_resource_sharing :: proc() -> (mode: vk.SharingMode, count: u32, families: [3]u32) {
	families = {VULKAN_STATE.queues.graphics, VULKAN_STATE.queues.transfer, 0}

	compute_family := VULKAN_STATE.queues.compute
	include_compute := VULKAN_STATE.async_compute_requested &&
		VULKAN_STATE.dedicated_compute_queue_available &&
		compute_family != VULKAN_STATE.queues.graphics &&
		compute_family != VULKAN_STATE.queues.transfer

	if VULKAN_STATE.dedicated_transfer_queue_available &&
	   VULKAN_STATE.queues.graphics != VULKAN_STATE.queues.transfer {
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

vulkan_create_buffer :: proc(
	size: vk.DeviceSize,
	usage: vk.BufferUsageFlags,
	memory_usage: vma.MemoryUsage,
) -> (
	Vulkan_Buffer,
	bool,
) {
	result := Vulkan_Buffer{}
	// AUTO_PREFER_DEVICE lets VMA use host-visible device-local memory on UMA /
	// ReBAR instead of forcing a private heap; on discrete GPUs it still picks
	// device-local. GPU_ONLY is deprecated and equivalent there.
	usage_mode := memory_usage
	if usage_mode == .GPU_ONLY {
		usage_mode = .AUTO_PREFER_DEVICE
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
	allocation_info := vma.AllocationCreateInfo {usage = usage_mode}
	allocation_info.requiredFlags = {}

	vk_result := vma.CreateBuffer(VULKAN_STATE.allocator, create_info, allocation_info, &result.buffer, &result.allocation, nil)
	if vk_result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] Failed to create buffer! %v", vk_result)
		return result, false
	}

	result.size = size

	// Only query the device address when the caller asked for one. Querying a
	// buffer created without SHADER_DEVICE_ADDRESS is a validation error.
	if .SHADER_DEVICE_ADDRESS in usage {
		address_info := vk.BufferDeviceAddressInfo {
			sType = .BUFFER_DEVICE_ADDRESS_INFO,
			buffer = result.buffer,
		}
		result.device_address = vk.GetBufferDeviceAddress(VULKAN_STATE.device, &address_info)
	}
	return result, true
}

// vulkan_destroy_buffer_now releases a Vulkan_Buffer's VMA allocation
// immediately. Used by the deferred-destruction queue (Vk_Resource.odin)
// and by shutdown paths where the caller has already verified the GPU
// is idle. Safe to call with a zeroed Vulkan_Buffer.
vulkan_destroy_buffer_now :: proc(buf: ^Vulkan_Buffer) {
	if buf == nil do return
	if buf.buffer != {} && VULKAN_STATE.allocator != nil {
		vma.DestroyBuffer(VULKAN_STATE.allocator, buf.buffer, buf.allocation)
	}
	buf^ = {}
}
