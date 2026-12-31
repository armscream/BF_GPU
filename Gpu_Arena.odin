// BF_GPU/Gpu_Arena.odin
//
// Persistent GPU arena allocator and host-side scene memory accounting.
//
// Each GPU_Resource_Class owns one large VkBuffer suballocated with a
// first-fit, coalescing free list; payloads are addressed through device
// addresses. The memory reporters below measure the CPU-side Render_Scene and
// its GPU mirror in O(1) so diagnostics can poll them every frame.

package BF_GPU

import "core:fmt"
import "core:log"
import vk "vendor:vulkan"
import vma "../../dependencies/odin-vma"
import ECS "../BF_ECS"

GPU_Resource_Class :: enum u8 {
	Vertex,             // mesh vertex buffers
	Index,              // mesh index buffers
	Meshlet_Vertex,     // meshlet vertex-index payload
	Meshlet_Triangle,   // meshlet triangle-index payload
	Mesh_Descriptor,    // per-mesh descriptors
	Mesh_Collider,      // per-mesh bounding info
	Lod_Descriptor,     // per-(mesh, lod) descriptors
	Meshlet_Descriptor, // per-meshlet descriptors
	Meshlet_Draw_Desc,  // per-meshlet draw descriptors
	Meshlet_Collider,   // per-meshlet colliders + normal cones
	Node_Transform,     // skeletal / skinning node transforms
	Static_Scratch,     // renderer-managed static scratch
	Dynamic_Scratch,    // renderer-managed dynamic scratch
	Visibility_Scratch, // GPU culling visibility scratch
	Command_Scratch,    // indirect-command scratch
	Descriptor_Scratch, // bindless descriptor backing storage
	Other,              // non-arena allocations; never routes here by default
	COUNT,
}

// Conservative initial capacity per class, sized so the first upload batch
// fits without a regrow. Indexed by GPU_Resource_Class.
//
// Vertex/index are the streaming geometry arenas. A Bistro-class map fills
// them almost exactly (~71 MB vertices / ~124 MB indices), and a grow
// mid-stream destroys the old buffer while the previous frame may still
// reference it. Size them with headroom so a Bistro-class map keeps every
// payload inside the arena instead of spilling to thousands of per-asset
// fallback buffers.
@(private)
gpu_default_arena_capacity :: proc(class: GPU_Resource_Class) -> u64 {
	switch class {
	case .Vertex:             return 128 * 1024 * 1024
	case .Index:              return 160 * 1024 * 1024
	case .Meshlet_Vertex:     return 16 * 1024 * 1024
	case .Meshlet_Triangle:   return 16 * 1024 * 1024
	case .Mesh_Descriptor:    return  8 * 1024 * 1024
	case .Mesh_Collider:      return  8 * 1024 * 1024
	case .Lod_Descriptor:     return  4 * 1024 * 1024
	case .Meshlet_Descriptor: return  8 * 1024 * 1024
	case .Meshlet_Draw_Desc:  return  2 * 1024 * 1024
	case .Meshlet_Collider:   return  4 * 1024 * 1024
	case .Node_Transform:     return  2 * 1024 * 1024
	case .Static_Scratch:     return  1 * 1024 * 1024
	case .Dynamic_Scratch:    return  1 * 1024 * 1024
	case .Visibility_Scratch: return  2 * 1024 * 1024
	case .Command_Scratch:    return  1 * 1024 * 1024
	case .Descriptor_Scratch: return  1 * 1024 * 1024
	case .Other:              return  1 * 1024 * 1024
	case .COUNT:              return 0
	}
	return 0
}

// Free region inside an arena. The list is sorted by offset so coalescing on
// free is a single left + right neighbour merge.
GPU_Arena_Block :: struct {
	offset: u64,
	size:   u64,
}

// One persistent GPU_ONLY buffer reachable through SHADER_DEVICE_ADDRESS. Live
// allocations are tracked by the matching handle in VULKAN_BUFFER_MAP; the
// arena only knows the (offset, size) of free regions.
GPU_Arena :: struct {
	class:           GPU_Resource_Class,
	buffer:          vk.Buffer,
	allocation:      vma.Allocation,
	device_address:  vk.DeviceAddress,
	// Persistent host mapping on UMA for direct asset uploads.
	mapped:          rawptr,
	capacity:        u64,
	used:            u64,
	peak_used:       u64,
	free_list:       [dynamic]GPU_Arena_Block,
	alloc_count:     u64,
	free_count:      u64,
	grow_count:      u64,
	coalesce_count:  u64,
	initialized:     bool,
}

// Snapshot consumed by the diagnostics layer; peak_used is the high-water mark
// since creation.
GPU_Arena_Stats :: struct {
	class:             GPU_Resource_Class,
	capacity:          u64,
	used:              u64,
	peak_used:         u64,
	free:              u64,
	alloc_count:       u64,
	free_count:        u64,
	live_suballocs:    u64,
	largest_free:      u64,
	fragmentation:     f32, // 0..1; 1 - largest_free / free
	grow_count:        u64,
	coalesce_count:    u64,
}

@(private)
GPU_ARENAS: [GPU_Resource_Class.COUNT]GPU_Arena

@(private)
GPU_ARENAS_INITIALIZED: bool

// Marks the registry ready. Arenas are created on first use by
// gpu_arena_ensure so a project only pays for the classes its assets route to
// (the eager table reserved ~145 MiB, over half of it for unused classes).
@(private)
gpu_arena_init_all :: proc() -> bool {
	if GPU_ARENAS_INITIALIZED do return true
	if BF_GPU_STATE.vulkan.allocator == nil || BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Arena] init_all called before Vulkan ready")
		return false
	}
	GPU_ARENAS_INITIALIZED = true
	return true
}

// Destroys every arena. The device must already be idle.
@(private)
gpu_arena_shutdown_all :: proc() {
	if !GPU_ARENAS_INITIALIZED do return
	for class in GPU_Resource_Class {
		if class == .COUNT {break}
		gpu_arena_destroy(&GPU_ARENAS[class])
	}
	GPU_ARENAS_INITIALIZED = false
}

@(private)
gpu_arena_create_backing :: proc(
	capacity: u64,
) -> (
	buffer: vk.Buffer,
	allocation: vma.Allocation,
	address: vk.DeviceAddress,
	mapped: rawptr,
	result: vk.Result,
) {
	// Arenas are written by the upload pass and read by shaders on the graphics
	// queue, so they follow the shared resource policy.
	sharing_mode, sharing_count, sharing_families := vulkan_resource_sharing()
	usage := vk.BufferUsageFlags{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .TRANSFER_DST, .TRANSFER_SRC, .INDEX_BUFFER, .VERTEX_BUFFER}
	if BF_GPU_STATE.vulkan.ray_tracing_available {
		// RTAO builds BLAS from the quantized-index and decoded-position arenas.
		usage += {.ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR}
	}
	create := vk.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = vk.DeviceSize(capacity),
		// INDEX/VERTEX_BUFFER let the arena serve as a bindable index source for
		// the traditional pass (real-index draws); TRANSFER_SRC lets grow copy
		// the live prefix into a larger backing.
		usage                 = usage,
		sharingMode           = sharing_mode,
		queueFamilyIndexCount = sharing_count,
		pQueueFamilyIndices   = &sharing_families[0] if sharing_count > 0 else nil,
	}
	alloc_info: vma.AllocationCreateInfo
	uma_direct := vulkan_uma_direct_uploads()
	if uma_direct {
		alloc_info.usage = .AUTO_PREFER_DEVICE
		alloc_info.requiredFlags = {.HOST_VISIBLE}
		alloc_info.flags = {.MAPPED, .HOST_ACCESS_SEQUENTIAL_WRITE}
	} else {
		alloc_info.usage = .GPU_ONLY
	}

	result = vma.CreateBuffer(
		BF_GPU_STATE.vulkan.allocator,
		create,
		alloc_info,
		&buffer,
		&allocation,
		nil,
	)
	if result != .SUCCESS do return
	if uma_direct {
		info := vma.AllocationInfo{}
		vma.GetAllocationInfo(BF_GPU_STATE.vulkan.allocator, allocation, &info)
		mapped = info.pMappedData
		if mapped == nil {
			_ = vma.MapMemory(BF_GPU_STATE.vulkan.allocator, allocation, &mapped)
		}
	}

	addr_info := vk.BufferDeviceAddressInfo {
		sType  = .BUFFER_DEVICE_ADDRESS_INFO,
		buffer = buffer,
	}
	address = vk.GetBufferDeviceAddress(BF_GPU_STATE.vulkan.device, &addr_info)
	return
}

// Allocates the backing buffer for `class` and primes the free list with one
// block covering the whole capacity.
gpu_arena_init :: proc(arena: ^GPU_Arena, class: GPU_Resource_Class, capacity: u64) -> bool {
	if arena == nil do return false
	if arena.initialized do return true
	if BF_GPU_STATE.vulkan.allocator == nil || BF_GPU_STATE.vulkan.device == nil do return false

	arena.class = class
	arena.capacity = capacity
	arena.used = 0
	arena.peak_used = 0
	arena.alloc_count = 0
	arena.free_count = 0
	arena.grow_count = 0
	arena.coalesce_count = 0
	arena.free_list = make([dynamic]GPU_Arena_Block, 0, 16, context.allocator)

	buffer, allocation, address, mapped, result := gpu_arena_create_backing(capacity)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Arena] CreateBuffer failed for class %v: %v", class, result)
		delete(arena.free_list)
		return false
	}
	arena.buffer = buffer
	arena.allocation = allocation
	arena.device_address = address
	arena.mapped = mapped
	vulkan_diag_set_object_name(u64(arena.buffer), .BUFFER, fmt.tprintf("Arena.%v", class))

	append(&arena.free_list, GPU_Arena_Block{offset = 0, size = capacity})
	arena.initialized = true
	diag_record_arena_created_impl(class, capacity)
	return true
}

// Releases the backing buffer and the free list. No-op when uninitialised.
gpu_arena_destroy :: proc(arena: ^GPU_Arena) {
	if arena == nil || !arena.initialized do return
	if arena.buffer != {} && BF_GPU_STATE.vulkan.allocator != nil {
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, arena.buffer, arena.allocation)
	}
	delete(arena.free_list)
	arena.buffer = vk.Buffer{}
	arena.allocation = nil
	arena.device_address = 0
	arena.mapped = nil
	arena.capacity = 0
	arena.used = 0
	arena.peak_used = 0
	arena.alloc_count = 0
	arena.free_count = 0
	arena.initialized = false
	diag_record_arena_destroyed_impl(arena.class)
}

// Reserves `size` bytes at `alignment`. `allocated_size` is the actual
// reservation (>= requested). On failure callers either fall back to a
// per-asset allocation or grow the arena.
gpu_arena_allocate :: proc(arena: ^GPU_Arena, size: u64, alignment: u64) -> (offset: u64, allocated_size: u64, ok: bool) {
	if arena == nil || !arena.initialized || size == 0 do return 0, 0, false
	eff_align := alignment == 0 ? 1 : alignment

	// First-fit over the offset-sorted free list.
	for &block, i in arena.free_list {
		aligned_offset := align_up_u64(block.offset, eff_align)
		pad := aligned_offset - block.offset
		if pad + size > block.size do continue

		allocated_size = size
		if pad + size < block.size {
			remainder := GPU_Arena_Block {
				offset = aligned_offset + size,
				size   = block.size - pad - size,
			}
			block.size = pad
			if block.size == 0 {
				ordered_remove(&arena.free_list, i)
				gpu_arena_block_insert_at(&arena.free_list, i, remainder)
			} else {
				gpu_arena_block_insert_at(&arena.free_list, i + 1, remainder)
			}
		} else {
			ordered_remove(&arena.free_list, i)
		}

		arena.used += allocated_size
		if arena.used > arena.peak_used do arena.peak_used = arena.used
		arena.alloc_count += 1
		offset = aligned_offset
		ok = true
		return
	}
	return 0, 0, false
}

// Releases a suballocation back into the arena. The (offset, size) pair must
// come from a previous gpu_arena_allocate on the same arena; a mismatched size
// is a bug that is logged and ignored. Adjacent free blocks are coalesced.
gpu_arena_free :: proc(arena: ^GPU_Arena, offset: u64, size: u64) -> bool {
	if arena == nil || !arena.initialized || size == 0 do return false
	if offset + size > arena.capacity {
		log.errorf("[BF_GPU/Arena] free out-of-range: offset=%d size=%d capacity=%d", offset, size, arena.capacity)
		return false
	}

	insert_idx := len(arena.free_list)
	for block, i in arena.free_list {
		if block.offset > offset {
			insert_idx = i
			break
		}
	}

	merged_prev := false
	if insert_idx > 0 {
		prev := &arena.free_list[insert_idx - 1]
		if prev.offset + prev.size == offset {
			prev.size += size
			merged_prev = true
			arena.coalesce_count += 1
		}
	}

	target := insert_idx - 1
	if !merged_prev {
		gpu_arena_block_insert_at(&arena.free_list, insert_idx, GPU_Arena_Block{offset = offset, size = size})
		target = insert_idx
	}
	if target + 1 < len(arena.free_list) {
		next := &arena.free_list[target + 1]
		cur  := &arena.free_list[target]
		if cur.offset + cur.size == next.offset {
			cur.size += next.size
			ordered_remove(&arena.free_list, target + 1)
			arena.coalesce_count += 1
		}
	}

	arena.used -= size
	arena.free_count += 1
	return true
}

// Snapshots the counters plus the largest free block. When a workload reports
// "alloc failed", check largest_free / fragmentation first: the free list may
// hold enough bytes with no single block large enough.
gpu_arena_stats :: proc(arena: ^GPU_Arena) -> GPU_Arena_Stats {
	if arena == nil || !arena.initialized {
		return GPU_Arena_Stats{}
	}
	stats := GPU_Arena_Stats {
		class          = arena.class,
		capacity       = arena.capacity,
		used           = arena.used,
		peak_used      = arena.peak_used,
		free           = arena.capacity - arena.used,
		alloc_count    = arena.alloc_count,
		free_count     = arena.free_count,
		live_suballocs = arena.alloc_count - arena.free_count,
		largest_free   = 0,
		fragmentation  = 0,
		grow_count     = arena.grow_count,
		coalesce_count = arena.coalesce_count,
	}
	for block in arena.free_list {
		if block.size > stats.largest_free do stats.largest_free = block.size
	}
	if stats.free > 0 {
		stats.fragmentation = 1.0 - f32(stats.largest_free) / f32(stats.free)
		stats.fragmentation = clamp(stats.fragmentation, 0, 1)
	}
	return stats
}

// Returns the registry entry for `class`; valid for the renderer's lifetime.
gpu_arena_for_class :: #force_inline proc(class: GPU_Resource_Class) -> ^GPU_Arena {
	if class == .COUNT do return nil
	return &GPU_ARENAS[class]
}

// Creates `class` on first use. Returns nil when Vulkan is not ready or the
// backing buffer cannot be created; callers fall back to per-asset buffers.
gpu_arena_ensure :: proc(class: GPU_Resource_Class) -> ^GPU_Arena {
	if class == .COUNT || class == .Other do return nil
	arena := &GPU_ARENAS[class]
	if arena.initialized do return arena
	if !gpu_arena_init(arena, class, gpu_default_arena_capacity(class)) do return nil
	return arena
}

// Grows the arena by allocating a new buffer and copying live contents into it.
// Live suballocations keep their offsets; only the buffer + device address
// change, so every handle that pointed at the old backing is rebound. The copy
// is device-to-device and synchronous: it waits for idle first (frames may be
// reading the old backing) and waits on the copy submit before destroying it.
// Growth only runs while an index/vertex arena is exhausted during load, which
// for the target scenes never happens.
gpu_arena_grow :: proc(arena: ^GPU_Arena, new_capacity: u64) -> bool {
	if arena == nil || !arena.initialized do return false
	if new_capacity <= arena.capacity do return true

	new_buf, new_alloc, new_addr, new_mapped, res := gpu_arena_create_backing(new_capacity)
	if res != .SUCCESS {
		log.errorf("[BF_GPU/Arena] grow CreateBuffer failed: %v", res)
		return false
	}

	old_capacity := arena.capacity
	old_buf := arena.buffer
	old_alloc := arena.allocation

	if old_buf != {} && old_capacity > 0 {
		// No in-flight frame may be reading the old backing while we copy and
		// destroy it; grow is rare enough that a full idle is acceptable.
		vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)

		pool := vulkan_asset_upload_pool()
		if pool == {} {
			vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, new_buf, new_alloc)
			return false
		}
		cmd: vk.CommandBuffer
		alloc_info := vk.CommandBufferAllocateInfo {
			sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
			commandPool        = pool,
			level              = .PRIMARY,
			commandBufferCount = 1,
		}
		if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS {
			vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, new_buf, new_alloc)
			return false
		}
		copied := false
		if vulkan_begin_command_buffer(cmd) {
			copy := vk.BufferCopy{srcOffset = 0, dstOffset = 0, size = vk.DeviceSize(old_capacity)}
			vk.CmdCopyBuffer(cmd, old_buf, new_buf, 1, &copy)
			record_buffer_upload_barrier(cmd, new_buf, 0, vk.DeviceSize(old_capacity))
			if vulkan_end_command_buffer(cmd) {
				copied = vulkan_submit_graphics_and_wait(cmd)
			}
		}
		vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)
		if !copied {
			vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, new_buf, new_alloc)
			return false
		}
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, old_buf, old_alloc)
	}

	arena.buffer         = new_buf
	arena.allocation     = new_alloc
	arena.device_address = new_addr
	arena.mapped         = new_mapped
	arena.capacity       = new_capacity
	arena.grow_count     += 1

	// Rebind every live handle that pointed at the old backing buffer so future
	// uploads and index-buffer binds resolve to the new one.
	for _, entry in VULKAN_BUFFER_MAP {
		if entry != nil && entry.arena == arena {
			entry.buffer     = new_buf
			entry.allocation = new_alloc
		}
	}

	append(&arena.free_list, GPU_Arena_Block {
		offset = old_capacity,
		size   = new_capacity - old_capacity,
	})
	return true
}

// Inserts `block` at `idx` in the offset-sorted free list. Hot path; called
// once per alloc and once per free.
@(private)
gpu_arena_block_insert_at :: proc(list: ^[dynamic]GPU_Arena_Block, idx_in: int, block: GPU_Arena_Block) {
	idx := idx_in
	if idx < 0 do idx = 0
	if idx > len(list) do idx = len(list)
	append(list, block)
	for j := len(list) - 1; j > idx; j -= 1 {
		list[j] = list[j - 1]
	}
	list[idx] = block
}

// Maps the asset-pipeline usage bitset onto one arena class. Vertex/index are
// the high-volume uploads; descriptor and node-transform hints route their
// payloads. .Other means "use a per-asset VkBuffer".
@(private)
gpu_resource_class_from_usage :: proc(usage: Gpu_Buffer_Usage) -> GPU_Resource_Class {
	if .Vertex_Buffer        in usage do return .Vertex
	if .Index_Buffer         in usage do return .Index
	if .Mesh_Descriptor_Data in usage do return .Mesh_Descriptor
	if .Node_Transform_Data  in usage do return .Node_Transform
	if .Meshlet_Vertex_Data     in usage do return .Meshlet_Vertex
	if .Meshlet_Triangle_Data   in usage do return .Meshlet_Triangle
	if .Meshlet_Descriptor_Data in usage do return .Meshlet_Descriptor
	if .Meshlet_Draw_Desc_Data  in usage do return .Meshlet_Draw_Desc
	if .Meshlet_Collider_Data   in usage do return .Meshlet_Collider
	return .Other
}

// Maps an arena class onto the scene domain diagnostics group it by.
gpu_resource_class_domain :: proc(class: GPU_Resource_Class) -> Scene_Domain {
	switch class {
	case .Vertex, .Index, .Meshlet_Vertex, .Meshlet_Triangle:
		return .Streaming
	case .Mesh_Descriptor, .Mesh_Collider, .Lod_Descriptor,
	     .Meshlet_Descriptor, .Meshlet_Draw_Desc, .Meshlet_Collider:
		return .Static
	case .Node_Transform:
		return .Dynamic
	case .Static_Scratch, .Descriptor_Scratch:
		return .Static
	case .Dynamic_Scratch:
		return .Dynamic
	case .Visibility_Scratch:
		return .Visibility
	case .Command_Scratch:
		return .Commands
	case .Other, .COUNT:
		return .Static
	}
	return .Static
}

// Snapshots every arena's stats into the diagnostics layer (once per frame).
gpu_arena_record_used_to_diagnostics :: proc() {
	if !GPU_ARENAS_INITIALIZED do return
	for class in GPU_Resource_Class {
		if class == .COUNT {break}
		arena := &GPU_ARENAS[class]
		if !arena.initialized do continue
		diag_record_arena_stats_impl(gpu_arena_stats(arena))
	}
}

// Host-side scene memory accounting.

// Single-frame snapshot of the GPU_Scene mirror's resident bytes. Values count
// the populated prefix (`len * stride`), not reserved capacity.
GPU_Pool_Bytes :: struct {
	transform_pool:  uint,
	model_pool:      uint,
	culling_pool:    uint,
	camera_pool:     uint,
	material_pool:   uint,
	material_lookup: uint,
	pipeline_lookup: uint,
	model_alloc:     uint,
	mesh_alloc:      uint,
	draw_descriptors:uint,
	model_addresses: uint,
	indirect_commands:uint,
	static_chunks:   uint,
	chunk_instances: uint,
	draw_groups:     uint,
	instance_groups: uint,
	sparse_maps:     uint,
}

Total :: #force_inline proc(b: GPU_Pool_Bytes) -> uint {
	return b.transform_pool + b.model_pool + b.culling_pool +
	       b.camera_pool + b.material_pool +
	       b.material_lookup + b.pipeline_lookup +
	       b.model_alloc + b.mesh_alloc + b.draw_descriptors +
	       b.model_addresses + b.indirect_commands +
	       b.static_chunks + b.chunk_instances +
	       b.draw_groups + b.instance_groups + b.sparse_maps;
}

gpu_scene_byte_count :: proc(gpu: ^GPU_Scene) -> GPU_Pool_Bytes {
	b: GPU_Pool_Bytes
	if !gpu_scene_is_valid(gpu) do return b
	b.transform_pool   = uint(len(gpu.transforms.data))   * uint(size_of(Gpu_Transform_Component))
	b.model_pool       = uint(len(gpu.models.data))       * uint(size_of(Gpu_Model_Component))
	b.culling_pool     = uint(len(gpu.culling))           * uint(size_of(GPU_Culling_Instance))
	b.camera_pool      = uint(len(gpu.cameras.data))      * uint(size_of(Gpu_Camera))
	b.material_pool    = uint(len(gpu.materials.data))    * uint(size_of(Gpu_Material))
	b.material_lookup  = uint(len(gpu.material_lookup.data)) * uint(size_of(u32))
	b.pipeline_lookup  = uint(len(gpu.pipeline_lookup.data)) * uint(size_of(u32))
	b.model_alloc      = uint(len(gpu.model_allocations.data)) * uint(size_of(Gpu_Model_Allocation))
	b.mesh_alloc       = uint(len(gpu.mesh_allocations.data))  * uint(size_of(Gpu_Mesh_Allocation))
	b.draw_descriptors = uint(len(gpu.draw_descriptors.data))  * uint(size_of(Gpu_Mesh_Draw_Descriptor))
	b.model_addresses  = uint(len(gpu.model_addresses.data))   * uint(size_of(Gpu_Model_Addresses))
	b.indirect_commands= uint(len(gpu.indirect_commands))      * uint(size_of(GPU_Indirect_Command))
	b.static_chunks    = uint(len(gpu.static_chunks))     * uint(size_of(Gpu_Static_Chunk))
	b.chunk_instances  = uint(len(gpu.chunk_instances))   * uint(size_of(u32))
	b.draw_groups      = uint(len(gpu.draw_groups.table)) * uint(size_of(Gpu_Draw_Group))
	b.instance_groups  = uint(len(gpu.instance_groups))   * uint(size_of(u32))
	b.sparse_maps = uint(len(gpu.sparse.transforms.entity_to_dense)) * uint(size_of(u32))
	b.sparse_maps += uint(len(gpu.sparse.transforms.dense_to_entity)) * uint(size_of(u32))
	b.sparse_maps += uint(len(gpu.sparse.models.entity_to_dense))     * uint(size_of(u32))
	b.sparse_maps += uint(len(gpu.sparse.models.dense_to_entity))     * uint(size_of(u32))
	b.sparse_maps += uint(len(gpu.sparse.cameras.entity_to_dense))    * uint(size_of(u32))
	b.sparse_maps += uint(len(gpu.sparse.cameras.dense_to_entity))    * uint(size_of(u32))
	return b
}

// Same snapshot kind for the CPU-side Render_Scene. Change-set and map costs
// count the underlying dynamic-array backing store.
Render_Pool_Bytes :: struct {
	instances:      uint,
	origins:        uint,
	transforms:     uint,
	spatial:        uint,
	lights:         uint,
	cameras:        uint,
	particles:      uint,
	chunks:         uint,
	chunk_instances:uint,
	change_sets:    uint,
	entity_map:     uint,
	free_slots:     uint,
}

@(require_results)
total_render_pool_bytes :: #force_inline proc(b: Render_Pool_Bytes) -> uint {
	return b.instances + b.origins + b.transforms + b.spatial +
	       b.lights + b.cameras + b.particles + b.chunks +
	       b.chunk_instances + b.change_sets + b.entity_map + b.free_slots;
}

render_scene_byte_count :: proc(scene: ^Render_Scene) -> Render_Pool_Bytes {
	b: Render_Pool_Bytes
	if !render_scene_is_valid(scene) do return b
	b.instances        = uint(len(scene.instances))    * uint(size_of(Render_Instance))
	b.origins          = uint(len(scene.origins))      * uint(size_of(Render_Instance_Origin))
	b.transforms       = uint(len(scene.transforms))   * uint(size_of(Render_Transform))
	b.spatial          = uint(len(scene.spatial))      * uint(size_of(Render_Spatial_Metadata))
	b.lights           = uint(len(scene.lights))       * uint(size_of(Render_Light))
	b.cameras          = uint(len(scene.cameras))      * uint(size_of(Render_Camera))
	b.particles        = uint(len(scene.particles))    * uint(size_of(Render_Particle))
	b.chunks           = uint(len(scene.chunks))       * uint(size_of(Render_Chunk))
	b.chunk_instances  = uint(len(scene.chunk_instances)) * uint(size_of(u32))
	b.change_sets      = (uint(len(scene.added))   + uint(len(scene.updated)) +
	                     uint(len(scene.removed))) * uint(size_of(u32))
	// Dense by entity_id.ix; entries hold a slot id (or RENDER_INSTANCE_INVALID).
	b.entity_map       = uint(len(scene.entity_to_instance)) * uint(size_of(Render_Instance_ID))
	b.free_slots       = uint(len(scene.free_slots))   * uint(size_of(u32))
	return b
}
