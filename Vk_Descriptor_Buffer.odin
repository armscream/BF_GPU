// BF_GPU/Vk_Descriptor_Buffer.odin
//
// Optional VK_EXT_descriptor_buffer backend for the bindless descriptor model.
// When the device exposes the extension (and the profile recommends it, or
// BF_GPU_DESCRIPTOR_BUFFER forces it), the same three-set model is backed by a
// host-visible, CPU-mapped buffer: layouts carry the DESCRIPTOR_BUFFER bit,
// descriptors are written with vkGetDescriptorEXT, and command buffers bind the
// buffer once with vkCmdBindDescriptorBuffersEXT, eliding repeated binds.
// The renderer-visible indices / tuples are unchanged; only the lowest layer
// (write descriptor / bind sets) differs.

package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:log"
import "core:mem"
import vk "vendor:vulkan"

// Descriptor_Backend selects the descriptor implementation; sets are the
// baseline and fallback.
Descriptor_Backend :: enum u8 {
	Set,
	Buffer,
}

// Canonical three-set model order. Matches the DESCRIPTOR_SET_* constants.
DB_SET_FRAME      :: 0
DB_SET_PERSISTENT :: 1
DB_SET_PER_PASS   :: 2
DB_SET_COUNT      :: 3

@(private)
Descriptor_Buffer_Backing :: struct {
	buffer:  vk.Buffer,
	alloc:   vma.Allocation,
	mapped:  rawptr,
	size:    vk.DeviceSize,
	address: vk.DeviceAddress,
	usage:   vk.BufferUsageFlags,
	valid:   bool,
}

Vulkan_Descriptor_Buffer_State :: struct {
	initialized:      bool,
	properties:       vk.PhysicalDeviceDescriptorBufferPropertiesEXT,
	offset_alignment: vk.DeviceSize,

	// Descriptor sizes from VkPhysicalDeviceDescriptorBufferPropertiesEXT.
	uniform_buffer_size:  int,
	storage_buffer_size:  int,
	sampled_image_size:   int,
	storage_image_size:   int,
	sampler_size:         int,
	combined_image_size:  int,

	// Canonical triple: per-set region size and offset inside one frame block,
	// plus the whole per-frame block stride.
	set_size:   [DB_SET_COUNT]vk.DeviceSize,
	set_offset: [DB_SET_COUNT]vk.DeviceSize,
	frame_size: vk.DeviceSize,

	canonical: Descriptor_Buffer_Backing,
	hiz:       Descriptor_Buffer_Backing,
}

@(private)
VULKAN_DESCRIPTOR_BUFFER_STATE: Vulkan_Descriptor_Buffer_State

@(private)
_DESCRIPTOR_BACKEND: Descriptor_Backend = .Set

// vulkan_descriptor_backend reports the active backend. Read-only.
vulkan_descriptor_backend :: proc() -> Descriptor_Backend {
	return _DESCRIPTOR_BACKEND
}

// descriptor_backend_select is the pure capability/environment gate: capable
// devices prefer the buffer backend unless BF_GPU_DESCRIPTOR_BUFFER overrides
// ("0"/off forces sets, "1"/on forces the buffer).
descriptor_backend_select :: proc(capable: bool, preferred: bool, env: string) -> Descriptor_Backend {
	if !capable do return .Set
	switch env {
	case "0", "off", "false":
		return .Set
	case "1", "on", "true":
		return .Buffer
	}
	if preferred do return .Buffer
	return .Set
}

// descriptor_buffer_frame_offset is the byte offset of frame `frame`'s block
// inside the canonical descriptor buffer. Pure helper, unit-tested.
descriptor_buffer_frame_offset :: proc(frame: int, frame_size: vk.DeviceSize) -> vk.DeviceSize {
	if frame < 0 do return 0
	return vk.DeviceSize(frame) * frame_size
}

// Layout creation. Mirrors Vk_Descriptor.odin's binding tables but adds the
// DESCRIPTOR_BUFFER bit and omits UPDATE_AFTER_BIND / VARIABLE_DESCRIPTOR_COUNT
// (VUID 08002): descriptor buffers size every array to its declared maximum.

vulkan_descriptor_buffer_create_layouts :: proc() -> bool {
	frame_bindings := descriptor_frame_bindings()
	frame_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		flags        = {.DESCRIPTOR_BUFFER_EXT},
		bindingCount = u32(len(frame_bindings)),
		pBindings    = &frame_bindings[0],
	}
	if vk.CreateDescriptorSetLayout(
		VULKAN_STATE.device,
		&frame_info,
		nil,
		&VULKAN_DESCRIPTOR_STATE.layouts.frame,
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] CreateDescriptorSetLayout(frame, descriptor_buffer) failed")
		return false
	}

	persistent_bindings := descriptor_persistent_bindings()
	persistent_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		flags        = {.DESCRIPTOR_BUFFER_EXT},
		bindingCount = u32(len(persistent_bindings)),
		pBindings    = &persistent_bindings[0],
	}
	if vk.CreateDescriptorSetLayout(
		VULKAN_STATE.device,
		&persistent_info,
		nil,
		&VULKAN_DESCRIPTOR_STATE.layouts.persistent,
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] CreateDescriptorSetLayout(persistent, descriptor_buffer) failed")
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, VULKAN_DESCRIPTOR_STATE.layouts.frame, nil)
		VULKAN_DESCRIPTOR_STATE.layouts = {}
		return false
	}

	per_pass_bindings := descriptor_per_pass_bindings()
	per_pass_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		flags        = {.DESCRIPTOR_BUFFER_EXT},
		bindingCount = u32(len(per_pass_bindings)),
		pBindings    = &per_pass_bindings[0],
	}
	if vk.CreateDescriptorSetLayout(
		VULKAN_STATE.device,
		&per_pass_info,
		nil,
		&VULKAN_DESCRIPTOR_STATE.layouts.per_pass,
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] CreateDescriptorSetLayout(per_pass, descriptor_buffer) failed")
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, VULKAN_DESCRIPTOR_STATE.layouts.persistent, nil)
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, VULKAN_DESCRIPTOR_STATE.layouts.frame, nil)
		VULKAN_DESCRIPTOR_STATE.layouts = {}
		return false
	}
	return true
}

// Backing buffer lifecycle.

@(private)
vulkan_descriptor_buffer_align_up :: proc(value, alignment: vk.DeviceSize) -> vk.DeviceSize {
	if alignment <= 1 do return value
	return (value + alignment - 1) & ~(alignment - 1)
}

@(private)
vulkan_descriptor_buffer_alloc_backing :: proc(
	backing: ^Descriptor_Buffer_Backing,
	size: vk.DeviceSize,
) -> bool {
	if VULKAN_STATE.device == nil || VULKAN_STATE.allocator == nil do return false
	if backing == nil || size == 0 do return false
	vulkan_descriptor_buffer_free_backing(backing)

	alignment := VULKAN_DESCRIPTOR_BUFFER_STATE.offset_alignment
	if alignment < 64 do alignment = 64

	// The buffer mixes resource and sampler descriptors, so it needs both usage
	// bits; SHADER_DEVICE_ADDRESS is what vkCmdBindDescriptorBuffersEXT consumes.
	usage := vk.BufferUsageFlags {
		.SAMPLER_DESCRIPTOR_BUFFER_EXT,
		.RESOURCE_DESCRIPTOR_BUFFER_EXT,
		.SHADER_DEVICE_ADDRESS,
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
	alloc_info := vma.AllocationCreateInfo {
		usage         = .CPU_ONLY,
		requiredFlags = {.HOST_VISIBLE, .HOST_COHERENT},
		flags         = {.MAPPED, .HOST_ACCESS_RANDOM},
	}
	alloc_info.minAlignment = alignment

	result := vma.CreateBuffer(
		VULKAN_STATE.allocator,
		create_info,
		alloc_info,
		&backing.buffer,
		&backing.alloc,
		nil,
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] descriptor buffer backing create failed: %v", result)
		backing^ = {}
		return false
	}
	if backing.mapped == nil {
		if vma.MapMemory(VULKAN_STATE.allocator, backing.alloc, &backing.mapped) != .SUCCESS {
			log.error("[BF_GPU/Vulkan] descriptor buffer backing map failed")
			vma.DestroyBuffer(VULKAN_STATE.allocator, backing.buffer, backing.alloc)
			backing^ = {}
			return false
		}
	}

	addr_info := vk.BufferDeviceAddressInfo {
		sType  = .BUFFER_DEVICE_ADDRESS_INFO,
		buffer = backing.buffer,
	}
	backing.address = vk.GetBufferDeviceAddress(VULKAN_STATE.device, &addr_info)
	backing.size    = size
	backing.usage   = usage
	backing.valid   = true

	// Poisoned descriptors are legal as long as they are never dynamically
	// used; zeroing keeps the buffer deterministic for captures.
	mem.zero(backing.mapped, int(size))
	return true
}

@(private)
vulkan_descriptor_buffer_free_backing :: proc(backing: ^Descriptor_Buffer_Backing) {
	if backing == nil do return
	if backing.buffer != {} && VULKAN_STATE.allocator != nil {
		vma.DestroyBuffer(VULKAN_STATE.allocator, backing.buffer, backing.alloc)
	}
	backing^ = {}
}

// Canonical triple setup.

vulkan_descriptor_buffer_init :: proc() -> bool {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if state.initialized do return true
	if VULKAN_STATE.device == nil do return false
	if VULKAN_DESCRIPTOR_STATE.layouts.frame == {} ||
	   VULKAN_DESCRIPTOR_STATE.layouts.persistent == {} ||
	   VULKAN_DESCRIPTOR_STATE.layouts.per_pass == {} {
		log.error("[BF_GPU/Vulkan] descriptor buffer init before layouts")
		return false
	}

	props := vk.PhysicalDeviceDescriptorBufferPropertiesEXT {
		sType = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
	}
	props2 := vk.PhysicalDeviceProperties2 {
		sType = .PHYSICAL_DEVICE_PROPERTIES_2,
		pNext = &props,
	}
	vk.GetPhysicalDeviceProperties2(VULKAN_STATE.physical_device, &props2)
	state.properties = props

	state.offset_alignment = props.descriptorBufferOffsetAlignment
	if state.offset_alignment < 1 do state.offset_alignment = 64

	state.uniform_buffer_size = int(props.uniformBufferDescriptorSize)
	state.storage_buffer_size = int(props.storageBufferDescriptorSize)
	state.sampled_image_size  = int(props.sampledImageDescriptorSize)
	state.storage_image_size  = int(props.storageImageDescriptorSize)
	state.sampler_size        = int(props.samplerDescriptorSize)
	state.combined_image_size = int(props.combinedImageSamplerDescriptorSize)

	layouts := [DB_SET_COUNT]vk.DescriptorSetLayout {
		VULKAN_DESCRIPTOR_STATE.layouts.frame,
		VULKAN_DESCRIPTOR_STATE.layouts.persistent,
		VULKAN_DESCRIPTOR_STATE.layouts.per_pass,
	}
	for set in 0 ..< DB_SET_COUNT {
		size: vk.DeviceSize
		vk.GetDescriptorSetLayoutSizeEXT(VULKAN_STATE.device, layouts[set], &size)
		if size == 0 {
			log.errorf("[BF_GPU/Vulkan] descriptor buffer layout %d has zero size", set)
			return false
		}
		state.set_size[set] = vulkan_descriptor_buffer_align_up(size, state.offset_alignment)
	}
	offset: vk.DeviceSize = 0
	for set in 0 ..< DB_SET_COUNT {
		state.set_offset[set] = offset
		offset += state.set_size[set]
	}
	state.frame_size = vulkan_descriptor_buffer_align_up(offset, state.offset_alignment)

	total := state.frame_size * vk.DeviceSize(MAX_FRAMES_IN_FLIGHT)
	if !vulkan_descriptor_buffer_alloc_backing(&state.canonical, total) {
		log.error("[BF_GPU/Vulkan] descriptor buffer canonical backing allocation failed")
		return false
	}

	state.initialized = true
	log.infof(
		"[BF_GPU/Vulkan] descriptor buffer backend ready: set sizes %d/%d/%d, %d frames x %d bytes = %d bytes",
		state.set_size[0],
		state.set_size[1],
		state.set_size[2],
		MAX_FRAMES_IN_FLIGHT,
		state.frame_size,
		total,
	)
	return true
}

vulkan_descriptor_buffer_shutdown :: proc() {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	vulkan_descriptor_buffer_free_backing(&state.canonical)
	vulkan_descriptor_buffer_free_backing(&state.hiz)
	state^ = {}
	db_bind_cache_clear()
}

// Low-level descriptor writes.

@(private)
descriptor_buffer_canonical_layouts :: proc() -> [DB_SET_COUNT]vk.DescriptorSetLayout {
	return {VULKAN_DESCRIPTOR_STATE.layouts.frame, VULKAN_DESCRIPTOR_STATE.layouts.persistent, VULKAN_DESCRIPTOR_STATE.layouts.per_pass}
}

@(private)
vulkan_descriptor_buffer_binding_offset :: proc(
	layout: vk.DescriptorSetLayout,
	binding: u32,
) -> vk.DeviceSize {
	offset: vk.DeviceSize
	vk.GetDescriptorSetLayoutBindingOffsetEXT(VULKAN_STATE.device, layout, binding, &offset)
	return offset
}

// db_put writes one descriptor at `region + bindingOffset` in `backing`.
@(private)
db_put :: proc(
	backing: ^Descriptor_Buffer_Backing,
	region: vk.DeviceSize,
	layout: vk.DescriptorSetLayout,
	binding: u32,
	type: vk.DescriptorType,
	data: vk.DescriptorDataEXT,
	size: int,
) {
	if backing == nil || !backing.valid || backing.mapped == nil do return
	if size <= 0 do return
	offset := region + vulkan_descriptor_buffer_binding_offset(layout, binding)
	if offset + vk.DeviceSize(size) > backing.size do return

	info := vk.DescriptorGetInfoEXT {
		sType = .DESCRIPTOR_GET_INFO_EXT,
		type  = type,
		data  = data,
	}
	ptr := rawptr(uintptr(backing.mapped) + uintptr(offset))
	vk.GetDescriptorEXT(VULKAN_STATE.device, &info, size, ptr)
}

@(private)
vulkan_descriptor_buffer_region :: proc(frame: int, set: u32) -> vk.DeviceSize {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	return descriptor_buffer_frame_offset(frame, state.frame_size) + state.set_offset[set]
}

// Public write helpers used by Vk_Descriptor.odin for the canonical triple.
vulkan_descriptor_buffer_write_sampled_image :: proc(
	set: u32,
	frame: int,
	binding: u32,
	index: u32,
	view: vk.ImageView,
	image_layout: vk.ImageLayout,
) {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.initialized || set >= DB_SET_COUNT || frame < 0 do return
	if view == {} do return // null sampled image; a live slot always has a view

	img := vk.DescriptorImageInfo {
		imageView   = view,
		imageLayout = image_layout,
	}
	data := vk.DescriptorDataEXT{}
	data.pSampledImage = &img
	size := state.sampled_image_size
	region := vulkan_descriptor_buffer_region(frame, set) + vk.DeviceSize(index) * vk.DeviceSize(size)
	layouts := descriptor_buffer_canonical_layouts()
	db_put(&state.canonical, region, layouts[set], binding, .SAMPLED_IMAGE, data, size)
}

vulkan_descriptor_buffer_write_sampler :: proc(
	set: u32,
	frame: int,
	binding: u32,
	index: u32,
	sampler: vk.Sampler,
) {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.initialized || set >= DB_SET_COUNT || frame < 0 do return
	if sampler == {} do return

	s := sampler
	data := vk.DescriptorDataEXT{}
	data.pSampler = &s
	size := state.sampler_size
	region := vulkan_descriptor_buffer_region(frame, set) + vk.DeviceSize(index) * vk.DeviceSize(size)
	layouts := descriptor_buffer_canonical_layouts()
	db_put(&state.canonical, region, layouts[set], binding, .SAMPLER, data, size)
}

vulkan_descriptor_buffer_write_combined_image :: proc(
	set: u32,
	frame: int,
	binding: u32,
	view: vk.ImageView,
	image_layout: vk.ImageLayout,
	sampler: vk.Sampler,
) {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.initialized || set >= DB_SET_COUNT || frame < 0 do return
	if view == {} do return

	img := vk.DescriptorImageInfo {
		sampler     = sampler,
		imageView   = view,
		imageLayout = image_layout,
	}
	data := vk.DescriptorDataEXT{}
	data.pCombinedImageSampler = &img
	size := state.combined_image_size
	region := vulkan_descriptor_buffer_region(frame, set)
	layouts := descriptor_buffer_canonical_layouts()
	db_put(&state.canonical, region, layouts[set], binding, .COMBINED_IMAGE_SAMPLER, data, size)
}

vulkan_descriptor_buffer_write_buffer :: proc(
	set: u32,
	frame: int,
	binding: u32,
	type: vk.DescriptorType,
	buffer: vk.Buffer,
	offset: vk.DeviceSize,
	range: vk.DeviceSize,
) {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.initialized || set >= DB_SET_COUNT || frame < 0 do return
	if buffer == {} do return

	addr_info := vk.BufferDeviceAddressInfo {
		sType  = .BUFFER_DEVICE_ADDRESS_INFO,
		buffer = buffer,
	}
	base := vk.GetBufferDeviceAddress(VULKAN_STATE.device, &addr_info)
	address := vk.DescriptorAddressInfoEXT {
		sType   = .DESCRIPTOR_ADDRESS_INFO_EXT,
		address = base + vk.DeviceAddress(offset),
		range   = range,
		format  = .UNDEFINED,
	}
	data := vk.DescriptorDataEXT{}
	size := state.storage_buffer_size
	#partial switch type {
	case .UNIFORM_BUFFER:
		data.pUniformBuffer = &address
		size = state.uniform_buffer_size
	case .STORAGE_BUFFER:
		data.pStorageBuffer = &address
		size = state.storage_buffer_size
	case:
		return
	}
	region := vulkan_descriptor_buffer_region(frame, set)
	layouts := descriptor_buffer_canonical_layouts()
	db_put(&state.canonical, region, layouts[set], binding, type, data, size)
}

// Auxiliary (Hi-Z) writes + binding.

vulkan_descriptor_buffer_hiz_backing :: proc() -> ^Descriptor_Buffer_Backing {
	return &VULKAN_DESCRIPTOR_BUFFER_STATE.hiz
}

// vulkan_descriptor_buffer_reserve_hiz allocates the Hi-Z descriptor buffer.
vulkan_descriptor_buffer_reserve_hiz :: proc(size: vk.DeviceSize) -> bool {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.initialized do return false
	return vulkan_descriptor_buffer_alloc_backing(&state.hiz, size)
}

vulkan_descriptor_buffer_release_hiz :: proc() {
	vulkan_descriptor_buffer_free_backing(&VULKAN_DESCRIPTOR_BUFFER_STATE.hiz)
}

// vulkan_descriptor_buffer_write_hiz_image writes an image descriptor for the
// Hi-Z linearize/downsample sets into the auxiliary backing.
vulkan_descriptor_buffer_write_hiz_image :: proc(
	region: vk.DeviceSize,
	layout: vk.DescriptorSetLayout,
	binding: u32,
	type: vk.DescriptorType,
	view: vk.ImageView,
	image_layout: vk.ImageLayout,
	sampler: vk.Sampler,
) {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.hiz.valid || view == {} do return

	img := vk.DescriptorImageInfo {
		sampler     = sampler,
		imageView   = view,
		imageLayout = image_layout,
	}
	data := vk.DescriptorDataEXT{}
	size := 0
	#partial switch type {
	case .COMBINED_IMAGE_SAMPLER:
		data.pCombinedImageSampler = &img
		size = state.combined_image_size
	case .STORAGE_IMAGE:
		data.pStorageImage = &img
		size = state.storage_image_size
	case:
		return
	}
	db_put(&state.hiz, region, layout, binding, type, data, size)
}

// Binding.

@(private)
db_bind_backing :: proc(cmd: vk.CommandBuffer, backing: ^Descriptor_Buffer_Backing) {
	if backing == nil || !backing.valid do return
	info := vk.DescriptorBufferBindingInfoEXT {
		sType   = .DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
		address = backing.address,
		usage   = backing.usage,
	}
	vk.CmdBindDescriptorBuffersEXT(cmd, 1, &info)
}

// Per-command-buffer record of the bound descriptor buffer and last offset
// selection. vkCmdBindDescriptorBuffersEXT / vkCmdSetDescriptorBufferOffsetsEXT
// persist until the buffer is reset, so a repeated bind is pure overhead.
// Entries are invalidated in vulkan_begin_command_buffer.
DESCRIPTOR_BIND_CACHE_SIZE :: 16

@(private)
Descriptor_Bind_Cache_Entry :: struct {
	cmd:             vk.CommandBuffer,
	backing_address: vk.DeviceAddress,
	// Offset selection key. `valid` is false when the backing just changed or
	// a Hi-Z bind used a different buffer, in which case offsets must be
	// re-recorded.
	valid:           bool,
	pipeline_layout: vk.PipelineLayout,
	first_set:       u32,
	count:           u32,
	frame_index:     i32,
}

@(private)
_DESCRIPTOR_BIND_CACHE: [DESCRIPTOR_BIND_CACHE_SIZE]Descriptor_Bind_Cache_Entry
@(private)
_DESCRIPTOR_BIND_CACHE_CURSOR: u32

@(private)
db_bind_cache_get :: proc(cmd: vk.CommandBuffer) -> ^Descriptor_Bind_Cache_Entry {
	free_slot: ^Descriptor_Bind_Cache_Entry
	for i in 0 ..< DESCRIPTOR_BIND_CACHE_SIZE {
		e := &_DESCRIPTOR_BIND_CACHE[i]
		if e.cmd == cmd && e.backing_address != 0 {
			return e
		}
		if e.cmd == nil && free_slot == nil {
			free_slot = e
		}
	}
	if free_slot != nil {
		free_slot^ = { cmd = cmd }
		return free_slot
	}
	// No free slot: reuse one round-robin. Evicting a live command buffer only
	// costs it a redundant bind on its next call, never a missed bind.
	slot := &_DESCRIPTOR_BIND_CACHE[_DESCRIPTOR_BIND_CACHE_CURSOR % DESCRIPTOR_BIND_CACHE_SIZE]
	_DESCRIPTOR_BIND_CACHE_CURSOR += 1
	slot^ = { cmd = cmd }
	return slot
}

// vulkan_descriptor_buffer_bind_cache_invalidate drops the binding cache entry
// for a command buffer. Called whenever the command buffer is reset, because
// reset discards the recorded descriptor buffer binding.
vulkan_descriptor_buffer_bind_cache_invalidate :: proc(cmd: vk.CommandBuffer) {
	for i in 0 ..< DESCRIPTOR_BIND_CACHE_SIZE {
		if _DESCRIPTOR_BIND_CACHE[i].cmd == cmd {
			_DESCRIPTOR_BIND_CACHE[i] = {}
		}
	}
}

@(private)
db_bind_cache_clear :: proc() {
	_DESCRIPTOR_BIND_CACHE = {}
	_DESCRIPTOR_BIND_CACHE_CURSOR = 0
}

// vulkan_descriptor_buffer_bind_sets binds the canonical frame / persistent /
// per-pass sets for `frame_index`, starting at `first_set`.
vulkan_descriptor_buffer_bind_sets :: proc(
	cmd: vk.CommandBuffer,
	bind_point: vk.PipelineBindPoint,
	pipeline_layout: vk.PipelineLayout,
	first_set: u32,
	count: u32,
	frame_index: int,
) {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.initialized || !state.canonical.valid do return
	if frame_index < 0 || frame_index >= MAX_FRAMES_IN_FLIGHT do return
	if first_set >= DB_SET_COUNT do return

	available := u32(DB_SET_COUNT) - first_set
	set_count := count < available ? count : available
	if set_count == 0 do return

	cache := db_bind_cache_get(cmd)

	// Fully redundant: same backing, same layout/set selection/offsets.
	if cache.valid &&
	   cache.backing_address == state.canonical.address &&
	   cache.pipeline_layout == pipeline_layout &&
	   cache.first_set == first_set &&
	   cache.count == set_count &&
	   cache.frame_index == i32(frame_index) {
		return
	}

	// Rebind the backing only when it changed (e.g. after a Hi-Z bind).
	if cache.backing_address != state.canonical.address {
		db_bind_backing(cmd, &state.canonical)
		cache.backing_address = state.canonical.address
		cache.valid = false
	}

	indices := [DB_SET_COUNT]u32{0, 0, 0}
	offsets: [DB_SET_COUNT]vk.DeviceSize
	for i in 0 ..< set_count {
		offsets[i] = vulkan_descriptor_buffer_region(frame_index, first_set + i)
	}
	vk.CmdSetDescriptorBufferOffsetsEXT(
		cmd,
		bind_point,
		pipeline_layout,
		first_set,
		set_count,
		&indices[0],
		&offsets[0],
	)
	cache.valid = true
	cache.pipeline_layout = pipeline_layout
	cache.first_set = first_set
	cache.count = set_count
	cache.frame_index = i32(frame_index)
}

// vulkan_descriptor_buffer_bind_hiz binds one Hi-Z set at `first_set` from the
// auxiliary descriptor buffer.
vulkan_descriptor_buffer_bind_hiz :: proc(
	cmd: vk.CommandBuffer,
	bind_point: vk.PipelineBindPoint,
	pipeline_layout: vk.PipelineLayout,
	first_set: u32,
	offset: vk.DeviceSize,
) {
	state := &VULKAN_DESCRIPTOR_BUFFER_STATE
	if !state.initialized || !state.hiz.valid do return
	cache := db_bind_cache_get(cmd)
	if cache.backing_address != state.hiz.address {
		db_bind_backing(cmd, &state.hiz)
		cache.backing_address = state.hiz.address
	}
	indices := [1]u32{0}
	offsets := [1]vk.DeviceSize{offset}
	vk.CmdSetDescriptorBufferOffsetsEXT(
		cmd,
		bind_point,
		pipeline_layout,
		first_set,
		1,
		&indices[0],
		&offsets[0],
	)
	// The canonical offset selection no longer matches what is bound.
	cache.valid = false
	cache.pipeline_layout = {}
	cache.first_set = 0
	cache.count = 0
	cache.frame_index = -1
}

// vulkan_descriptor_buffer_barrier makes device-side descriptor-buffer writes
// visible to shaders (host writes are covered by the queue-submit visibility
// operation; this exists for a future device-update path).
vulkan_descriptor_buffer_barrier :: proc(cmd: vk.CommandBuffer) {
	if cmd == nil do return
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.ALL_COMMANDS},
		srcAccessMask = {},
		dstStageMask  = {.ALL_COMMANDS},
		dstAccessMask = {.DESCRIPTOR_BUFFER_READ_EXT},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}
