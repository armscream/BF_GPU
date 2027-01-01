// BF_GPU/Vk_Sparse.odin
//
// Sparse-image primitives for the virtual-texture path. A sparse image is
// created with SPARSE_BINDING | SPARSE_RESIDENCY and owns the device memory
// its pages bind from; Vt_Core.odin supplies the page geometry and pool
// bookkeeping. Tile binding (vkQueueBindSparse) and the shader feedback loop
// are layered on top and only run when vulkan_sparse_vt_supported reports the
// hardware path.

package BF_GPU

import "core:fmt"
import "core:log"
import vk "vendor:vulkan"

// Sparse_Image is a resident sparse image plus the device memory backing it.
// `granularity` is the format-derived page size in texels; the mip tail below
// `tail_first_lod` is bound as one opaque region.
Sparse_Image :: struct {
	image:          vk.Image,
	view:           vk.ImageView,
	memory:         vk.DeviceMemory,
	memory_size:    vk.DeviceSize,
	format:         vk.Format,
	width:          u32,
	height:         u32,
	mip_count:      u32,
	aspect:         vk.ImageAspectFlags,
	granularity:    vk.Extent3D,
	tail_first_lod: u32,
	tail_offset:    vk.DeviceSize,
	tail_size:      vk.DeviceSize,
	// Streaming mode: only the levels above zero are bound at load; mip 0 is
	// populated tile by tile from the feedback loop. `mip0_base` is the start of
	// the reserved mip-0 tile range (0) and `mip0_tiles` maps it to tile count.
	streaming:      bool,
	mip0_base:      vk.DeviceSize,
	mip0_tiles:     u32,
	// Tracks which mip subresources have had their initial layout transition.
	mip_layout_init: [16]bool,
	valid:          bool,
}

// vulkan_sparse_vt_supported is true only when the device exposes sparse
// residency features AND the graphics queue can host vkQueueBindSparse.
vulkan_sparse_vt_supported :: #force_inline proc() -> bool {
	return BF_GPU_STATE.vulkan.sparse_residency_available && BF_GPU_STATE.vulkan.sparse_binding_queue_available
}

@(private)
vulkan_sparse_memory_type :: proc(bits: u32, want: vk.MemoryPropertyFlags) -> (index: u32, ok: bool) {
	mem2 := vk.PhysicalDeviceMemoryProperties2 {
		sType = .PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
	}
	vk.GetPhysicalDeviceMemoryProperties2(BF_GPU_STATE.vulkan.physical_device, &mem2)
	mem := mem2.memoryProperties
	for i in 0 ..< mem.memoryTypeCount {
		if (bits & (u32(1) << i)) == 0 do continue
		if (mem.memoryTypes[i].propertyFlags & want) == want {
			return u32(i), true
		}
	}
	return 0, false
}

// vulkan_sparse_image_create makes a sparse-resident 2D image and allocates its
// backing device memory. It does not bind pages; callers bind tiles from the
// returned memory. Returns false (and logs) when the hardware path is off.
vulkan_sparse_image_create :: proc(desc: Image_Description) -> (out: Sparse_Image, ok: bool) {
	if !vulkan_sparse_vt_supported() {
		return {}, false
	}

	vk_format := image_format_to_vk(desc.format)
	vk_usage := image_usage_to_vk(desc.usage)
	mip_count := desc.mip_count
	if mip_count == 0 do mip_count = vulkan_derive_mip_count(desc.extent.width, desc.extent.height)

	sharing_mode, sharing_count, sharing_families := vulkan_resource_sharing()
	create_info := vk.ImageCreateInfo {
		sType    = .IMAGE_CREATE_INFO,
		flags    = {.SPARSE_BINDING, .SPARSE_RESIDENCY},
		imageType = .D2,
		format   = vk_format,
		extent   = vk.Extent3D {width = desc.extent.width, height = desc.extent.height, depth = 1},
		mipLevels = mip_count,
		arrayLayers = 1,
		samples  = vulkan_samples_to_vk(desc.samples),
		tiling   = .OPTIMAL,
		usage    = vk_usage,
		sharingMode = sharing_mode,
		queueFamilyIndexCount = sharing_count,
		pQueueFamilyIndices = &sharing_families[0] if sharing_count > 0 else nil,
		initialLayout = .UNDEFINED,
	}

	image: vk.Image
	if res := vk.CreateImage(BF_GPU_STATE.vulkan.device, &create_info, nil, &image); res != .SUCCESS {
		log.errorf("[BF_GPU/VT] CreateImage(sparse) failed: %v", res)
		return {}, false
	}
	if len(desc.name) > 0 {
		vulkan_diag_set_object_name(u64(image), .IMAGE, desc.name)
	}

	mem_req: vk.MemoryRequirements
	vk.GetImageMemoryRequirements(BF_GPU_STATE.vulkan.device, image, &mem_req)

	count: u32
	vk.GetImageSparseMemoryRequirements(BF_GPU_STATE.vulkan.device, image, &count, nil)
	if count == 0 {
		log.error("[BF_GPU/VT] sparse image reports no memory requirements")
		vk.DestroyImage(BF_GPU_STATE.vulkan.device, image, nil)
		return {}, false
	}
	reqs := make([]vk.SparseImageMemoryRequirements, count, context.temp_allocator)
	vk.GetImageSparseMemoryRequirements(BF_GPU_STATE.vulkan.device, image, &count, raw_data(reqs))
	req := reqs[0]

	memory_type, type_ok := vulkan_sparse_memory_type(mem_req.memoryTypeBits, {.DEVICE_LOCAL})
	if !type_ok {
		memory_type, type_ok = vulkan_sparse_memory_type(mem_req.memoryTypeBits, {})
	}
	if !type_ok {
		log.error("[BF_GPU/VT] no memory type for sparse image")
		vk.DestroyImage(BF_GPU_STATE.vulkan.device, image, nil)
		return {}, false
	}

	alloc := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = mem_req.size,
		memoryTypeIndex = memory_type,
	}
	memory: vk.DeviceMemory
	if res := vk.AllocateMemory(BF_GPU_STATE.vulkan.device, &alloc, nil, &memory); res != .SUCCESS {
		log.errorf("[BF_GPU/VT] AllocateMemory(sparse) failed: %v", res)
		vk.DestroyImage(BF_GPU_STATE.vulkan.device, image, nil)
		return {}, false
	}

	aspect := image_aspect_mask(desc.format)
	view_info := vk.ImageViewCreateInfo {
		sType    = .IMAGE_VIEW_CREATE_INFO,
		image    = image,
		viewType = .D2,
		format   = vk_format,
		subresourceRange = vk.ImageSubresourceRange {
			aspectMask     = aspect,
			baseMipLevel   = 0,
			levelCount     = mip_count,
			baseArrayLayer = 0,
			layerCount     = 1,
		},
	}
	view: vk.ImageView
	if res := vk.CreateImageView(BF_GPU_STATE.vulkan.device, &view_info, nil, &view); res != .SUCCESS {
		log.errorf("[BF_GPU/VT] CreateImageView(sparse) failed: %v", res)
		vk.FreeMemory(BF_GPU_STATE.vulkan.device, memory, nil)
		vk.DestroyImage(BF_GPU_STATE.vulkan.device, image, nil)
		return {}, false
	}

	out = Sparse_Image {
		image          = image,
		view           = view,
		memory         = memory,
		memory_size    = mem_req.size,
		format         = vk_format,
		width          = desc.extent.width,
		height         = desc.extent.height,
		mip_count      = mip_count,
		aspect         = aspect,
		granularity    = req.formatProperties.imageGranularity,
		tail_first_lod = req.imageMipTailFirstLod,
		tail_offset    = req.imageMipTailOffset,
		tail_size      = req.imageMipTailSize,
		valid          = true,
	}
	return out, true
}

vulkan_sparse_image_destroy :: proc(img: ^Sparse_Image) {
	if img == nil || !img.valid do return
	if img.view != 0 do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, img.view, nil)
	if img.memory != 0 do vk.FreeMemory(BF_GPU_STATE.vulkan.device, img.memory, nil)
	if img.image != 0 do vk.DestroyImage(BF_GPU_STATE.vulkan.device, img.image, nil)
	img^ = {}
}

// vulkan_sparse_submit_binds issues one vkQueueBindSparse batch and waits for
// it, so the binding is visible to later commands without extra sync. The mip
// tail is bound through pImageOpaqueBinds; per-tile pages use pImageBinds.
@(private)
vulkan_sparse_submit_binds :: proc(
	img: ^Sparse_Image,
	binds: []vk.SparseImageMemoryBind,
	opaque: []vk.SparseMemoryBind = nil,
) -> bool {
	if img == nil || !img.valid do return true
	if len(binds) == 0 && len(opaque) == 0 do return true
	if !BF_GPU_STATE.vulkan.sparse_binding_queue_available {
		return false
	}

	image_info := vk.SparseImageMemoryBindInfo {
		image     = img.image,
		bindCount = u32(len(binds)),
		pBinds    = raw_data(binds),
	}
	opaque_info := vk.SparseImageOpaqueMemoryBindInfo {
		image     = img.image,
		bindCount = u32(len(opaque)),
		pBinds    = raw_data(opaque),
	}
	bind_info := vk.BindSparseInfo {
		sType                = .BIND_SPARSE_INFO,
		imageOpaqueBindCount = 1 if len(opaque) > 0 else 0,
		pImageOpaqueBinds    = &opaque_info if len(opaque) > 0 else nil,
		imageBindCount       = 1 if len(binds) > 0 else 0,
		pImageBinds          = &image_info if len(binds) > 0 else nil,
	}
	fence_info := vk.FenceCreateInfo {sType = .FENCE_CREATE_INFO}
	fence: vk.Fence
	if res := vk.CreateFence(BF_GPU_STATE.vulkan.device, &fence_info, nil, &fence); res != .SUCCESS {
		fmt.eprintfln("[BF_GPU/VT] CreateFence(bind sparse) failed: %v", res)
		return false
	}
	defer vk.DestroyFence(BF_GPU_STATE.vulkan.device, fence, nil)

	if res := vk.QueueBindSparse(BF_GPU_STATE.vulkan.graphics_queue, 1, &bind_info, fence); res != .SUCCESS {
		fmt.eprintfln("[BF_GPU/VT] QueueBindSparse failed: %v (bindCount=%d)", res, len(binds))
		return false
	}
	if res := vk.WaitForFences(BF_GPU_STATE.vulkan.device, 1, &fence, true, ~u64(0)); res != .SUCCESS {
		fmt.eprintfln("[BF_GPU/VT] WaitForFences(bind sparse) failed: %v (bindCount=%d)", res, len(binds))
		return false
	}
	return true
}

// vulkan_sparse_bind_mips_above_zero binds every mip level above 0 so a VT
// texture always has a hole-free low-resolution fallback while mip 0 streams.
// Regular tiles use the format granularity; the mip tail is one bind at
// imageMipTailOffset. The tile allocator bump-packs the regular tiles around
// the reserved tail range.
@(private)
vulkan_sparse_tile_bytes :: proc(img: ^Sparse_Image) -> vk.DeviceSize {
	g := img.granularity
	return vk.DeviceSize(vulkan_image_mip_size(img.format, g.width, g.height, 0))
}

vulkan_sparse_bind_levels :: proc(img: ^Sparse_Image, first_level: u32) -> bool {
	if img == nil || !img.valid do return false
	g := img.granularity
	if g.width == 0 || g.height == 0 do return false
	tile_bytes := vulkan_sparse_tile_bytes(img)

	binds: [dynamic]vk.SparseImageMemoryBind
	defer delete(binds)
	opaque_binds: [dynamic]vk.SparseMemoryBind
	defer delete(opaque_binds)

	// Reserve the mip tail's byte range; the bump allocator skips over it.
	tail_off := img.tail_offset
	tail_end := img.tail_offset + img.tail_size
	cursor := vk.DeviceSize(0)

	// Binding only the levels above zero (streaming) reserves mip 0's tile space
	// at the front, so the streamed pages never alias the higher levels.
	if first_level > 0 {
		tiles0 := vt_tile_count(img.width, img.height, g.width, g.height)
		mip0_bytes := vk.DeviceSize(tiles0) * tile_bytes
		if tail_off < mip0_bytes {
			fmt.eprintfln(
				"[BF_GPU/VT] mip tail at %d overlaps reserved mip0 %d bytes; capping pool",
				tail_off, mip0_bytes,
			)
			img.mip0_tiles = u32(tail_off / tile_bytes)
		} else {
			img.mip0_tiles = tiles0
		}
		img.mip0_base = 0
		cursor = mip0_bytes
	}

	first_tail := min(img.tail_first_lod, img.mip_count)
	for level in first_level ..< first_tail {
		w := max(img.width >> level, 1)
		h := max(img.height >> level, 1)
		tx := (w + g.width - 1) / g.width
		ty := (h + g.height - 1) / g.height
		for y in 0 ..< ty {
			for x in 0 ..< tx {
				x0 := x * g.width
				y0 := y * g.height
				off := cursor
				if off < tail_end && off + tile_bytes > tail_off do off = tail_end
				cursor = off + tile_bytes
				append(&binds, vk.SparseImageMemoryBind {
					subresource = {aspectMask = img.aspect, mipLevel = level, arrayLayer = 0},
					offset     = {i32(x0), i32(y0), 0},
					extent     = {min(g.width, w - x0), min(g.height, h - y0), 1},
					memory     = img.memory,
					memoryOffset = off,
				})
			}
		}
	}

	// The mip tail is not addressable as individual tiles; the spec requires it
	// to be bound as an opaque region keyed by imageMipTailOffset.
	if first_tail < img.mip_count && img.tail_size > 0 {
		append(&opaque_binds, vk.SparseMemoryBind {
			resourceOffset = tail_off,
			size           = img.tail_size,
			memory         = img.memory,
			memoryOffset   = tail_off,
		})
	}

	if cursor > img.memory_size {
		fmt.eprintfln("[BF_GPU/VT] bind levels needs %d bytes > allocated %d", cursor, img.memory_size)
		return false
	}
	return vulkan_sparse_submit_binds(img, binds[:], opaque_binds[:])
}

// vulkan_sparse_bind_mips_above_zero binds every level above 0 so a streaming
// mip 0 always has a hole-free low-resolution fallback.
vulkan_sparse_bind_mips_above_zero :: proc(img: ^Sparse_Image) -> bool {
	return vulkan_sparse_bind_levels(img, 1)
}

// vulkan_sparse_bind_all binds every level including mip 0, so the image can be
// uploaded and sampled at full resolution with no holes.
vulkan_sparse_bind_all :: proc(img: ^Sparse_Image) -> bool {
	return vulkan_sparse_bind_levels(img, 0)
}

// vulkan_backend_create_sparse_image is GPU_Backend.create_sparse_image: it
// creates the sparse image, binds all pages, and registers it under the same
// handle contract as create_image.
vulkan_backend_create_sparse_image :: proc(desc: Image_Description) -> Gpu_Image_Handle {
	if BF_GPU_STATE.vulkan.device == nil do return GPU_IMAGE_INVALID
	if !vulkan_sparse_vt_supported() do return GPU_IMAGE_INVALID

	sparse, ok := vulkan_sparse_image_create(desc)
	if !ok {
		fmt.eprintfln("[BF_GPU/VT] sparse image create failed for %dx%d", desc.extent.width, desc.extent.height)
		return GPU_IMAGE_INVALID
	}
	streaming := vulkan_vt_stream_enabled()
	bound := streaming ? vulkan_sparse_bind_mips_above_zero(&sparse) : vulkan_sparse_bind_all(&sparse)
	if !bound {
		fmt.eprintfln(
			"[BF_GPU/VT] sparse bind failed for %dx%d mips=%d mem=%d streaming=%v",
			sparse.width, sparse.height, sparse.mip_count, sparse.memory_size, streaming,
		)
		vulkan_sparse_image_destroy(&sparse)
		return GPU_IMAGE_INVALID
	}
	sparse.streaming = streaming

	handle := Gpu_Image_Handle(VULKAN_IMAGE_NEXT_ID)
	VULKAN_IMAGE_NEXT_ID += 1
	sparse_ptr := new(Sparse_Image)
	sparse_ptr^ = sparse
	entry := new(Vulkan_Image)
	entry^ = Vulkan_Image {
		image        = sparse.image,
		view         = sparse.view,
		format       = sparse.format,
		width        = sparse.width,
		height       = sparse.height,
		mip_count    = sparse.mip_count,
		array_layers = 1,
		usage        = image_usage_to_vk(desc.usage),
		owns_view    = false,
		sparse       = sparse_ptr,
	}
	VULKAN_IMAGE_MAP[handle] = entry
	diag_record_image_created(BF_GPU_STATE.module.frame_ctx.frame_idx)
	fmt.printfln(
		"[BF_GPU/VT] sparse image ready: %dx%d mips=%d gran=%dx%d streaming=%v mip0_tiles=%d handle=%v",
		sparse.width, sparse.height, sparse.mip_count,
		sparse.granularity.width, sparse.granularity.height,
		sparse.streaming, sparse.mip0_tiles, handle,
	)
	return handle
}

// vulkan_sparse_bind_tile binds one mip tile at `memory_offset` in the image's
// backing memory. The caller supplies the offset from the physical tile pool.
vulkan_sparse_bind_tile :: proc(
	img: ^Sparse_Image,
	tile: Vt_Tile,
	memory_offset: vk.DeviceSize,
) -> bool {
	if img == nil || !img.valid || img.granularity.width == 0 || img.granularity.height == 0 do return false
	level := u32(tile.mip)
	w := max(img.width >> level, 1)
	h := max(img.height >> level, 1)
	x0 := u32(tile.x) * img.granularity.width
	y0 := u32(tile.y) * img.granularity.height
	if x0 >= w || y0 >= h do return false

	bind := vk.SparseImageMemoryBind {
		subresource = {aspectMask = img.aspect, mipLevel = level, arrayLayer = 0},
		offset     = {i32(x0), i32(y0), 0},
		extent     = {min(img.granularity.width, w - x0), min(img.granularity.height, h - y0), 1},
		memory     = img.memory,
		memoryOffset = memory_offset,
	}
	return vulkan_sparse_submit_binds(img, []vk.SparseImageMemoryBind{bind})
}
