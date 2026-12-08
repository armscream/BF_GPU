// BF_GPU/Vk_Sparse.odin
//
// Sparse-image primitives for the virtual-texture path. A sparse image is
// created with SPARSE_BINDING | SPARSE_RESIDENCY and owns the device memory
// its pages bind from; Vt_Core.odin supplies the page geometry and pool
// bookkeeping. Tile binding (vkQueueBindSparse) and the shader feedback loop
// are layered on top and only run when vulkan_sparse_vt_supported reports the
// hardware path.

package BF_GPU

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
	valid:          bool,
}

// vulkan_sparse_vt_supported is true only when the device exposes sparse
// residency features AND the graphics queue can host vkQueueBindSparse.
vulkan_sparse_vt_supported :: #force_inline proc() -> bool {
	return VULKAN_STATE.sparse_residency_available && VULKAN_STATE.sparse_binding_queue_available
}

@(private)
vulkan_sparse_memory_type :: proc(bits: u32, want: vk.MemoryPropertyFlags) -> (index: u32, ok: bool) {
	mem: vk.PhysicalDeviceMemoryProperties
	vk.GetPhysicalDeviceMemoryProperties(VULKAN_STATE.physical_device, &mem)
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
	if res := vk.CreateImage(VULKAN_STATE.device, &create_info, nil, &image); res != .SUCCESS {
		log.errorf("[BF_GPU/VT] CreateImage(sparse) failed: %v", res)
		return {}, false
	}

	mem_req: vk.MemoryRequirements
	vk.GetImageMemoryRequirements(VULKAN_STATE.device, image, &mem_req)

	count: u32
	vk.GetImageSparseMemoryRequirements(VULKAN_STATE.device, image, &count, nil)
	if count == 0 {
		log.error("[BF_GPU/VT] sparse image reports no memory requirements")
		vk.DestroyImage(VULKAN_STATE.device, image, nil)
		return {}, false
	}
	reqs := make([]vk.SparseImageMemoryRequirements, count, context.temp_allocator)
	vk.GetImageSparseMemoryRequirements(VULKAN_STATE.device, image, &count, raw_data(reqs))
	req := reqs[0]

	memory_type, type_ok := vulkan_sparse_memory_type(mem_req.memoryTypeBits, {.DEVICE_LOCAL})
	if !type_ok {
		memory_type, type_ok = vulkan_sparse_memory_type(mem_req.memoryTypeBits, {})
	}
	if !type_ok {
		log.error("[BF_GPU/VT] no memory type for sparse image")
		vk.DestroyImage(VULKAN_STATE.device, image, nil)
		return {}, false
	}

	alloc := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = mem_req.size,
		memoryTypeIndex = memory_type,
	}
	memory: vk.DeviceMemory
	if res := vk.AllocateMemory(VULKAN_STATE.device, &alloc, nil, &memory); res != .SUCCESS {
		log.errorf("[BF_GPU/VT] AllocateMemory(sparse) failed: %v", res)
		vk.DestroyImage(VULKAN_STATE.device, image, nil)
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
	if res := vk.CreateImageView(VULKAN_STATE.device, &view_info, nil, &view); res != .SUCCESS {
		log.errorf("[BF_GPU/VT] CreateImageView(sparse) failed: %v", res)
		vk.FreeMemory(VULKAN_STATE.device, memory, nil)
		vk.DestroyImage(VULKAN_STATE.device, image, nil)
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
	if img.view != 0 do vk.DestroyImageView(VULKAN_STATE.device, img.view, nil)
	if img.memory != 0 do vk.FreeMemory(VULKAN_STATE.device, img.memory, nil)
	if img.image != 0 do vk.DestroyImage(VULKAN_STATE.device, img.image, nil)
	img^ = {}
}

// vulkan_sparse_submit_binds issues one vkQueueBindSparse batch and waits for
// it, so the binding is visible to later commands without extra sync.
@(private)
vulkan_sparse_submit_binds :: proc(img: ^Sparse_Image, binds: []vk.SparseImageMemoryBind) -> bool {
	if img == nil || !img.valid || len(binds) == 0 do return true
	if !VULKAN_STATE.sparse_binding_queue_available {
		return false
	}

	info := vk.SparseImageMemoryBindInfo {
		image     = img.image,
		bindCount = u32(len(binds)),
		pBinds    = raw_data(binds),
	}
	bind_info := vk.BindSparseInfo {
		sType          = .BIND_SPARSE_INFO,
		imageBindCount = 1,
		pImageBinds    = &info,
	}
	fence_info := vk.FenceCreateInfo {sType = .FENCE_CREATE_INFO}
	fence: vk.Fence
	if vk.CreateFence(VULKAN_STATE.device, &fence_info, nil, &fence) != .SUCCESS {
		return false
	}
	defer vk.DestroyFence(VULKAN_STATE.device, fence, nil)

	if vk.QueueBindSparse(VULKAN_STATE.graphics_queue, 1, &bind_info, fence) != .SUCCESS {
		return false
	}
	return vk.WaitForFences(VULKAN_STATE.device, 1, &fence, true, ~u64(0)) == .SUCCESS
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

vulkan_sparse_bind_mips_above_zero :: proc(img: ^Sparse_Image) -> bool {
	if img == nil || !img.valid do return false
	g := img.granularity
	if g.width == 0 || g.height == 0 do return false
	tile_bytes := vulkan_sparse_tile_bytes(img)

	binds: [dynamic]vk.SparseImageMemoryBind
	defer delete(binds)

	// Reserve the mip tail's byte range; the bump allocator skips over it.
	tail_off := img.tail_offset
	tail_end := img.tail_offset + img.tail_size
	cursor := vk.DeviceSize(0)

	first_tail := min(img.tail_first_lod, img.mip_count)
	for level in u32(1) ..< first_tail {
		w := max(img.width >> level, 1)
		h := max(img.height >> level, 1)
		tx := (w + g.width - 1) / g.width
		ty := (h + g.height - 1) / g.height
		for y in 0 ..< ty {
			for x in 0 ..< tx {
				x0 := x * g.width
				y0 := y * g.height
				off := cursor
				if off < tail_off && off + tile_bytes > tail_off do off = tail_end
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

	if first_tail < img.mip_count && img.tail_size > 0 {
		tw := max(img.width >> first_tail, 1)
		th := max(img.height >> first_tail, 1)
		append(&binds, vk.SparseImageMemoryBind {
			subresource = {aspectMask = img.aspect, mipLevel = first_tail, arrayLayer = 0},
			offset     = {0, 0, 0},
			extent     = {tw, th, 1},
			memory     = img.memory,
			memoryOffset = tail_off,
		})
	}

	if cursor > img.memory_size {
		log.errorf("[BF_GPU/VT] bind mips above 0 needs %d bytes > allocated %d", cursor, img.memory_size)
		return false
	}
	return vulkan_sparse_submit_binds(img, binds[:])
}

// vulkan_sparse_bind_tile binds one mip tile at `memory_offset` in the image's
// backing memory. The caller supplies the offset from the physical tile pool.
vulkan_sparse_bind_tile :: proc(
	img: ^Sparse_Image,
	tile: Vt_Tile,
	tile_size: u32,
	memory_offset: vk.DeviceSize,
) -> bool {
	if img == nil || !img.valid || tile_size == 0 do return false
	level := u32(tile.mip)
	w := max(img.width >> level, 1)
	h := max(img.height >> level, 1)
	x0 := u32(tile.x) * tile_size
	y0 := u32(tile.y) * tile_size
	if x0 >= w || y0 >= h do return false

	bind := vk.SparseImageMemoryBind {
		subresource = {aspectMask = img.aspect, mipLevel = level, arrayLayer = 0},
		offset     = {i32(x0), i32(y0), 0},
		extent     = {min(tile_size, w - x0), min(tile_size, h - y0), 1},
		memory     = img.memory,
		memoryOffset = memory_offset,
	}
	return vulkan_sparse_submit_binds(img, []vk.SparseImageMemoryBind{bind})
}
