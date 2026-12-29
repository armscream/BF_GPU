// BF_GPU/Vk_Image.odin
//
// VMA-backed image / view / sampler creation and destruction, plus the
// deferred-destruction queue that retires resources once the GPU work that
// referenced them has completed.

package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:fmt"
import "core:log"
import "core:sync"
import vk "vendor:vulkan"

// All fields are backend-private; the renderer only sees Gpu_Image_Handle /
// Gpu_Image_View_Handle.
Vulkan_Image :: struct {
	image:       vk.Image,
	allocation:  vma.Allocation,
	view:        vk.ImageView, // optional: image-view paired at create time
	format:      vk.Format,
	width:       u32,
	height:      u32,
	depth:       u32,
	mip_count:   u32,
	array_layers:u32,
	usage:       vk.ImageUsageFlags,
	is_cube:     bool,
	owns_view:   bool, // true when the backend created the view in lockstep
	// Non-nil for a sparse image: the backend destroys it and frees its device
	// memory directly instead of going through VMA.
	sparse:      ^Sparse_Image,
}

// Handle registries. Each entry is a heap allocation owned by the map.
Vulkan_Image_Handle_Map       :: map[Gpu_Image_Handle]^Vulkan_Image
Vulkan_Image_View_Handle_Map  :: map[Gpu_Image_View_Handle]vk.ImageView
Vulkan_Sampler_Handle_Map     :: map[Gpu_Sampler_Handle]vk.Sampler

@(private)
VULKAN_IMAGE_MAP:        Vulkan_Image_Handle_Map
@(private)
VULKAN_IMAGE_VIEW_MAP:   Vulkan_Image_View_Handle_Map
@(private)
VULKAN_SAMPLER_MAP:      Vulkan_Sampler_Handle_Map

@(private)
VULKAN_IMAGE_NEXT_ID:        u64 = 1
@(private)
VULKAN_IMAGE_VIEW_NEXT_ID:   u64 = 1
@(private)
VULKAN_SAMPLER_NEXT_ID:      u64 = 1

// Image allocations come from per-memory-type VMA pools. Dedicated image blocks
// then stop interleaving with transient buffer blocks, so freed image memory is
// reused by other images instead of fragmenting the general allocator. One pool
// per memory type because depth/stencil or block-compressed formats can select a
// different heap than colour targets. Pools are also split by allocation priority
// bucket so render targets survive pageable-memory eviction ahead of uploads.
// Entries are created lazily and cleared in vulkan_image_pools_shutdown.
@(private)
IMAGE_POOLS: [32][3]vma.Pool

// Low / default / high priority, honoured when VK_EXT_memory_priority is enabled.
@(private)
IMAGE_POOL_PRIORITIES: [3]f32 = {0.25, 0.5, 1.0}

@(private)
vulkan_image_priority_bucket :: proc(usage: Image_Usage) -> int {
	if .Color_Attachment in usage || .Depth_Stencil_Attachment in usage || .Storage in usage || .Input_Attachment in usage {
		return 2
	}
	if .Transfer_Dst in usage && .Sampled not_in usage {
		return 0
	}
	return 1
}

// Format translation. Returns .UNDEFINED when the host-side enum has no
// equivalent; the create path turns that into a validation failure.

image_format_to_vk :: proc(format: Image_Format) -> vk.Format {
	#partial switch format {
	case .R8G8B8A8_Unorm:        return .R8G8B8A8_UNORM
	case .R8G8B8A8_Srgb:         return .R8G8B8A8_SRGB
	case .R8_Unorm:              return .R8_UNORM
	case .R8G8_Unorm:            return .R8G8_UNORM
	case .R16_Unorm:             return .R16_UNORM
	case .R16_Uint:              return .R16_UINT
	case .R16G16_Unorm:          return .R16G16_UNORM
	case .R32_Uint:              return .R32_UINT
	case .B8G8R8A8_Unorm:        return .B8G8R8A8_UNORM
	case .B8G8R8A8_Srgb:         return .B8G8R8A8_SRGB
	case .R16G16B16A16_Sfloat:   return .R16G16B16A16_SFLOAT
	case .B10G11R11_Ufloat:      return .B10G11R11_UFLOAT_PACK32
	case .R32G32B32A32_Sfloat:   return .R32G32B32A32_SFLOAT
	case .R32G32_Sfloat:         return .R32G32_SFLOAT
	case .R32_Sfloat:            return .R32_SFLOAT
	case .D32_Sfloat:            return .D32_SFLOAT
	case .D24_Unorm_S8_Uint:     return .D24_UNORM_S8_UINT
	case .D32_Sfloat_S8_Uint:   return .D32_SFLOAT_S8_UINT
	case .BC7_Unorm:            return .BC7_UNORM_BLOCK
	case .BC7_Srgb:             return .BC7_SRGB_BLOCK
	case .BC5_Unorm:            return .BC5_UNORM_BLOCK
	case .BC1_Unorm:            return .BC1_RGBA_UNORM_BLOCK
	case .BC1_Srgb:             return .BC1_RGBA_SRGB_BLOCK
	case .Undefined:             return .UNDEFINED
	}
	return .UNDEFINED
}

image_usage_to_vk :: proc(usage: Image_Usage) -> vk.ImageUsageFlags {
	flags: vk.ImageUsageFlags
	if .Color_Attachment           in usage do flags += {.COLOR_ATTACHMENT}
	if .Depth_Stencil_Attachment   in usage do flags += {.DEPTH_STENCIL_ATTACHMENT}
	if .Sampled                    in usage do flags += {.SAMPLED}
	if .Storage                    in usage do flags += {.STORAGE}
	if .Transfer_Src               in usage do flags += {.TRANSFER_SRC}
	if .Transfer_Dst               in usage do flags += {.TRANSFER_DST}
	if .Input_Attachment           in usage do flags += {.INPUT_ATTACHMENT}
	return flags
}

// vulkan_format_supports_hdr_target reports whether `format` works as a
// linearly-filtered colour attachment on the HDR path (bloom samples it
// through the shared clamp sampler).
@(private)
	vulkan_format_supports_hdr_target :: proc(format: vk.Format) -> bool {
	if BF_GPU_STATE.vulkan.physical_device == nil do return false
	props2 := vk.FormatProperties2 {
		sType = .FORMAT_PROPERTIES_2,
	}
	vk.GetPhysicalDeviceFormatProperties2(BF_GPU_STATE.vulkan.physical_device, format, &props2)
	feat := props2.formatProperties.optimalTilingFeatures
	return .COLOR_ATTACHMENT in feat && .SAMPLED_IMAGE in feat && .SAMPLED_IMAGE_FILTER_LINEAR in feat
}

// vk_to_image_format is the inverse of image_format_to_vk; .Undefined for
// formats not enumerated in Image_Format.
vk_to_image_format :: proc(format: vk.Format) -> Image_Format {
	#partial switch format {
	case .R8G8B8A8_UNORM:     return .R8G8B8A8_Unorm
	case .R8G8B8A8_SRGB:      return .R8G8B8A8_Srgb
	case .R8_UNORM:           return .R8_Unorm
	case .R8G8_UNORM:         return .R8G8_Unorm
	case .R16_UNORM:          return .R16_Unorm
	case .R16_UINT:           return .R16_Uint
	case .R16G16_UNORM:       return .R16G16_Unorm
	case .R32_UINT:           return .R32_Uint
	case .B8G8R8A8_UNORM:     return .B8G8R8A8_Unorm
	case .B8G8R8A8_SRGB:      return .B8G8R8A8_Srgb
	case .R16G16B16A16_SFLOAT:return .R16G16B16A16_Sfloat
	case .B10G11R11_UFLOAT_PACK32: return .B10G11R11_Ufloat
	case .R32G32B32A32_SFLOAT:return .R32G32B32A32_Sfloat
	case .R32G32_SFLOAT:      return .R32G32_Sfloat
	case .R32_SFLOAT:         return .R32_Sfloat
	case .D32_SFLOAT:         return .D32_Sfloat
	case .D24_UNORM_S8_UINT:  return .D24_Unorm_S8_Uint
	case .D32_SFLOAT_S8_UINT: return .D32_Sfloat_S8_Uint
	case .BC7_UNORM_BLOCK:          return .BC7_Unorm
	case .BC7_SRGB_BLOCK:           return .BC7_Srgb
	case .BC5_UNORM_BLOCK:          return .BC5_Unorm
	case .BC1_RGBA_UNORM_BLOCK:     return .BC1_Unorm
	case .BC1_RGBA_SRGB_BLOCK:      return .BC1_Srgb
	case:
		return .Undefined
	}
}

image_view_kind_to_vk :: proc(kind: Image_View_Kind) -> vk.ImageViewType {
	#partial switch kind {
	case .View_2D:           return .D2
	case .View_2D_Array:     return .D2_ARRAY
	case .View_Cube:         return .CUBE
	case .View_Cube_Array:   return .CUBE_ARRAY
	case .View_3D:           return .D3
	}
	return .D2
}

// image_aspect_mask uses DEPTH (+ STENCIL for combined formats) for
// depth-stencil formats and COLOR otherwise.
image_aspect_mask :: proc(format: Image_Format) -> vk.ImageAspectFlags {
	#partial switch format {
	case .D32_Sfloat, .D24_Unorm_S8_Uint, .D32_Sfloat_S8_Uint:
		flags: vk.ImageAspectFlags = {.DEPTH}
		if format == .D24_Unorm_S8_Uint || format == .D32_Sfloat_S8_Uint {
			flags += {.STENCIL}
		}
		return flags
	}
	return {.COLOR}
}

// Pure validation helpers; no live device needed. Each returns the first
// failure as a cstring for log.errorf; "" means ok.

// vulkan_validate_image_description rejects clearly invalid descriptions
// (zero extent, unsupported format, empty usage set).
vulkan_validate_image_description :: proc(desc: Image_Description) -> cstring {
	if desc.extent.width == 0 || desc.extent.height == 0 {
		return "image extent has a zero dimension"
	}
	if desc.extent.width > 16384 || desc.extent.height > 16384 {
		return "image extent exceeds the 16384 px VkPhysicalDeviceLimits minimum"
	}
	depth := max(desc.depth, u32(1))
	if depth > 2048 {
		return "image depth exceeds the 2048 layer VkPhysicalDeviceLimits minimum"
	}
	if depth > 1 && desc.array_layers > 1 {
		return "3D images cannot also have array layers"
	}
	if desc.mip_count == 0 || desc.mip_count > 16 {
		return "image mip_count must be in [1, 16]"
	}
	if desc.array_layers == 0 || desc.array_layers > 256 {
		return "image array_layers must be in [1, 256]"
	}
	if desc.cube && desc.array_layers != 6 {
		return "cube-compatible images must have array_layers == 6"
	}
	if desc.samples != 1 && desc.samples != 2 && desc.samples != 4 && desc.samples != 8 && desc.samples != 16 {
		return "image samples must be a power of two in {1, 2, 4, 8, 16}"
	}
	if desc.format == .Undefined {
		return "image format is Undefined"
	}
	if desc.usage == {} {
		return "image usage must include at least one Image_Usage_Flag"
	}
	// Depth-stencil formats require DEPTH_STENCIL_ATTACHMENT usage and
	// forbid color attachment usage.
	is_depth := desc.format == .D32_Sfloat ||
		desc.format == .D24_Unorm_S8_Uint ||
		desc.format == .D32_Sfloat_S8_Uint
	if is_depth {
		if .Depth_Stencil_Attachment not_in desc.usage {
			return "depth-stencil image must declare Depth_Stencil_Attachment usage"
		}
		if .Color_Attachment in desc.usage {
			return "depth-stencil image cannot declare Color_Attachment usage"
		}

	} else {
		if .Depth_Stencil_Attachment in desc.usage {
			return "color image cannot declare Depth_Stencil_Attachment usage"
		}
	}
	if desc.samples != 1 && .Color_Attachment not_in desc.usage && .Depth_Stencil_Attachment not_in desc.usage {
		return "MSAA image must declare a render-target usage"
	}
	if desc.samples != 1 && (.Storage in desc.usage) {
		return "storage images cannot be multisampled"
	}
	return ""
}

// vulkan_validate_image_view_description rejects view descriptions that
// do not match the source image or that exceed the host limits.
vulkan_validate_image_view_description :: proc(desc: Image_View_Description) -> cstring {
	if desc.image == GPU_IMAGE_INVALID {
		return "image_view references the invalid image handle"
	}
	if desc.format == .Undefined {
		return "image_view format is Undefined"
	}
	if desc.kind == .View_3D && desc.layer_count != 1 {
		return "3D image views must have layer_count == 1"
	}
	if desc.mip_count == 0 {
		return "image_view mip_count must be >= 1"
	}
	if desc.layer_count == 0 {
		return "image_view layer_count must be >= 1"
	}
	if desc.kind == .View_Cube && desc.layer_count != 6 {
		return "cube image views must have layer_count == 6"
	}
	if desc.kind == .View_Cube_Array && desc.layer_count % 6 != 0 {
		return "cube-array image views must have layer_count divisible by 6"
	}
	return ""
}

// vulkan_validate_sampler_description caps anisotropy at 16.0 (the spec
// maximum; values > 1 require device support).
vulkan_validate_sampler_description :: proc(desc: Sampler_Description) -> cstring {
	if desc.min_lod < 0 || desc.max_lod < desc.min_lod {
		return "sampler lod range is invalid"
	}
	if desc.max_anisotropy < 1.0 || desc.max_anisotropy > 16.0 {
		return "sampler max_anisotropy must be in [1.0, 16.0]"
	}
	return ""
}

// vulkan_validate_buffer_size rejects zero-sized buffers and strides that
// are not a multiple of 4: pool elements are u32 / f32 scalars, so the
// shader-side array stride must be 4-byte aligned.
vulkan_validate_buffer_size :: proc(kind: Gpu_Buffer_Kind, size: u64, stride: u32) -> cstring {
	_ = kind
	if size == 0 {
		return "buffer size is zero"
	}
	// VkBufferCreateInfo.size is a VkDeviceSize (uint64); reject
	// values that would overflow the host-side rounding.
	if size > 0x000FFFFFFFFFFFFF {
		return "buffer size exceeds VkDeviceSize limit"
	}
	// No power-of-two requirement (Gpu_Model_Component is 20 bytes).
	if stride % 4 != 0 {
		return "buffer stride must be a multiple of 4 bytes"
	}
	return ""
}

// vulkan_validate_buffer_alignment is a no-op kept for the create path:
// the minStorageBufferOffsetAlignment (>= 4) is enforced at descriptor
// binding, not creation.
vulkan_validate_buffer_alignment :: proc(size: u64, stride: u32) -> cstring {
	_ = size
	_ = stride
	return ""
}

// ---------------------------------------------------------------------------
// Creation. Public entry points live in Vulkan.odin.
// ---------------------------------------------------------------------------

// vulkan_image_pool_for returns the pool for the image's memory type, creating
// it on first use. Returns nil (caller falls back to the default allocator
// pools) when the memory type cannot be resolved or the pool cannot be created.
@(private)
vulkan_image_pool_for :: proc(create_info: vk.ImageCreateInfo, alloc_info: vma.AllocationCreateInfo, bucket: int) -> vma.Pool {
	if BF_GPU_STATE.vulkan.allocator == nil do return nil
	mem_type: u32
	if vma.FindMemoryTypeIndexForImageInfo(BF_GPU_STATE.vulkan.allocator, create_info, alloc_info, &mem_type) != .SUCCESS {
		return nil
	}
	if int(mem_type) >= len(IMAGE_POOLS) do return nil
	bucket_index := bucket
	if !BF_GPU_STATE.vulkan.memory_priority_available do bucket_index = 1
	bucket_index = clamp(bucket_index, 0, len(IMAGE_POOLS[0]) - 1)
	if IMAGE_POOLS[mem_type][bucket_index] != nil do return IMAGE_POOLS[mem_type][bucket_index]

	// blockSize 0 keeps VMA's automatic block sizing and still allows dedicated
	// allocations for resources that require them.
	pool_info := vma.PoolCreateInfo {
		memoryTypeIndex = mem_type,
		priority        = IMAGE_POOL_PRIORITIES[bucket_index],
	}
	pool: vma.Pool
	if vma.CreatePool(BF_GPU_STATE.vulkan.allocator, pool_info, &pool) != .SUCCESS {
		return nil
	}
	IMAGE_POOLS[mem_type][bucket_index] = pool
	return pool
}

// vulkan_image_pools_shutdown releases the image pools. Must run after every
// image has been destroyed and before the VMA allocator goes away.
vulkan_image_pools_shutdown :: proc() {
	if BF_GPU_STATE.vulkan.allocator == nil {
		IMAGE_POOLS = {}
		return
	}
	for i in 0 ..< len(IMAGE_POOLS) {
		for b in 0 ..< len(IMAGE_POOLS[i]) {
			if IMAGE_POOLS[i][b] != nil do vma.DestroyPool(BF_GPU_STATE.vulkan.allocator, IMAGE_POOLS[i][b])
		}
	}
	IMAGE_POOLS = {}
}

vulkan_create_image :: proc(desc: Image_Description) -> (Vulkan_Image, bool) {
	msg := vulkan_validate_image_description(desc)
	if msg != "" {
		log.errorf("[BF_GPU/Vulkan] image create rejected: %s", msg)
		vulkan_set_last_error(fmt.tprintf("image create rejected: %s", msg))
		return {}, false
	}
	if BF_GPU_STATE.vulkan.allocator == nil {
		log.error("[BF_GPU/Vulkan] image create before VMA init")
		vulkan_set_last_error("image create before VMA init")
		return {}, false
	}
	vk_format := image_format_to_vk(desc.format)
	vk_usage := image_usage_to_vk(desc.usage)
	mip_count := desc.mip_count
	if mip_count == 0 {
		mip_count = vulkan_derive_mip_count(desc.extent.width, desc.extent.height)
	}

	sharing_mode, sharing_count, sharing_families := vulkan_resource_sharing()
	// Render targets and depth buffers are only touched on the graphics queue;
	// exclusive ownership avoids CONCURRENT_MODE overhead on attachment images.
	if .Color_Attachment in desc.usage || .Depth_Stencil_Attachment in desc.usage || .Input_Attachment in desc.usage {
		sharing_mode = .EXCLUSIVE
		sharing_count = 0
		sharing_families = {}
	}
	depth := max(desc.depth, u32(1))
	create_info := vk.ImageCreateInfo {
		sType                 = .IMAGE_CREATE_INFO,
		flags                 = desc.cube ? vk.ImageCreateFlags{.CUBE_COMPATIBLE} : vk.ImageCreateFlags{},
		imageType             = depth > 1 ? vk.ImageType.D3 : vk.ImageType.D2,
		format                = vk_format,
		extent                = vk.Extent3D{
			width  = desc.extent.width,
			height = desc.extent.height,
			depth  = depth,
		},
		mipLevels             = mip_count,
		arrayLayers           = desc.array_layers,
		samples               = vulkan_samples_to_vk(desc.samples),
		tiling                = .OPTIMAL,
		usage                 = vk_usage,
		sharingMode           = sharing_mode,
		queueFamilyIndexCount = sharing_count,
		pQueueFamilyIndices   = &sharing_families[0] if sharing_count > 0 else nil,
		initialLayout         = .UNDEFINED,
	}

	bucket := vulkan_image_priority_bucket(desc.usage)
	alloc_info := vma.AllocationCreateInfo {
		// AUTO_PREFER_DEVICE keeps device-local first but allows UMA / ReBAR to
		// place the image in host-visible device memory instead of a second heap.
		usage         = .AUTO_PREFER_DEVICE,
		requiredFlags = {},
		priority      = IMAGE_POOL_PRIORITIES[bucket],
	}
	if pool := vulkan_image_pool_for(create_info, alloc_info, bucket); pool != nil {
		alloc_info.pool = pool
	}

	result: Vulkan_Image
	create_result := vma.CreateImage(
		BF_GPU_STATE.vulkan.allocator,
		create_info,
		alloc_info,
		&result.image,
		&result.allocation,
		nil,
	)
	if create_result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] CreateImage failed: %v", create_result)
		vulkan_set_last_error(fmt.tprintf("CreateImage failed: %v", create_result))
		return {}, false
	}
	result.format       = vk_format
	result.width        = desc.extent.width
	result.height       = desc.extent.height
	result.depth        = depth
	result.mip_count    = mip_count
	result.array_layers = desc.array_layers
	result.usage        = vk_usage
	result.is_cube      = desc.cube
	result.view         = {}
	result.owns_view    = false
	if len(desc.name) > 0 {
		vulkan_diag_set_object_name(u64(result.image), .IMAGE, desc.name)
	}
	return result, true
}

// ImageViewCreateInfo_Full mirrors VkImageViewCreateInfo from the C header;
// vendor:vulkan omits the trailing `samples` field the driver reads. The layout
// is ABI-compatible with the driver.
@(private)
ImageViewCreateInfo_Full :: struct {
	sType:            vk.StructureType,
	pNext:            rawptr,
	flags:            vk.ImageViewCreateFlags,
	image:            vk.Image,
	viewType:         vk.ImageViewType,
	format:           vk.Format,
	components:       vk.ComponentMapping,
	subresourceRange: vk.ImageSubresourceRange,
	samples:          vk.SampleCountFlags,
}

// vulkan_create_image_view_for_image builds a view from a description.
// aspect_override picks a single aspect for combined depth/stencil formats;
// sampled descriptors must use a DEPTH-only view, while the attachment view
// keeps DEPTH|STENCIL. Zero derives the aspect from the format.
vulkan_create_image_view_for_image :: proc(
	image: ^Vulkan_Image,
	desc: Image_View_Description,
	aspect_override: vk.ImageAspectFlags = {},
) -> (vk.ImageView, bool) {
	msg := vulkan_validate_image_view_description(desc)
	if msg != "" {
		log.errorf("[BF_GPU/Vulkan] image_view create rejected: %s", msg)
		vulkan_set_last_error(fmt.tprintf("image view create rejected: %s", msg))
		return {}, false
	}
	view_format := image_format_to_vk(desc.format)
	aspect := aspect_override
	if aspect == {} do aspect = image_aspect_mask(desc.format)
	create_info := ImageViewCreateInfo_Full {
		sType    = .IMAGE_VIEW_CREATE_INFO,
		image    = image.image,
		viewType = image_view_kind_to_vk(desc.kind),
		format   = view_format,
		samples  = vulkan_samples_to_vk(desc.samples),
		components = vk.ComponentMapping {
			r = .IDENTITY,
			g = .IDENTITY,
			b = .IDENTITY,
			a = .IDENTITY,
		},
		subresourceRange = vk.ImageSubresourceRange {
			aspectMask     = aspect,
			baseMipLevel   = desc.base_mip,
			levelCount     = desc.mip_count,
			baseArrayLayer = desc.base_layer,
			layerCount     = desc.layer_count,
		},
	}
	out: vk.ImageView
	create_result := vk.CreateImageView(
		BF_GPU_STATE.vulkan.device,
		cast(^vk.ImageViewCreateInfo)&create_info,
		nil,
		&out,
	)
	if create_result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] CreateImageView failed: %v", create_result)
		vulkan_set_last_error(fmt.tprintf("CreateImageView failed: %v", create_result))
		return {}, false
	}
	return out, true
}

vulkan_create_image_view :: proc(
	image_handle: Gpu_Image_Handle,
	desc: Image_View_Description,
) -> (vk.ImageView, bool) {
	image, ok := VULKAN_IMAGE_MAP[image_handle]
	if !ok || image == nil {
		log.error("[BF_GPU/Vulkan] image_view references unknown image handle")
		vulkan_set_last_error("image view references an unknown image handle")
		return {}, false
	}
	return vulkan_create_image_view_for_image(image, desc)
}

// ---------------------------------------------------------------------------
// Sampler creation.
// ---------------------------------------------------------------------------

sampler_filter_to_vk :: proc(filter: Sampler_Filter) -> vk.Filter {
	switch filter {
	case .Nearest: return .NEAREST
	case .Linear:  return .LINEAR
	}
	return .NEAREST
}

sampler_mipmap_mode_to_vk :: proc(filter: Sampler_Filter) -> vk.SamplerMipmapMode {
	switch filter {
	case .Nearest: return .NEAREST
	case .Linear:  return .LINEAR
	}
	return .NEAREST
}

sampler_address_mode_to_vk :: proc(mode: Sampler_Address_Mode) -> vk.SamplerAddressMode {
	switch mode {
	case .Repeat:           return .REPEAT
	case .Mirrored_Repeat:  return .MIRRORED_REPEAT
	case .Clamp_To_Edge:    return .CLAMP_TO_EDGE
	case .Clamp_To_Border:  return .CLAMP_TO_BORDER
	}
	return .CLAMP_TO_EDGE
}

vulkan_create_sampler :: proc(desc: Sampler_Description) -> (vk.Sampler, bool) {
	msg := vulkan_validate_sampler_description(desc)
	if msg != "" {
		log.errorf("[BF_GPU/Vulkan] sampler create rejected: %s", msg)
		vulkan_set_last_error(fmt.tprintf("sampler create rejected: %s", msg))
		return {}, false
	}
	enable_aniso := desc.max_anisotropy > 1.0
	create_info := vk.SamplerCreateInfo {
		sType                   = .SAMPLER_CREATE_INFO,
		magFilter               = sampler_filter_to_vk(desc.mag_filter),
		minFilter               = sampler_filter_to_vk(desc.min_filter),
		mipmapMode              = sampler_mipmap_mode_to_vk(desc.mipmap_mode),
		addressModeU            = sampler_address_mode_to_vk(desc.address_u),
		addressModeV            = sampler_address_mode_to_vk(desc.address_v),
		addressModeW            = sampler_address_mode_to_vk(desc.address_w),
		mipLodBias              = 0.0,
		anisotropyEnable        = b32(enable_aniso),
		maxAnisotropy           = desc.max_anisotropy,
		compareEnable           = false,
		compareOp               = .ALWAYS,
		minLod                  = desc.min_lod,
		maxLod                  = desc.max_lod,
		borderColor             = .FLOAT_OPAQUE_BLACK,
		unnormalizedCoordinates = false,
	}
	out: vk.Sampler
	create_result := vk.CreateSampler(BF_GPU_STATE.vulkan.device, &create_info, nil, &out)
	if create_result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] CreateSampler failed: %v", create_result)
		vulkan_set_last_error(fmt.tprintf("CreateSampler failed: %v", create_result))
		return {}, false
	}
	diag_record_sampler_created()
	return out, true
}

// ---------------------------------------------------------------------------
// Destruction. _now procs run synchronously (shutdown); defer_* queue an
// entry reaped once its completion value is signaled.
// ---------------------------------------------------------------------------

vulkan_destroy_image_now :: proc(image: ^Vulkan_Image) {
	if image == nil do return
	if image.sparse != nil {
		vulkan_sparse_image_destroy(image.sparse)
		free(image.sparse)
		image^ = {}
		return
	}
	if image.view != {} && image.owns_view {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, image.view, nil)
		image.view = {}
	}
	if image.image != {} && BF_GPU_STATE.vulkan.allocator != nil {
		vma.DestroyImage(BF_GPU_STATE.vulkan.allocator, image.image, image.allocation)
	}
	image^ = {}
}

vulkan_destroy_image_view_now :: proc(view: vk.ImageView) {
	if view == {} do return
	if BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
	}
}

vulkan_destroy_sampler_now :: proc(sampler: vk.Sampler) {
	if sampler == {} do return
	if BF_GPU_STATE.vulkan.device != nil {
		vk.DestroySampler(BF_GPU_STATE.vulkan.device, sampler, nil)
	}
	diag_record_sampler_destroyed()
}

// vulkan_clear_resource_maps frees every image / view / sampler. Called from
// vulkan_shutdown after the device is idle and the defer queue has drained.
vulkan_clear_resource_maps :: proc() {
	for _, entry in VULKAN_IMAGE_MAP {
		if entry != nil {
			vulkan_destroy_image_now(entry)
			free(entry)
		}
	}
	clear(&VULKAN_IMAGE_MAP)
	VULKAN_IMAGE_NEXT_ID = 1

	for _, view in VULKAN_IMAGE_VIEW_MAP {
		vulkan_destroy_image_view_now(view)
	}
	clear(&VULKAN_IMAGE_VIEW_MAP)
	VULKAN_IMAGE_VIEW_NEXT_ID = 1

	for _, sampler in VULKAN_SAMPLER_MAP {
		vulkan_destroy_sampler_now(sampler)
	}
	clear(&VULKAN_SAMPLER_MAP)
	VULKAN_SAMPLER_NEXT_ID = 1
}

// vulkan_derive_mip_count returns floor(log2(max(width, height))) + 1.
vulkan_derive_mip_count :: proc(width, height: u32) -> u32 {
	largest := max(width, height)
	count: u32 = 1
	for largest > 1 {
		largest = largest >> 1
		count += 1
	}
	return count
}

vulkan_samples_to_vk :: proc(samples: u32) -> vk.SampleCountFlags {
	switch samples {
	case 1:  return vk.SampleCountFlags{vk.SampleCountFlag._1}
	case 2:  return vk.SampleCountFlags{vk.SampleCountFlag._2}
	case 4:  return vk.SampleCountFlags{vk.SampleCountFlag._4}
	case 8:  return vk.SampleCountFlags{vk.SampleCountFlag._8}
	case 16: return vk.SampleCountFlags{vk.SampleCountFlag._16}
	}
	return vk.SampleCountFlags{vk.SampleCountFlag._1}
}

// vulkan_image_barrier records one single-image layout transition. It expresses
// the common case only: queue-family ownership is always IGNORED, and the
// subresource defaults cover a single-mip, single-layer color image.
@(private)
vulkan_image_barrier :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	src_stage: vk.PipelineStageFlags2,
	src_access: vk.AccessFlags2,
	dst_stage: vk.PipelineStageFlags2,
	dst_access: vk.AccessFlags2,
	old_layout, new_layout: vk.ImageLayout,
	aspect: vk.ImageAspectFlags = {.COLOR},
	base_mip: u32 = 0,
	mip_count: u32 = 1,
	base_layer: u32 = 0,
	layer_count: u32 = 1,
) {
	barrier := vk.ImageMemoryBarrier2 {
		sType               = .IMAGE_MEMORY_BARRIER_2,
		srcStageMask        = src_stage,
		srcAccessMask       = src_access,
		dstStageMask        = dst_stage,
		dstAccessMask       = dst_access,
		oldLayout           = old_layout,
		newLayout           = new_layout,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		image               = image,
		subresourceRange    = {
			aspectMask     = aspect,
			baseMipLevel   = base_mip,
			levelCount     = mip_count,
			baseArrayLayer = base_layer,
			layerCount     = layer_count,
		},
	}
	dep := vk.DependencyInfo {
		sType                   = .DEPENDENCY_INFO,
		imageMemoryBarrierCount = 1,
		pImageMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// Deferred destruction: vkDestroyBuffer / vkDestroyImage must not run while the
// GPU may still read or write the resource. Entries are queued with the current
// graphics_timeline_value and reaped once that completion value is reached.

@(private)
Vulkan_Deferred_Destruction :: struct {
	kind:    Vulkan_Deferred_Kind,
	tag:     u64, // graphics completion value required before release
	// until_compute is the compute timeline value that must also complete before
	// release. Streamed geometry is read by the async culling dispatch on the
	// compute queue, so a resource guarded only by the graphics timeline can be
	// freed while that dispatch still reads it. 0 when compute is unavailable.
	until_compute: u64,
	// At most one field is set, selected by `kind`.
	image:   ^Vulkan_Image,
	view:    vk.ImageView,
	sampler: vk.Sampler,
	buffer:  ^Vulkan_Buffer,
}

Vulkan_Deferred_Kind :: enum {
	Buffer,
	Image,
	Image_View,
	Sampler,
}

@(private)
VULKAN_DEFER_QUEUE: [dynamic]Vulkan_Deferred_Destruction

// Producers (frame submit, asset unload) and the GC consumer (top of
// vulkan_frame) run concurrently; the mutex serialises them. LOCKED only guards
// the GC walk and is not a thread-safety primitive.
@(private)
VULKAN_DEFER_QUEUE_LOCKED: bool
@(private)
VULKAN_DEFER_QUEUE_MUTEX: sync.Mutex

vulkan_defer_init :: proc() {
	sync.mutex_lock(&VULKAN_DEFER_QUEUE_MUTEX)
	defer sync.mutex_unlock(&VULKAN_DEFER_QUEUE_MUTEX)
	clear(&VULKAN_DEFER_QUEUE)
	VULKAN_DEFER_QUEUE_LOCKED = false
}

vulkan_defer_shutdown :: proc() {
	sync.mutex_lock(&VULKAN_DEFER_QUEUE_MUTEX)
	defer sync.mutex_unlock(&VULKAN_DEFER_QUEUE_MUTEX)
	for entry in VULKAN_DEFER_QUEUE {
		vulkan_destroy_deferred_entry(entry)
	}
	clear(&VULKAN_DEFER_QUEUE)
}

// vulkan_destroy_deferred_entry releases one queued entry. Images / buffers are
// heap-owned by the queue and freed here; views / samplers are handles only.
@(private)
vulkan_destroy_deferred_entry :: proc(entry: Vulkan_Deferred_Destruction) {
	switch entry.kind {
	case .Buffer:
		if entry.buffer != nil {
			vulkan_destroy_buffer_now(entry.buffer)
			free(entry.buffer)
		}
	case .Image:
		if entry.image != nil {
			vulkan_destroy_image_now(entry.image)
			free(entry.image)
		}
	case .Image_View:
		vulkan_destroy_image_view_now(entry.view)
	case .Sampler:
		vulkan_destroy_sampler_now(entry.sampler)
	}
}

// vulkan_defer_push is the shared append path. It refuses new entries while the
// GC walk holds the queue so the iterator sees a stable snapshot.
@(private)
vulkan_defer_push :: proc(source_entry: Vulkan_Deferred_Destruction, what: string) {
	sync.mutex_lock(&VULKAN_DEFER_QUEUE_MUTEX)
	defer sync.mutex_unlock(&VULKAN_DEFER_QUEUE_MUTEX)
	if VULKAN_DEFER_QUEUE_LOCKED {
		log.warnf("[BF_GPU/Vulkan] defer_%s_destruction called while queue is locked; leaking", what)
		return
	}
	entry := source_entry
	// Snapshot the compute timeline at deferral so the release also waits on the
	// async culling queue, which can still reference the resource after the
	// graphics timeline has advanced past `entry.tag`.
	entry.until_compute = BF_GPU_STATE.vulkan.compute_timeline_value
	append(&VULKAN_DEFER_QUEUE, entry)
}

vulkan_defer_image_destruction :: proc(image: ^Vulkan_Image, tag: u64) {
	if image == nil do return
	vulkan_defer_push({kind = .Image, tag = tag, image = image}, "image")
}

vulkan_defer_image_view_destruction :: proc(view: vk.ImageView, tag: u64) {
	vulkan_defer_push({kind = .Image_View, tag = tag, view = view}, "image_view")
}

vulkan_defer_sampler_destruction :: proc(sampler: vk.Sampler, tag: u64) {
	vulkan_defer_push({kind = .Sampler, tag = tag, sampler = sampler}, "sampler")
}

vulkan_defer_buffer_destruction :: proc(buffer: ^Vulkan_Buffer, tag: u64) {
	if buffer == nil do return
	vulkan_defer_push({kind = .Buffer, tag = tag, buffer = buffer}, "buffer")
}

// vulkan_collect_garbage reaps every queued entry whose graphics tag is <= up_to
// AND whose compute tag has completed. Streamed geometry is referenced by both
// the graphics and the async compute (culling) queue, so gating on the graphics
// timeline alone frees resources the compute queue still reads (UAF). Returns
// the number destroyed.
vulkan_collect_garbage :: proc(up_to: u64) -> int {
	sync.mutex_lock(&VULKAN_DEFER_QUEUE_MUTEX)
	defer sync.mutex_unlock(&VULKAN_DEFER_QUEUE_MUTEX)
	if len(VULKAN_DEFER_QUEUE) == 0 do return 0
	VULKAN_DEFER_QUEUE_LOCKED = true
	defer VULKAN_DEFER_QUEUE_LOCKED = false

	// The compute timeline is a separate sequence; a graphics tag does not imply
	// its paired compute submission completed when the compute queue runs ahead.
	// 0 when async compute is off, which makes the gate a no-op.
	compute_up_to := vulkan_compute_timeline_counter()

	destroyed := 0
	keep: [dynamic]Vulkan_Deferred_Destruction
	defer delete(keep)

	for entry in VULKAN_DEFER_QUEUE {
		if entry.tag <= up_to && entry.until_compute <= compute_up_to {
			vulkan_destroy_deferred_entry(entry)
			destroyed += 1
		} else {
			append(&keep, entry)
		}
	}

	// Replace the queue with the survivors; mutating it in-place would
	// invalidate the iterator above.
	clear(&VULKAN_DEFER_QUEUE)
	for entry in keep {
		append(&VULKAN_DEFER_QUEUE, entry)
	}

	if destroyed > 0 {
		log.infof("[BF_GPU/Vulkan] GC'd %d deferred destructions (tag<= %d)", destroyed, up_to)
	}
	return destroyed
}

vulkan_defer_queue_len :: proc() -> int {
	sync.mutex_lock(&VULKAN_DEFER_QUEUE_MUTEX)
	defer sync.mutex_unlock(&VULKAN_DEFER_QUEUE_MUTEX)
	return len(VULKAN_DEFER_QUEUE)
}