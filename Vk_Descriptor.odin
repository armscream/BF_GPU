// Bindless descriptor model: set 0 = frame, 1 = persistent / bindless, 2 = per-pass.
// Bindless indices come from vulkan_descriptor_bind_texture and stay stable across
// rebinding an asset to a different VkImage.

package BF_GPU

import "core:log"
import "core:os"
import vk "vendor:vulkan"

// Set indices + binding model; baked into the GLSL source.

DESCRIPTOR_SET_FRAME      :: 0
DESCRIPTOR_SET_PERSISTENT :: 1
DESCRIPTOR_SET_PER_PASS   :: 2

BIND_FRAME_GLOBAL_CONTEXT :: 0 // set 0, UBO with view/proj/eye/etc.

BIND_PERSISTENT_MATERIAL_POOL :: 0 // set 1, storage buffer
BIND_PERSISTENT_TRANSFORM_POOL :: 1 // set 1, storage buffer
BIND_PERSISTENT_MODEL_POOL     :: 2 // set 1, storage buffer
BIND_PERSISTENT_BINDLESS_TEX   :: 3 // set 1, runtime sampled-image array (texture2D)
BIND_PERSISTENT_BINDLESS_CUBE  :: 4 // set 1, runtime sampled-cube array (textureCube)
BIND_PERSISTENT_BINDLESS_ATLAS :: 5 // set 1, runtime sampled-image array (texture2DArray)
BIND_PERSISTENT_BINDLESS_SAMP  :: 6 // set 1, runtime sampler array (last: variable count)

BIND_PER_PASS_DEPTH_PYRAMID :: 0 // set 2, combined image sampler
BIND_PER_PASS_SHADOW_MAP    :: 1 // set 2, combined image sampler (directional shadow map)
BIND_PER_PASS_ENV_CUBE      :: 2 // set 2, combined image sampler (prefiltered specular cube)
BIND_PER_PASS_IRRADIANCE_CUBE :: 3 // set 2, combined image sampler (diffuse irradiance cube)
BIND_PER_PASS_BRDF_LUT      :: 4 // set 2, combined image sampler (split-sum DFG LUT)
BIND_PER_PASS_SHADOW_DYNAMIC_MAP :: 5 // set 2, combined image sampler (dynamic foliage/actor cascades)
BIND_PER_PASS_SUN_CONTACT_SHADOW :: 6 // set 2, combined image sampler (screen-space sun contact shadows)

// Capacity for the bindless arrays, under per-stage descriptor-indexing limits.
DESCRIPTOR_BINDLESS_TEXTURES_MAX :: 8192
DESCRIPTOR_BINDLESS_CUBES_MAX    :: 32
DESCRIPTOR_BINDLESS_SAMPLERS_MAX :: 32
// Material textures live in texture2DArray atlases; one slot per atlas.
DESCRIPTOR_BINDLESS_ATLASES_MAX  :: 2048

// Pool sizing: frame + persistent + per-pass + compute-safe per-pass.
DESCRIPTOR_POOL_MAX_SETS :: MAX_FRAMES_IN_FLIGHT * 4

Vulkan_Descriptor_Layouts :: struct {
	frame:      vk.DescriptorSetLayout,
	persistent: vk.DescriptorSetLayout,
	per_pass:   vk.DescriptorSetLayout,
}

// Per-frame-in-flight set triple; bindless indices are global.
Vulkan_Descriptor_Sets :: struct {
	frame:            [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	persistent:       [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	per_pass:         [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	// Same layout as per_pass, but bindings never reference exclusive
	// render-target images. Compute-queue dispatches bind this variant so
	// graphics-only images do not show cross-queue usage.
	per_pass_compute: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
}

@(private)
VULKAN_DESCRIPTOR_STATE: Vulkan_Descriptor_State

Vulkan_Descriptor_State :: struct {
	layouts: Vulkan_Descriptor_Layouts,
	pool:    vk.DescriptorPool,
	sets:    Vulkan_Descriptor_Sets,
	// Texture handle -> bindless slot, stable until unbound.
	texture_to_index:   map[Gpu_Image_Handle]u32,
	sampler_to_index:   map[Gpu_Sampler_Handle]u32,
	cube_to_index:      map[Gpu_Image_Handle]u32,
	atlas_to_index:     map[Gpu_Image_Handle]u32,
	// Reverse map: bindless slot -> handle, used to free every texture at destruction.
	index_to_texture:   [dynamic]Gpu_Image_Handle,
	index_to_sampler:   [dynamic]Gpu_Sampler_Handle,
	index_to_cube:      [dynamic]Gpu_Image_Handle,
	index_to_atlas:     [dynamic]Gpu_Image_Handle,
	// Free lists for slot recycling.
	free_texture_slots: [dynamic]u32,
	free_sampler_slots: [dynamic]u32,
	free_cube_slots:    [dynamic]u32,
	free_atlas_slots:   [dynamic]u32,
	initialized:        bool,
}


// Creates the layouts plus either the descriptor pool / per-frame sets or the
// descriptor buffer backend.
// Persistent 1x1 image view used as the image half of combined image sampler
// descriptors for the sampler-only bindless array. Keeping the binding combined
// avoids descriptor sets whose layout contains a standalone sampler binding.
@(private)
VULKAN_DESCRIPTOR_DUMMY_IMAGE: Vulkan_Image
@(private)
VULKAN_DESCRIPTOR_DUMMY_VIEW: vk.ImageView

@(private)
vulkan_descriptor_dummy_init :: proc() -> bool {
	if VULKAN_DESCRIPTOR_DUMMY_VIEW != {} do return true
	desc := image_description_default(
		.R8G8B8A8_Unorm,
		Image_Extent_2D{width = 1, height = 1},
		{.Sampled},
	)
	img, ok := vulkan_create_image(desc)
	if !ok do return false
	view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, .R8G8B8A8_Unorm)
	view, view_ok := vulkan_create_image_view_for_image(&img, view_desc)
	if !view_ok {
		vulkan_destroy_image_now(&img)
		return false
	}
	VULKAN_DESCRIPTOR_DUMMY_IMAGE = img
	VULKAN_DESCRIPTOR_DUMMY_VIEW = view
	return true
}

@(private)
vulkan_descriptor_dummy_shutdown :: proc() {
	if VULKAN_DESCRIPTOR_DUMMY_VIEW != {} {
		if BF_GPU_STATE.vulkan.device != nil {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, VULKAN_DESCRIPTOR_DUMMY_VIEW, nil)
		}
		VULKAN_DESCRIPTOR_DUMMY_VIEW = {}
	}
	if VULKAN_DESCRIPTOR_DUMMY_IMAGE.image != {} {
		vulkan_destroy_image_now(&VULKAN_DESCRIPTOR_DUMMY_IMAGE)
	}
}

vulkan_descriptor_init :: proc() -> bool {
	if VULKAN_DESCRIPTOR_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] descriptor_init called twice; ignoring")
		return true
	}
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] descriptor_init before device creation")
		return false
	}
	if !vulkan_descriptor_dummy_init() {
		log.error("[BF_GPU/Vulkan] descriptor dummy combined-image view creation failed")
		return false
	}

	// Descriptor sets are the default; BF_GPU_DESCRIPTOR_BUFFER=1 opts into buffer (when available).
	_DESCRIPTOR_BACKEND = .Set
	if BF_GPU_STATE.vulkan.descriptor_buffer_available {
		env := os.get_env_alloc("BF_GPU_DESCRIPTOR_BUFFER", context.temp_allocator)
		_DESCRIPTOR_BACKEND = descriptor_backend_select(
			true,
			BF_GPU_STATE.vulkan.profile.prefer_descriptor_buffer,
			string(env),
		)
	}

	if _DESCRIPTOR_BACKEND == .Buffer {
		if vulkan_descriptor_buffer_create_layouts() && vulkan_descriptor_buffer_init() {
			vulkan_descriptor_init_tables()
			VULKAN_DESCRIPTOR_STATE.initialized = true
			log.info("[BF_GPU/Vulkan] bindless descriptor model initialized (descriptor buffer backend)")
			return true
		}
		// Any buffer failure drops to the baseline path rather than leaving no descriptors.
		log.warn("[BF_GPU/Vulkan] descriptor buffer init failed; falling back to descriptor sets")
		vulkan_descriptor_buffer_shutdown()
		vulkan_descriptor_destroy_layouts()
		_DESCRIPTOR_BACKEND = .Set
	}

	// Culling pipelines use set 2 only; shading pipelines compose all three.
	if !vulkan_descriptor_create_layouts() {
		log.error("[BF_GPU/Vulkan] descriptor layout creation failed")
		return false
	}
	if !vulkan_descriptor_create_pool() {
		log.error("[BF_GPU/Vulkan] descriptor pool creation failed")
		vulkan_descriptor_destroy_layouts()
		return false
	}
	if !vulkan_descriptor_allocate_sets() {
		log.error("[BF_GPU/Vulkan] descriptor set allocation failed")
		vulkan_descriptor_destroy_pool()
		vulkan_descriptor_destroy_layouts()
		return false
	}

	vulkan_descriptor_init_tables()
	VULKAN_DESCRIPTOR_STATE.initialized = true
	log.info("[BF_GPU/Vulkan] bindless descriptor model initialized")
	return true
}

// Initializes the bindless index tables (shared by both backends).
@(private)
vulkan_descriptor_init_tables :: proc() {
	VULKAN_DESCRIPTOR_STATE.texture_to_index = make(map[Gpu_Image_Handle]u32)
	VULKAN_DESCRIPTOR_STATE.sampler_to_index = make(map[Gpu_Sampler_Handle]u32)
	VULKAN_DESCRIPTOR_STATE.cube_to_index = make(map[Gpu_Image_Handle]u32)
	VULKAN_DESCRIPTOR_STATE.atlas_to_index = make(map[Gpu_Image_Handle]u32)
	VULKAN_DESCRIPTOR_STATE.index_to_texture = make([dynamic]Gpu_Image_Handle)
	VULKAN_DESCRIPTOR_STATE.index_to_sampler = make([dynamic]Gpu_Sampler_Handle)
	VULKAN_DESCRIPTOR_STATE.index_to_cube = make([dynamic]Gpu_Image_Handle)
	VULKAN_DESCRIPTOR_STATE.index_to_atlas = make([dynamic]Gpu_Image_Handle)
	VULKAN_DESCRIPTOR_STATE.free_texture_slots = make([dynamic]u32)
	VULKAN_DESCRIPTOR_STATE.free_sampler_slots = make([dynamic]u32)
	VULKAN_DESCRIPTOR_STATE.free_cube_slots = make([dynamic]u32)
	VULKAN_DESCRIPTOR_STATE.free_atlas_slots = make([dynamic]u32)
}

vulkan_descriptor_shutdown :: proc() {
	if !VULKAN_DESCRIPTOR_STATE.initialized {
		vulkan_descriptor_dummy_shutdown()
		return
	}

	if _DESCRIPTOR_BACKEND == .Buffer {
		vulkan_descriptor_buffer_shutdown()
	} else {
		// Reset persistent descriptors to unbound so destroying views/samplers after
		// device idle does not see dangling descriptor references.
		vulkan_descriptor_reset_persistent_sets()
	}

	delete(VULKAN_DESCRIPTOR_STATE.texture_to_index)
	delete(VULKAN_DESCRIPTOR_STATE.sampler_to_index)
	delete(VULKAN_DESCRIPTOR_STATE.cube_to_index)
	delete(VULKAN_DESCRIPTOR_STATE.atlas_to_index)
	delete(VULKAN_DESCRIPTOR_STATE.index_to_texture)
	delete(VULKAN_DESCRIPTOR_STATE.index_to_sampler)
	delete(VULKAN_DESCRIPTOR_STATE.index_to_cube)
	delete(VULKAN_DESCRIPTOR_STATE.index_to_atlas)
	delete(VULKAN_DESCRIPTOR_STATE.free_texture_slots)
	delete(VULKAN_DESCRIPTOR_STATE.free_sampler_slots)
	delete(VULKAN_DESCRIPTOR_STATE.free_cube_slots)
	delete(VULKAN_DESCRIPTOR_STATE.free_atlas_slots)

	vulkan_descriptor_destroy_sets()
	vulkan_descriptor_destroy_pool()
	vulkan_descriptor_destroy_layouts()
	vulkan_descriptor_dummy_shutdown()

	_DESCRIPTOR_BACKEND = .Set
	VULKAN_DESCRIPTOR_STATE.initialized = false
}

vulkan_descriptor_initialized :: proc() -> bool {
	return VULKAN_DESCRIPTOR_STATE.initialized
}

vulkan_descriptor_layouts_get :: proc() -> Vulkan_Descriptor_Layouts {
	return VULKAN_DESCRIPTOR_STATE.layouts
}

vulkan_descriptor_sets_get :: proc() -> Vulkan_Descriptor_Sets {
	return VULKAN_DESCRIPTOR_STATE.sets
}

// Returns the three layouts in set order for VkPipelineLayoutCreateInfo.
@(private)
_VK_DESCRIPTOR_PIPELINE_LAYOUTS: [3]vk.DescriptorSetLayout

vulkan_descriptor_pipeline_layouts :: proc() -> []vk.DescriptorSetLayout {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return nil
	_VK_DESCRIPTOR_PIPELINE_LAYOUTS[0] = VULKAN_DESCRIPTOR_STATE.layouts.frame
	_VK_DESCRIPTOR_PIPELINE_LAYOUTS[1] = VULKAN_DESCRIPTOR_STATE.layouts.persistent
	_VK_DESCRIPTOR_PIPELINE_LAYOUTS[2] = VULKAN_DESCRIPTOR_STATE.layouts.per_pass
	return _VK_DESCRIPTOR_PIPELINE_LAYOUTS[:]
}

// Binding tables are shared with the descriptor-buffer backend.

@(private)
descriptor_frame_bindings :: proc() -> [1]vk.DescriptorSetLayoutBinding {
	return {
		{
			binding         = BIND_FRAME_GLOBAL_CONTEXT,
			descriptorType  = .UNIFORM_BUFFER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE, .VERTEX, .FRAGMENT, .TASK_EXT, .TASK_NV, .MESH_EXT, .MESH_NV},
		},
	}
}

@(private)
descriptor_persistent_bindings :: proc() -> [7]vk.DescriptorSetLayoutBinding {
	return {
		{
			binding         = BIND_PERSISTENT_MATERIAL_POOL,
			descriptorType  = .STORAGE_BUFFER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT, .COMPUTE},
		},
		{
			binding         = BIND_PERSISTENT_TRANSFORM_POOL,
			descriptorType  = .STORAGE_BUFFER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE, .VERTEX, .TASK_EXT, .TASK_NV, .MESH_EXT, .MESH_NV},
		},
		{
			binding         = BIND_PERSISTENT_MODEL_POOL,
			descriptorType  = .STORAGE_BUFFER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE, .VERTEX, .FRAGMENT},
		},
		{
			binding         = BIND_PERSISTENT_BINDLESS_TEX,
			descriptorType  = .SAMPLED_IMAGE,
			descriptorCount = DESCRIPTOR_BINDLESS_TEXTURES_MAX,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		},
		{
			binding         = BIND_PERSISTENT_BINDLESS_CUBE,
			descriptorType  = .SAMPLED_IMAGE,
			descriptorCount = DESCRIPTOR_BINDLESS_CUBES_MAX,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		},
		{
			binding         = BIND_PERSISTENT_BINDLESS_ATLAS,
			descriptorType  = .SAMPLED_IMAGE,
			descriptorCount = DESCRIPTOR_BINDLESS_ATLASES_MAX,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		},
		{
			// Combined image sampler (bound with the dummy view) so the layout
			// never contains a standalone sampler binding.
			binding         = BIND_PERSISTENT_BINDLESS_SAMP,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = DESCRIPTOR_BINDLESS_SAMPLERS_MAX,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		},
	}
}

@(private)
descriptor_per_pass_bindings :: proc() -> [7]vk.DescriptorSetLayoutBinding {
	return {
		{
			binding         = BIND_PER_PASS_DEPTH_PYRAMID,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		},
		{
			binding         = BIND_PER_PASS_SHADOW_MAP,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		},
		{
			binding         = BIND_PER_PASS_ENV_CUBE,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT},
		},
		{
			binding         = BIND_PER_PASS_IRRADIANCE_CUBE,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT},
		},
		{
			binding         = BIND_PER_PASS_BRDF_LUT,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT},
		},
		{
			binding         = BIND_PER_PASS_SHADOW_DYNAMIC_MAP,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE, .FRAGMENT},
		},
		{
			binding         = BIND_PER_PASS_SUN_CONTACT_SHADOW,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT},
		},
	}
}

// Frame / per-pass are plain; persistent needs UPDATE_AFTER_BIND, PARTIALLY_BOUND,
// and VARIABLE_DESCRIPTOR_COUNT on its last (sampler) binding.
vulkan_descriptor_create_layouts :: proc() -> bool {
	frame_bindings := descriptor_frame_bindings()

	frame_flags := [1]vk.DescriptorBindingFlags {}
	frame_flags_info := vk.DescriptorSetLayoutBindingFlagsCreateInfo {
		sType         = .DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		bindingCount  = u32(len(frame_flags)),
		pBindingFlags = &frame_flags[0],
	}

	frame_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		pNext        = &frame_flags_info,
		flags        = {},
		bindingCount = u32(len(frame_bindings)),
		pBindings    = &frame_bindings[0],
	}
	result := vk.CreateDescriptorSetLayout(
		BF_GPU_STATE.vulkan.device,
		&frame_info,
		nil,
		&VULKAN_DESCRIPTOR_STATE.layouts.frame,
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] CreateDescriptorSetLayout(frame) failed: %v", result)
		return false
	}

	persistent_bindings := descriptor_persistent_bindings()
	// UPDATE_AFTER_BIND on SAMPLED_IMAGE needs the sampled-image feature; without
	// it fall back to PARTIALLY_BOUND only (read-only after population).
	bindless_tex_flags: vk.DescriptorBindingFlags = {.PARTIALLY_BOUND}
	if BF_GPU_STATE.vulkan.descriptor_binding_sampled_image_update_after_bind_available {
		bindless_tex_flags += {.UPDATE_AFTER_BIND}
	}
	persistent_flags := [7]vk.DescriptorBindingFlags {
		{},                                                          // material pool
		{},                                                          // transform pool
		{},                                                          // model pool
		bindless_tex_flags,                                          // bindless tex
		bindless_tex_flags,                                          // bindless cube
		bindless_tex_flags,                                          // bindless atlas
		{.UPDATE_AFTER_BIND, .PARTIALLY_BOUND, .VARIABLE_DESCRIPTOR_COUNT}, // bindless samp (last binding)
	}
	persistent_flags_info := vk.DescriptorSetLayoutBindingFlagsCreateInfo {
		sType         = .DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		bindingCount  = u32(len(persistent_flags)),
		pBindingFlags = &persistent_flags[0],
	}
	persistent_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		pNext        = &persistent_flags_info,
		// UPDATE_AFTER_BIND_POOL is required on the pool; this layout
		// flag lets the pool carry it.
		flags        = {.UPDATE_AFTER_BIND_POOL},
		bindingCount = u32(len(persistent_bindings)),
		pBindings    = &persistent_bindings[0],
	}
	result = vk.CreateDescriptorSetLayout(
		BF_GPU_STATE.vulkan.device,
		&persistent_info,
		nil,
		&VULKAN_DESCRIPTOR_STATE.layouts.persistent,
	)
	if result != .SUCCESS {
		log.errorf(
			"[BF_GPU/Vulkan] CreateDescriptorSetLayout(persistent) failed: %v",
			result,
		)
		vk.DestroyDescriptorSetLayout(
			BF_GPU_STATE.vulkan.device,
			VULKAN_DESCRIPTOR_STATE.layouts.frame,
			nil,
		)
		VULKAN_DESCRIPTOR_STATE.layouts.frame = {}
		return false
	}

	per_pass_bindings := descriptor_per_pass_bindings()
	per_pass_flags := [7]vk.DescriptorBindingFlags {}
	per_pass_flags_info := vk.DescriptorSetLayoutBindingFlagsCreateInfo {
		sType         = .DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		bindingCount  = u32(len(per_pass_flags)),
		pBindingFlags = &per_pass_flags[0],
	}
	per_pass_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		pNext        = &per_pass_flags_info,
		flags        = {},
		bindingCount = u32(len(per_pass_bindings)),
		pBindings    = &per_pass_bindings[0],
	}
	result = vk.CreateDescriptorSetLayout(
		BF_GPU_STATE.vulkan.device,
		&per_pass_info,
		nil,
		&VULKAN_DESCRIPTOR_STATE.layouts.per_pass,
	)
	if result != .SUCCESS {
		log.errorf(
			"[BF_GPU/Vulkan] CreateDescriptorSetLayout(per_pass) failed: %v",
			result,
		)
		vk.DestroyDescriptorSetLayout(
			BF_GPU_STATE.vulkan.device,
			VULKAN_DESCRIPTOR_STATE.layouts.persistent,
			nil,
		)
		vk.DestroyDescriptorSetLayout(
			BF_GPU_STATE.vulkan.device,
			VULKAN_DESCRIPTOR_STATE.layouts.frame,
			nil,
		)
		VULKAN_DESCRIPTOR_STATE.layouts = {}
		return false
	}

	return true
}

vulkan_descriptor_destroy_layouts :: proc() {
	if BF_GPU_STATE.vulkan.device == nil do return
	if VULKAN_DESCRIPTOR_STATE.layouts.frame != {} {
		vk.DestroyDescriptorSetLayout(
			BF_GPU_STATE.vulkan.device,
			VULKAN_DESCRIPTOR_STATE.layouts.frame,
			nil,
		)
	}
	if VULKAN_DESCRIPTOR_STATE.layouts.persistent != {} {
		vk.DestroyDescriptorSetLayout(
			BF_GPU_STATE.vulkan.device,
			VULKAN_DESCRIPTOR_STATE.layouts.persistent,
			nil,
		)
	}
	if VULKAN_DESCRIPTOR_STATE.layouts.per_pass != {} {
		vk.DestroyDescriptorSetLayout(
			BF_GPU_STATE.vulkan.device,
			VULKAN_DESCRIPTOR_STATE.layouts.per_pass,
			nil,
		)
	}
	VULKAN_DESCRIPTOR_STATE.layouts = {}
}

// Every set is drawn from this pool. Bindless counts are sized to the maximum
// array lengths so the persistent set's VARIABLE_DESCRIPTOR_COUNT fits.
vulkan_descriptor_create_pool :: proc() -> bool {
	sizes := [5]vk.DescriptorPoolSize {
		{type = .UNIFORM_BUFFER,        descriptorCount = MAX_FRAMES_IN_FLIGHT},
		{type = .STORAGE_BUFFER,        descriptorCount = MAX_FRAMES_IN_FLIGHT * 3},
		// Per-pass (depth pyramid + shadow + env cubes + BRDF LUT + dynamic shadow)
		// plus the bindless combined-image-sampler array.
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = MAX_FRAMES_IN_FLIGHT * (12 + DESCRIPTOR_BINDLESS_SAMPLERS_MAX)},
		{type = .SAMPLED_IMAGE,         descriptorCount = (DESCRIPTOR_BINDLESS_TEXTURES_MAX + DESCRIPTOR_BINDLESS_CUBES_MAX + DESCRIPTOR_BINDLESS_ATLASES_MAX) * MAX_FRAMES_IN_FLIGHT},
		{type = .STORAGE_IMAGE,         descriptorCount = MAX_FRAMES_IN_FLIGHT},
	}

	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		flags         = {.UPDATE_AFTER_BIND, .FREE_DESCRIPTOR_SET},
		maxSets       = DESCRIPTOR_POOL_MAX_SETS,
		poolSizeCount = u32(len(sizes)),
		pPoolSizes    = &sizes[0],
	}
	result := vk.CreateDescriptorPool(
		BF_GPU_STATE.vulkan.device,
		&pool_info,
		nil,
		&VULKAN_DESCRIPTOR_STATE.pool,
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] CreateDescriptorPool failed: %v", result)
		return false
	}
	return true
}

vulkan_descriptor_destroy_pool :: proc() {
	if BF_GPU_STATE.vulkan.device == nil || VULKAN_DESCRIPTOR_STATE.pool == {} do return
	vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, VULKAN_DESCRIPTOR_STATE.pool, nil)
	VULKAN_DESCRIPTOR_STATE.pool = {}
}


// Allocates (MAX_FRAMES_IN_FLIGHT x 3) sets; the persistent set declares the max
// bindless sampler count as its variable descriptor count.
vulkan_descriptor_allocate_sets :: proc() -> bool {
	persistent_layouts: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSetLayout
	frame_layouts:      [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSetLayout
	per_pass_layouts:   [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSetLayout

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		persistent_layouts[i] = VULKAN_DESCRIPTOR_STATE.layouts.persistent
		frame_layouts[i]      = VULKAN_DESCRIPTOR_STATE.layouts.frame
		per_pass_layouts[i]   = VULKAN_DESCRIPTOR_STATE.layouts.per_pass
	}

	// Variable descriptor count for the persistent set (bindless sampler array).
	samp_counts := [MAX_FRAMES_IN_FLIGHT]u32 {
		DESCRIPTOR_BINDLESS_SAMPLERS_MAX,
		DESCRIPTOR_BINDLESS_SAMPLERS_MAX,
	}
	variable_count_info := vk.DescriptorSetVariableDescriptorCountAllocateInfo {
		sType              = .DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
		descriptorSetCount = MAX_FRAMES_IN_FLIGHT,
		pDescriptorCounts  = &samp_counts[0],
	}

	if !vulkan_allocate_one_set(
		&persistent_layouts[0],
		MAX_FRAMES_IN_FLIGHT,
		&variable_count_info,
		&VULKAN_DESCRIPTOR_STATE.sets.persistent[0],
	) {
		return false
	}
	if !vulkan_allocate_one_set(
		&frame_layouts[0],
		MAX_FRAMES_IN_FLIGHT,
		nil,
		&VULKAN_DESCRIPTOR_STATE.sets.frame[0],
	) {
		vulkan_descriptor_destroy_sets()
		return false
	}
	if !vulkan_allocate_one_set(
		&per_pass_layouts[0],
		MAX_FRAMES_IN_FLIGHT,
		nil,
		&VULKAN_DESCRIPTOR_STATE.sets.per_pass[0],
	) {
		vulkan_descriptor_destroy_sets()
		return false
	}
	if !vulkan_allocate_one_set(
		&per_pass_layouts[0],
		MAX_FRAMES_IN_FLIGHT,
		nil,
		&VULKAN_DESCRIPTOR_STATE.sets.per_pass_compute[0],
	) {
		vulkan_descriptor_destroy_sets()
		return false
	}

	return true
}

// Wraps AllocateDescriptorSets with the optional variable-count pNext.
vulkan_allocate_one_set :: proc(
	layouts: ^vk.DescriptorSetLayout,
	count: u32,
	variable_count_info: ^vk.DescriptorSetVariableDescriptorCountAllocateInfo,
	out: ^vk.DescriptorSet,
) -> bool {
	allocate_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		pNext              = variable_count_info if variable_count_info != nil else nil,
		descriptorPool     = VULKAN_DESCRIPTOR_STATE.pool,
		descriptorSetCount = count,
		pSetLayouts        = layouts,
	}
	result := vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &allocate_info, out)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] AllocateDescriptorSets failed: %v", result)
		return false
	}
	return true
}

vulkan_descriptor_destroy_sets :: proc() {
	// Pool has FREE_DESCRIPTOR_SET, so sets are freed implicitly on pool destroy.
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		VULKAN_DESCRIPTOR_STATE.sets.frame[i]            = {}
		VULKAN_DESCRIPTOR_STATE.sets.persistent[i]       = {}
		VULKAN_DESCRIPTOR_STATE.sets.per_pass[i]         = {}
		VULKAN_DESCRIPTOR_STATE.sets.per_pass_compute[i] = {}
	}
}


// Returns the bindless index for `handle`, allocating a slot on first use and
// writing the descriptor into every per-frame persistent set.
vulkan_descriptor_bind_texture :: proc(
	handle: Gpu_Image_Handle,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) -> u32 {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return INVALID_DESCRIPTOR_INDEX
	if handle == GPU_IMAGE_INVALID || view == {} {
		// Warn (not error) so tests can exercise the rejection path.
		log.warn("[BF_GPU/Vulkan] bind_texture: invalid handle or view")
		return INVALID_DESCRIPTOR_INDEX
	}

	index, exists := VULKAN_DESCRIPTOR_STATE.texture_to_index[handle]
	if !exists {
		index = vulkan_descriptor_acquire_texture_slot(handle)
		if index == INVALID_DESCRIPTOR_INDEX do return INVALID_DESCRIPTOR_INDEX
		VULKAN_DESCRIPTOR_STATE.texture_to_index[handle] = index
	}

	vulkan_descriptor_write_texture_all_frames(index, view, layout)
	return index
}

vulkan_descriptor_unbind_texture :: proc(handle: Gpu_Image_Handle) -> bool {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return false
	index, exists := VULKAN_DESCRIPTOR_STATE.texture_to_index[handle]
	if !exists do return false

	// Reset the slot to a null descriptor; recycle the index.
	vulkan_descriptor_write_texture_all_frames(index, {}, .UNDEFINED)
	delete_key(&VULKAN_DESCRIPTOR_STATE.texture_to_index, handle)
	append(&VULKAN_DESCRIPTOR_STATE.free_texture_slots, index)
	return true
}

// Moves a bindless slot from `old_handle` to `new_handle` so recreated render
// targets keep stable shader-side indices. Falls back to a fresh bind if unregistered.
vulkan_descriptor_rebind_texture :: proc(
	old_handle, new_handle: Gpu_Image_Handle,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) -> u32 {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return INVALID_DESCRIPTOR_INDEX
	if new_handle == GPU_IMAGE_INVALID || view == {} do return INVALID_DESCRIPTOR_INDEX

	index, exists := VULKAN_DESCRIPTOR_STATE.texture_to_index[old_handle]
	if !exists do return vulkan_descriptor_bind_texture(new_handle, view, layout)

	delete_key(&VULKAN_DESCRIPTOR_STATE.texture_to_index, old_handle)
	VULKAN_DESCRIPTOR_STATE.texture_to_index[new_handle] = index
	if int(index) < len(VULKAN_DESCRIPTOR_STATE.index_to_texture) {
		VULKAN_DESCRIPTOR_STATE.index_to_texture[index] = new_handle
	}
	vulkan_descriptor_write_texture_all_frames(index, view, layout)
	return index
}

vulkan_descriptor_bindless_index :: proc(handle: Gpu_Image_Handle) -> u32 {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return INVALID_DESCRIPTOR_INDEX
	if index, ok := VULKAN_DESCRIPTOR_STATE.texture_to_index[handle]; ok {
		return index
	}
	return INVALID_DESCRIPTOR_INDEX
}

vulkan_descriptor_bind_sampler :: proc(
	handle: Gpu_Sampler_Handle,
	sampler: vk.Sampler,
) -> u32 {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return INVALID_DESCRIPTOR_INDEX
	if handle == GPU_SAMPLER_INVALID || sampler == {} {
		log.warn("[BF_GPU/Vulkan] bind_sampler: invalid handle or sampler")
		return INVALID_DESCRIPTOR_INDEX
	}

	index, exists := VULKAN_DESCRIPTOR_STATE.sampler_to_index[handle]
	if !exists {
		index = vulkan_descriptor_acquire_sampler_slot(handle)
		if index == INVALID_DESCRIPTOR_INDEX do return INVALID_DESCRIPTOR_INDEX
		VULKAN_DESCRIPTOR_STATE.sampler_to_index[handle] = index
	}

	vulkan_descriptor_write_sampler_all_frames(index, sampler)
	return index
}

vulkan_descriptor_unbind_sampler :: proc(handle: Gpu_Sampler_Handle) -> bool {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return false
	index, exists := VULKAN_DESCRIPTOR_STATE.sampler_to_index[handle]
	if !exists do return false
	// Must NOT write a null sampler: SAMPLER bindings require a valid VkSampler
	// (VUID-VkWriteDescriptorSet-descriptorType-00325; igvk64 faults otherwise).
	// PARTIALLY_BOUND keeps the stale descriptor legal; callers only unbind at teardown.
	delete_key(&VULKAN_DESCRIPTOR_STATE.sampler_to_index, handle)
	append(&VULKAN_DESCRIPTOR_STATE.free_sampler_slots, index)
	return true
}

vulkan_descriptor_bindless_sampler_index :: proc(handle: Gpu_Sampler_Handle) -> u32 {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return INVALID_DESCRIPTOR_INDEX
	if index, ok := VULKAN_DESCRIPTOR_STATE.sampler_to_index[handle]; ok {
		return index
	}
	return INVALID_DESCRIPTOR_INDEX
}

// Cube-map counterpart of vulkan_descriptor_bind_texture, using the cube array.
vulkan_descriptor_bind_cube_texture :: proc(
	handle: Gpu_Image_Handle,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) -> u32 {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return INVALID_DESCRIPTOR_INDEX
	if handle == GPU_IMAGE_INVALID || view == {} {
		log.warn("[BF_GPU/Vulkan] bind_cube_texture: invalid handle or view")
		return INVALID_DESCRIPTOR_INDEX
	}

	index, exists := VULKAN_DESCRIPTOR_STATE.cube_to_index[handle]
	if !exists {
		index = vulkan_descriptor_acquire_cube_slot(handle)
		if index == INVALID_DESCRIPTOR_INDEX do return INVALID_DESCRIPTOR_INDEX
		VULKAN_DESCRIPTOR_STATE.cube_to_index[handle] = index
	}

	vulkan_descriptor_write_cube_all_frames(index, view, layout)
	return index
}

vulkan_descriptor_unbind_cube_texture :: proc(handle: Gpu_Image_Handle) -> bool {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return false
	index, exists := VULKAN_DESCRIPTOR_STATE.cube_to_index[handle]
	if !exists do return false
	vulkan_descriptor_write_cube_all_frames(index, {}, .UNDEFINED)
	delete_key(&VULKAN_DESCRIPTOR_STATE.cube_to_index, handle)
	append(&VULKAN_DESCRIPTOR_STATE.free_cube_slots, index)
	return true
}

vulkan_descriptor_acquire_cube_slot :: proc(handle: Gpu_Image_Handle) -> u32 {
	if len(VULKAN_DESCRIPTOR_STATE.free_cube_slots) > 0 {
		slot := pop(&VULKAN_DESCRIPTOR_STATE.free_cube_slots)
		if int(slot) < len(VULKAN_DESCRIPTOR_STATE.index_to_cube) {
			VULKAN_DESCRIPTOR_STATE.index_to_cube[slot] = handle
		}
		return slot
	}
	if len(VULKAN_DESCRIPTOR_STATE.index_to_cube) >= DESCRIPTOR_BINDLESS_CUBES_MAX {
		log.warnf(
			"[BF_GPU/Vulkan] bindless cube array exhausted (max %d)",
			DESCRIPTOR_BINDLESS_CUBES_MAX,
		)
		return INVALID_DESCRIPTOR_INDEX
	}
	append(&VULKAN_DESCRIPTOR_STATE.index_to_cube, handle)
	return u32(len(VULKAN_DESCRIPTOR_STATE.index_to_cube) - 1)
}

INVALID_DESCRIPTOR_INDEX :: u32(0xFFFFFFFF)

// Texture2DArray atlas counterparts: each atlas binds one array view and exposes
// one slot; material texture words carry (atlas slot, layer).
vulkan_descriptor_bind_texture_atlas :: proc(
	handle: Gpu_Image_Handle,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) -> u32 {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return INVALID_DESCRIPTOR_INDEX
	if handle == GPU_IMAGE_INVALID || view == {} {
		log.warn("[BF_GPU/Vulkan] bind_texture_atlas: invalid handle or view")
		return INVALID_DESCRIPTOR_INDEX
	}

	index, exists := VULKAN_DESCRIPTOR_STATE.atlas_to_index[handle]
	if !exists {
		index = vulkan_descriptor_acquire_atlas_slot(handle)
		if index == INVALID_DESCRIPTOR_INDEX do return INVALID_DESCRIPTOR_INDEX
		VULKAN_DESCRIPTOR_STATE.atlas_to_index[handle] = index
	}

	vulkan_descriptor_write_texture_atlas_all_frames(index, view, layout)
	return index
}

vulkan_descriptor_unbind_texture_atlas :: proc(handle: Gpu_Image_Handle) -> bool {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return false
	index, exists := VULKAN_DESCRIPTOR_STATE.atlas_to_index[handle]
	if !exists do return false
	vulkan_descriptor_write_texture_atlas_all_frames(index, {}, .UNDEFINED)
	delete_key(&VULKAN_DESCRIPTOR_STATE.atlas_to_index, handle)
	append(&VULKAN_DESCRIPTOR_STATE.free_atlas_slots, index)
	return true
}

vulkan_descriptor_acquire_atlas_slot :: proc(handle: Gpu_Image_Handle) -> u32 {
	if len(VULKAN_DESCRIPTOR_STATE.free_atlas_slots) > 0 {
		slot := pop(&VULKAN_DESCRIPTOR_STATE.free_atlas_slots)
		if int(slot) < len(VULKAN_DESCRIPTOR_STATE.index_to_atlas) {
			VULKAN_DESCRIPTOR_STATE.index_to_atlas[slot] = handle
		}
		return slot
	}
	if len(VULKAN_DESCRIPTOR_STATE.index_to_atlas) >= DESCRIPTOR_BINDLESS_ATLASES_MAX {
		log.warnf(
			"[BF_GPU/Vulkan] bindless atlas array exhausted (max %d)",
			DESCRIPTOR_BINDLESS_ATLASES_MAX,
		)
		return INVALID_DESCRIPTOR_INDEX
	}
	append(&VULKAN_DESCRIPTOR_STATE.index_to_atlas, handle)
	return u32(len(VULKAN_DESCRIPTOR_STATE.index_to_atlas) - 1)
}

// Returns a fresh bindless slot, preferring the recycle list.
vulkan_descriptor_acquire_texture_slot :: proc(handle: Gpu_Image_Handle) -> u32 {
	if len(VULKAN_DESCRIPTOR_STATE.free_texture_slots) > 0 {
		// Pop the last free slot; the reverse map entry is overwritten below.
		slot := pop(&VULKAN_DESCRIPTOR_STATE.free_texture_slots)
		if int(slot) < len(VULKAN_DESCRIPTOR_STATE.index_to_texture) {
			VULKAN_DESCRIPTOR_STATE.index_to_texture[slot] = handle
		}
		return slot
	}
	// Append a fresh slot, verifying capacity.
	if len(VULKAN_DESCRIPTOR_STATE.index_to_texture) >= DESCRIPTOR_BINDLESS_TEXTURES_MAX {
		log.warnf(
			"[BF_GPU/Vulkan] bindless texture array exhausted (max %d)",
			DESCRIPTOR_BINDLESS_TEXTURES_MAX,
		)
		return INVALID_DESCRIPTOR_INDEX
	}
	append(&VULKAN_DESCRIPTOR_STATE.index_to_texture, handle)
	return u32(len(VULKAN_DESCRIPTOR_STATE.index_to_texture) - 1)
}

vulkan_descriptor_acquire_sampler_slot :: proc(handle: Gpu_Sampler_Handle) -> u32 {
	if len(VULKAN_DESCRIPTOR_STATE.free_sampler_slots) > 0 {
		slot := pop(&VULKAN_DESCRIPTOR_STATE.free_sampler_slots)
		if int(slot) < len(VULKAN_DESCRIPTOR_STATE.index_to_sampler) {
			VULKAN_DESCRIPTOR_STATE.index_to_sampler[slot] = handle
		}
		return slot
	}
	if len(VULKAN_DESCRIPTOR_STATE.index_to_sampler) >= DESCRIPTOR_BINDLESS_SAMPLERS_MAX {
		log.warnf(
			"[BF_GPU/Vulkan] bindless sampler array exhausted (max %d)",
			DESCRIPTOR_BINDLESS_SAMPLERS_MAX,
		)
		return INVALID_DESCRIPTOR_INDEX
	}
	append(&VULKAN_DESCRIPTOR_STATE.index_to_sampler, handle)
	return u32(len(VULKAN_DESCRIPTOR_STATE.index_to_sampler) - 1)
}

// Writes one descriptor into the named bindless binding of every per-frame set.
@(private)
vulkan_descriptor_write_bindless_all_frames :: proc(
	binding: u32,
	type: vk.DescriptorType,
	index: u32,
	info: vk.DescriptorImageInfo,
) {
	writes: [MAX_FRAMES_IN_FLIGHT]vk.WriteDescriptorSet
	infos: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorImageInfo
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		infos[i] = info
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.persistent[i],
			dstBinding      = binding,
			dstArrayElement = index,
			descriptorCount = 1,
			descriptorType  = type,
			pImageInfo      = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, MAX_FRAMES_IN_FLIGHT, &writes[0], 0, nil)
}

// A zero view writes a null descriptor (legal under PARTIALLY_BOUND).
vulkan_descriptor_write_texture_all_frames :: proc(
	index: u32,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) {
	if BF_GPU_STATE.vulkan.device == nil do return
	if _DESCRIPTOR_BACKEND == .Buffer {
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			vulkan_descriptor_buffer_write_sampled_image(
				DB_SET_PERSISTENT, i, BIND_PERSISTENT_BINDLESS_TEX, index, view, layout,
			)
		}
		return
	}
	vulkan_descriptor_write_bindless_all_frames(
		BIND_PERSISTENT_BINDLESS_TEX,
		.SAMPLED_IMAGE,
		index,
		vk.DescriptorImageInfo{imageView = view, imageLayout = layout},
	)
}

vulkan_descriptor_write_cube_all_frames :: proc(
	index: u32,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) {
	if BF_GPU_STATE.vulkan.device == nil do return
	if _DESCRIPTOR_BACKEND == .Buffer {
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			vulkan_descriptor_buffer_write_sampled_image(
				DB_SET_PERSISTENT, i, BIND_PERSISTENT_BINDLESS_CUBE, index, view, layout,
			)
		}
		return
	}
	vulkan_descriptor_write_bindless_all_frames(
		BIND_PERSISTENT_BINDLESS_CUBE,
		.SAMPLED_IMAGE,
		index,
		vk.DescriptorImageInfo{imageView = view, imageLayout = layout},
	)
}

vulkan_descriptor_write_texture_atlas_all_frames :: proc(
	index: u32,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) {
	if BF_GPU_STATE.vulkan.device == nil do return
	if _DESCRIPTOR_BACKEND == .Buffer {
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			vulkan_descriptor_buffer_write_sampled_image(
				DB_SET_PERSISTENT, i, BIND_PERSISTENT_BINDLESS_ATLAS, index, view, layout,
			)
		}
		return
	}
	vulkan_descriptor_write_bindless_all_frames(
		BIND_PERSISTENT_BINDLESS_ATLAS,
		.SAMPLED_IMAGE,
		index,
		vk.DescriptorImageInfo{imageView = view, imageLayout = layout},
	)
}

vulkan_descriptor_write_sampler_all_frames :: proc(index: u32, sampler: vk.Sampler) {
	if BF_GPU_STATE.vulkan.device == nil do return
	if _DESCRIPTOR_BACKEND == .Buffer {
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			vulkan_descriptor_buffer_write_sampler(
				DB_SET_PERSISTENT, i, BIND_PERSISTENT_BINDLESS_SAMP, index, sampler,
			)
		}
		return
	}
	vulkan_descriptor_write_bindless_all_frames(
		BIND_PERSISTENT_BINDLESS_SAMP,
		.COMBINED_IMAGE_SAMPLER,
		index,
		vk.DescriptorImageInfo{
			sampler     = sampler,
			imageView   = VULKAN_DESCRIPTOR_DUMMY_VIEW,
			imageLayout = .SHADER_READ_ONLY_OPTIMAL,
		},
	)
}

// Writes null image descriptors for every allocated slot so views can be destroyed.
// Sampler slots are skipped: null VkSampler is invalid and the sets go away right after.
vulkan_descriptor_reset_persistent_sets :: proc() {
	if BF_GPU_STATE.vulkan.device == nil || VULKAN_DESCRIPTOR_STATE.pool == {} do return

	for _, index in VULKAN_DESCRIPTOR_STATE.texture_to_index {
		vulkan_descriptor_write_texture_all_frames(index, {}, .UNDEFINED)
	}
	for _, index in VULKAN_DESCRIPTOR_STATE.cube_to_index {
		vulkan_descriptor_write_cube_all_frames(index, {}, .UNDEFINED)
	}
	for _, index in VULKAN_DESCRIPTOR_STATE.atlas_to_index {
		vulkan_descriptor_write_texture_atlas_all_frames(index, {}, .UNDEFINED)
	}
}


// Writes a STORAGE_BUFFER descriptor into every per-frame persistent set.
vulkan_descriptor_update_persistent_buffer :: proc(
	binding: u32,
	buffer: vk.Buffer,
	offset: vk.DeviceSize,
	range: vk.DeviceSize,
) {
	if !VULKAN_DESCRIPTOR_STATE.initialized || buffer == {} {
		log.warn("[BF_GPU/Vulkan] update_persistent_buffer: backend not ready or null buffer")
		return
	}
	if _DESCRIPTOR_BACKEND == .Buffer {
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			vulkan_descriptor_buffer_write_buffer(
				DB_SET_PERSISTENT, i, binding, .STORAGE_BUFFER, buffer, offset, range,
			)
		}
		return
	}

	writes: [MAX_FRAMES_IN_FLIGHT]vk.WriteDescriptorSet
	infos:  [MAX_FRAMES_IN_FLIGHT]vk.DescriptorBufferInfo

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		infos[i] = vk.DescriptorBufferInfo {
			buffer = buffer,
			offset = offset,
			range  = range,
		}
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.persistent[i],
			dstBinding      = binding,
			dstArrayElement = 0,
			descriptorCount = 1,
			descriptorType  = .STORAGE_BUFFER,
			pBufferInfo     = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, MAX_FRAMES_IN_FLIGHT, &writes[0], 0, nil)
}

// Writes the frame UBO descriptor into the named per-frame set. The buffer must
// stay valid until the GPU finishes that frame's submission.
vulkan_descriptor_update_frame_ubo :: proc(
	frame_index: int,
	buffer: vk.Buffer,
	offset: vk.DeviceSize,
	range: vk.DeviceSize,
) {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return
	if frame_index < 0 || frame_index >= MAX_FRAMES_IN_FLIGHT {
		log.errorf("[BF_GPU/Vulkan] update_frame_ubo: invalid frame_index %d", frame_index)
		return
	}
	if buffer == {} {
		log.warn("[BF_GPU/Vulkan] update_frame_ubo: null buffer; skipping write")
		return
	}
	if _DESCRIPTOR_BACKEND == .Buffer {
		vulkan_descriptor_buffer_write_buffer(
			DB_SET_FRAME, frame_index, BIND_FRAME_GLOBAL_CONTEXT, .UNIFORM_BUFFER, buffer, offset, range,
		)
		return
	}

	info := vk.DescriptorBufferInfo {
		buffer = buffer,
		offset = offset,
		range  = range,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = VULKAN_DESCRIPTOR_STATE.sets.frame[frame_index],
		dstBinding      = BIND_FRAME_GLOBAL_CONTEXT,
		dstArrayElement = 0,
		descriptorCount = 1,
		descriptorType  = .UNIFORM_BUFFER,
		pBufferInfo     = &info,
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, 1, &write, 0, nil)
}


// Writes the combined sampler + depth-pyramid descriptor for set 2.
vulkan_descriptor_update_per_pass_depth_pyramid :: proc(
	frame_index: int,
	view: vk.ImageView,
	layout: vk.ImageLayout,
	sampler: vk.Sampler,
) {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return
	if frame_index < 0 || frame_index >= MAX_FRAMES_IN_FLIGHT {
		log.errorf(
			"[BF_GPU/Vulkan] update_per_pass_depth_pyramid: invalid frame_index %d",
			frame_index,
		)
		return
	}
	if view == {} {
		log.warn("[BF_GPU/Vulkan] update_per_pass_depth_pyramid: null image view")
		return
	}
	if _DESCRIPTOR_BACKEND == .Buffer {
		vulkan_descriptor_buffer_write_combined_image(
			DB_SET_PER_PASS, frame_index, BIND_PER_PASS_DEPTH_PYRAMID, view, layout, sampler,
		)
		return
	}

	info := vk.DescriptorImageInfo {
		sampler     = sampler,
		imageView   = view,
		imageLayout = layout,
	}
	writes := [2]vk.WriteDescriptorSet {
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
			dstBinding      = BIND_PER_PASS_DEPTH_PYRAMID,
			dstArrayElement = 0,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &info,
		},
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass_compute[frame_index],
			dstBinding      = BIND_PER_PASS_DEPTH_PYRAMID,
			dstArrayElement = 0,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &info,
		},
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(len(writes)), &writes[0], 0, nil)
}

// Writes the fixed scene resources (shadow map, environment cube, irradiance
// cube). Static combined samplers, not bindless: a runtime array costs an order
// of magnitude more per sampled fragment.
vulkan_descriptor_update_per_pass_scene :: proc(
	frame_index: int,
	shadow_view: vk.ImageView,
	shadow_sampler: vk.Sampler,
	shadow_dynamic_view: vk.ImageView,
	shadow_dynamic_sampler: vk.Sampler,
	env_view: vk.ImageView,
	env_sampler: vk.Sampler,
	irradiance_view: vk.ImageView,
	irradiance_sampler: vk.Sampler,
	brdf_view: vk.ImageView,
	brdf_sampler: vk.Sampler,
	sun_contact_view: vk.ImageView,
	sun_contact_sampler: vk.Sampler,
) {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return
	if frame_index < 0 || frame_index >= MAX_FRAMES_IN_FLIGHT {
		log.errorf("[BF_GPU/Vulkan] update_per_pass_scene: invalid frame_index %d", frame_index)
		return
	}
	if shadow_view == {} || env_view == {} || irradiance_view == {} || brdf_view == {} do return
	dyn_view := shadow_dynamic_view
	dyn_sampler := shadow_dynamic_sampler
	if dyn_view == {} {
		dyn_view = shadow_view
		dyn_sampler = shadow_sampler
	}
	contact_view := sun_contact_view
	contact_sampler := sun_contact_sampler
	if contact_view == {} {
		contact_view = env_view
		contact_sampler = env_sampler
	}
	if _DESCRIPTOR_BACKEND == .Buffer {
		vulkan_descriptor_buffer_write_combined_image(DB_SET_PER_PASS, frame_index, BIND_PER_PASS_SHADOW_MAP, shadow_view, .SHADER_READ_ONLY_OPTIMAL, shadow_sampler)
		vulkan_descriptor_buffer_write_combined_image(DB_SET_PER_PASS, frame_index, BIND_PER_PASS_SHADOW_DYNAMIC_MAP, dyn_view, .SHADER_READ_ONLY_OPTIMAL, dyn_sampler)
		vulkan_descriptor_buffer_write_combined_image(DB_SET_PER_PASS, frame_index, BIND_PER_PASS_ENV_CUBE, env_view, .SHADER_READ_ONLY_OPTIMAL, env_sampler)
		vulkan_descriptor_buffer_write_combined_image(DB_SET_PER_PASS, frame_index, BIND_PER_PASS_IRRADIANCE_CUBE, irradiance_view, .SHADER_READ_ONLY_OPTIMAL, irradiance_sampler)
		vulkan_descriptor_buffer_write_combined_image(DB_SET_PER_PASS, frame_index, BIND_PER_PASS_BRDF_LUT, brdf_view, .SHADER_READ_ONLY_OPTIMAL, brdf_sampler)
		vulkan_descriptor_buffer_write_combined_image(DB_SET_PER_PASS, frame_index, BIND_PER_PASS_SUN_CONTACT_SHADOW, contact_view, .SHADER_READ_ONLY_OPTIMAL, contact_sampler)
		return
	}

	infos := [6]vk.DescriptorImageInfo {
		{sampler = shadow_sampler, imageView = shadow_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = dyn_sampler, imageView = dyn_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = env_sampler, imageView = env_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = irradiance_sampler, imageView = irradiance_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = brdf_sampler, imageView = brdf_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = contact_sampler, imageView = contact_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
	}
	writes := [6]vk.WriteDescriptorSet {
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
			dstBinding      = BIND_PER_PASS_SHADOW_MAP,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[0],
		},
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
			dstBinding      = BIND_PER_PASS_SHADOW_DYNAMIC_MAP,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[1],
		},
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
			dstBinding      = BIND_PER_PASS_ENV_CUBE,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[2],
		},
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
			dstBinding      = BIND_PER_PASS_IRRADIANCE_CUBE,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[3],
		},
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
			dstBinding      = BIND_PER_PASS_BRDF_LUT,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[4],
		},
		{
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
			dstBinding      = BIND_PER_PASS_SUN_CONTACT_SHADOW,
			descriptorCount = 1,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			pImageInfo      = &infos[5],
		},
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(len(writes)), &writes[0], 0, nil)
}

// Writes a single sampled image descriptor into the per-pass set.
vulkan_descriptor_update_per_pass_sampled_image :: proc(
	frame_index: int,
	binding: u32,
	view: vk.ImageView,
	layout: vk.ImageLayout,
) {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return
	if frame_index < 0 || frame_index >= MAX_FRAMES_IN_FLIGHT {
		log.errorf(
			"[BF_GPU/Vulkan] update_per_pass_sampled_image: invalid frame_index %d",
			frame_index,
		)
		return
	}
	if _DESCRIPTOR_BACKEND == .Buffer {
		vulkan_descriptor_buffer_write_sampled_image(
			DB_SET_PER_PASS, frame_index, binding, 0, view, layout,
		)
		return
	}
	info := vk.DescriptorImageInfo {
		sampler     = {},
		imageView   = view,
		imageLayout = layout,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index],
		dstBinding      = binding,
		dstArrayElement = 0,
		descriptorCount = 1,
		descriptorType  = .SAMPLED_IMAGE,
		pImageInfo      = &info,
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, 1, &write, 0, nil)
}


// Binds the frame / persistent / per-pass sets starting at first_set
// (first_set=2 binds only set 2).
vulkan_descriptor_bind_sets :: proc(
	cmd: vk.CommandBuffer,
	bind_point: vk.PipelineBindPoint,
	pipeline_layout: vk.PipelineLayout,
	first_set: u32,
	count: u32,
	frame_index: int,
	compute_safe: bool = false,
) {
	if !VULKAN_DESCRIPTOR_STATE.initialized do return
	if frame_index < 0 || frame_index >= MAX_FRAMES_IN_FLIGHT do return

	if _DESCRIPTOR_BACKEND == .Buffer {
		vulkan_descriptor_buffer_bind_sets(cmd, bind_point, pipeline_layout, first_set, count, frame_index)
		return
	}

	sets: [3]vk.DescriptorSet
	sets_count: u32 = 0
	if first_set <= u32(DESCRIPTOR_SET_FRAME) && sets_count < count {
		sets[sets_count] = VULKAN_DESCRIPTOR_STATE.sets.frame[frame_index]
		sets_count += 1
	}
	if first_set <= u32(DESCRIPTOR_SET_PERSISTENT) && sets_count < count {
		sets[sets_count] = VULKAN_DESCRIPTOR_STATE.sets.persistent[frame_index]
		sets_count += 1
	}
	if first_set <= u32(DESCRIPTOR_SET_PER_PASS) && sets_count < count {
		sets[sets_count] = compute_safe ? VULKAN_DESCRIPTOR_STATE.sets.per_pass_compute[frame_index] : VULKAN_DESCRIPTOR_STATE.sets.per_pass[frame_index]
		sets_count += 1
	}
	if sets_count == 0 do return

	vulkan_descriptor_bind_classic_sets(
		cmd,
		bind_point,
		pipeline_layout,
		first_set,
		sets_count,
		&sets[0],
	)
}
