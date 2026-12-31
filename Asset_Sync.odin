// BF_GPU/Asset_Sync.odin
//
// Asset_ID -> cooked asset -> GPU resource synchronization. Core owns
// Asset_ID / Asset_Ref, BF_GPU owns GPU_*_ID; this file bridges them.
//
// gpu_asset_sync_* is idempotent per Asset_ID: a re-sync replaces the GPU
// payload in place and keeps the id stable, deferring the previous handles
// into Asset_Sync_Pending until their GPU completion tag is reached.
// gpu_asset_unregister_* drops the mapping and defers the handles.
// gpu_asset_sync_tick retires entries whose tag is <= the completed timeline.

package BF_GPU

import "core:fmt"
import "core:log"
import mth "../../Core/BF_Math"

// Cooked_Mesh_Asset is the GPU-uploadable slice of a cooked mesh (.bmesh).
// Bounds are world-space; the culling shaders use them.
Cooked_Mesh_Asset :: struct {
	vertex_data:   []u8,
	index_data:    []u8,
	vertex_count:  u32,
	index_count:   u32,
	vertex_stride: u32, // == sizeof(Gpu_Vertex_Position) + sizeof(Gpu_Vertex_Attributes)
	index_stride:  u32, // 2 (u16 indices) or 4 (u32 indices)
	bounds:        mth.AABB,
	flags:         u32, // free for the asset pipeline; renderer ignores
}

// Cooked_Texture_Asset is the GPU-uploadable slice of a cooked texture. The
// mip chain is tightly packed (mip 0 first). `async_load` is the streamer
// hint: false blocks before the next frame, true may queue on the async path.
Cooked_Texture_Asset :: struct {
	width:      u32,
	height:     u32,
	mip_count:  u32,
	format:     Image_Format,
	data:       []u8,
	sampler:    Sampler_Description,
	usage:      Image_Usage,
	async_load: bool,
	virtual_texture: bool,
	// sparse asks the backend for a sparse-resident image with all pages bound;
	// an unsupported backend or failure falls back to a normal image.
	sparse: bool,
}

// Cooked_Material_Asset is the GPU-uploadable slice of a cooked material.
// Texture Asset_Refs resolve through the store; an unresolved ref registers
// GPU_TEXTURE_INVALID and the bindless update path keeps retrying.
Cooked_Material_Asset :: struct {
	base_colour:        mth.Vec4,
	emissive_colour:    mth.Vec3,
	emissive_intensity: f32,
	metalness:          f32,
	roughness:          f32,
	ao_strength:        f32,
	// Linear thin-surface transmission tint; zero disables subsurface scattering.
	subsurface_colour:  mth.Vec3,
	double_sided:       bool,
	transparent:        bool,
	alpha_tested:       bool,
	alpha_to_coverage:  bool,
	base_colour_texture: Asset_Ref,
	normal_texture:      Asset_Ref,
	orm_texture:         Asset_Ref,
	metallic_texture:    Asset_Ref,
	roughness_texture:   Asset_Ref,
	occlusion_texture:   Asset_Ref,
	emissive_texture:    Asset_Ref,
	custom_texture_0: Asset_Ref,
	async_load:          bool,
}

// Cooked_Model_Asset is the GPU-uploadable slice of a cooked model. Mesh /
// material refs resolve through the store; missing references produce a
// partial model and the instance is flagged .Pending_Asset until they land.
Cooked_Model_Asset :: struct {
	meshes:    []Asset_Ref,
	materials: []Asset_Ref,
	bounds:    mth.AABB,
	flags:     u32, // free for the asset pipeline
}

// ---------------------------------------------------------------------------
// Renderer-side pending destruction list.
// ---------------------------------------------------------------------------
//
// Bridges the renderer payload (handles + tags) to the backend's
// deferred-destruction queue; the renderer never owns a VkBuffer / VkImage.

@(private)
Pending_Destruction_Buffer :: struct {
	handle: Gpu_Buffer_Handle,
	tag:    u64,
}

@(private)
Pending_Destruction_Image :: struct {
	handle: Gpu_Image_Handle,
	tag:    u64,
}

@(private)
Pending_Destruction_Sampler :: struct {
	handle: Gpu_Sampler_Handle,
	tag:    u64,
}

Asset_Sync_Pending :: struct {
	buffers:  [dynamic]Pending_Destruction_Buffer,
	images:   [dynamic]Pending_Destruction_Image,
	samplers: [dynamic]Pending_Destruction_Sampler,
}

asset_sync_pending_init :: proc(p: ^Asset_Sync_Pending, allocator := context.allocator) {
	if p == nil do return
	p.buffers  = make([dynamic]Pending_Destruction_Buffer, 0, 16, allocator)
	p.images   = make([dynamic]Pending_Destruction_Image, 0, 16, allocator)
	p.samplers = make([dynamic]Pending_Destruction_Sampler, 0, 16, allocator)
}

asset_sync_pending_destroy :: proc(p: ^Asset_Sync_Pending) {
	if p == nil do return
	delete(p.buffers)
	delete(p.images)
	delete(p.samplers)
	p^ = {}
}

@(private)
asset_sync_pending_buffer :: proc(p: ^Asset_Sync_Pending, handle: Gpu_Buffer_Handle, tag: u64) {
	if p == nil || handle == Gpu_Buffer_Handle(0) do return
	append(&p.buffers, Pending_Destruction_Buffer{handle = handle, tag = tag})
}

@(private)
asset_sync_pending_image :: proc(p: ^Asset_Sync_Pending, handle: Gpu_Image_Handle, tag: u64) {
	if p == nil || handle == Gpu_Image_Handle(0) do return
	append(&p.images, Pending_Destruction_Image{handle = handle, tag = tag})
}

@(private)
asset_sync_pending_sampler :: proc(p: ^Asset_Sync_Pending, handle: Gpu_Sampler_Handle, tag: u64) {
	if p == nil || handle == Gpu_Sampler_Handle(0) do return
	append(&p.samplers, Pending_Destruction_Sampler{handle = handle, tag = tag})
}

// hands every entry whose tag is <= up_to to the backend queue and keeps the
// rest. Returns the number of entries handed off.
asset_sync_pending_flush :: proc(
	p: ^Asset_Sync_Pending,
	backend: ^GPU_Backend,
	up_to: u64,
) -> int {
	if p == nil do return 0
	handoff := 0

	if backend != nil {
		// Buffers
		if len(p.buffers) > 0 {
			keep: [dynamic]Pending_Destruction_Buffer
			defer delete(keep)
			for entry in p.buffers {
				if entry.tag <= up_to && backend.destroy_buffer != nil {
					backend.destroy_buffer(entry.handle)
					handoff += 1
				} else {
					append(&keep, entry)
				}
			}
			clear(&p.buffers)
			for entry in keep do append(&p.buffers, entry)
		}
		// Images
		if len(p.images) > 0 {
			keep: [dynamic]Pending_Destruction_Image
			defer delete(keep)
			for entry in p.images {
				if entry.tag <= up_to && backend.destroy_image != nil {
					backend.destroy_image(entry.handle)
					handoff += 1
				} else {
					append(&keep, entry)
				}
			}
			clear(&p.images)
			for entry in keep do append(&p.images, entry)
		}
		// Samplers
		if len(p.samplers) > 0 {
			keep: [dynamic]Pending_Destruction_Sampler
			defer delete(keep)
			for entry in p.samplers {
				if entry.tag <= up_to && backend.destroy_sampler != nil {
					backend.destroy_sampler(entry.handle)
					handoff += 1
				} else {
					append(&keep, entry)
				}
			}
			clear(&p.samplers)
			for entry in keep do append(&p.samplers, entry)
		}
	}

	if backend != nil && backend.flush_deferred_destructions != nil {
		backend.flush_deferred_destructions(up_to)
	}
	return handoff
}

// gpu_asset_sync_tick flushes every renderer-pending destruction whose tag has
// been reached. Safe when the list is empty or the backend is nil.
gpu_asset_sync_tick :: proc(
	p: ^Asset_Sync_Pending,
	backend: ^GPU_Backend,
	up_to: u64,
) -> int {
	return asset_sync_pending_flush(p, backend, up_to)
}

// ---------------------------------------------------------------------------
// Sync helpers.
// ---------------------------------------------------------------------------

// Defers the previously registered mesh buffers, if any, so the GPU can finish
// reading them before VMA releases the memory.
@(private)
defer_prev_mesh_buffers :: proc(
	store: ^GPU_Resource_Store,
	asset: Asset_ID,
	current_completion: u64,
	pending: ^Asset_Sync_Pending,
) {
	if pending == nil do return
	if existing, ok := store.mesh_by_asset[asset]; ok && u32(existing) < u32(len(store.meshes)) {
		prev := store.meshes[u32(existing)]
		if prev.vertex_buffer != 0 do asset_sync_pending_buffer(pending, Gpu_Buffer_Handle(prev.vertex_buffer), current_completion)
		if prev.index_buffer != 0 do asset_sync_pending_buffer(pending, Gpu_Buffer_Handle(prev.index_buffer), current_completion)
	}
}

// Defers the previously registered image / sampler pair, if any.
@(private)
defer_prev_texture_handles :: proc(
	store: ^GPU_Resource_Store,
	asset: Asset_ID,
	current_completion: u64,
	pending: ^Asset_Sync_Pending,
) {
	if pending == nil do return
	if existing, ok := store.texture_by_asset[asset]; ok && u32(existing) < u32(len(store.textures)) {
		prev := store.textures[u32(existing)]
		if prev.image_id != 0 do asset_sync_pending_image(pending, Gpu_Image_Handle(prev.image_id), current_completion)
		// Atlas entries own no per-texture image; their sampler ref is released
		// with the atlas layer by texture_atlas_release_texture.
		if !texture_is_atlas(prev.bindless_index) && prev.sampler_id != 0 do asset_sync_pending_sampler(pending, Gpu_Sampler_Handle(prev.sampler_id), current_completion)
	}
}

// gpu_asset_sync_mesh creates (or replaces) the GPU_Mesh payload for `asset`.
// Returns GPU_MESH_INVALID when the backend is unavailable or the payload is
// malformed; otherwise the stable id.
gpu_asset_sync_mesh :: proc(
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	asset: Asset_ID,
	cooked: ^Cooked_Mesh_Asset,
	current_completion: u64,
	pending: ^Asset_Sync_Pending = nil,
) -> GPU_Mesh_ID {
	if !gpu_store_is_valid(store) || cooked == nil || asset == Asset_ID(0) do return GPU_MESH_INVALID
	if backend == nil ||
	   backend.create_asset_buffer == nil ||
	   backend.upload_buffer == nil ||
	   backend.destroy_buffer == nil {
		log.warnf("[BF_GPU] mesh sync: backend unavailable; deferring asset %v", asset)
		return GPU_MESH_INVALID
	}
	if len(cooked.vertex_data) == 0 || len(cooked.index_data) == 0 {
		log.warnf("[BF_GPU] mesh sync: empty payload for asset %v", asset)
		return GPU_MESH_INVALID
	}

	vb_usage := Gpu_Buffer_Usage{.Vertex_Buffer, .Shader_Device_Address}
	vb_handle := backend.create_asset_buffer(vb_usage, u64(len(cooked.vertex_data)), cooked.vertex_stride)
	if vb_handle == Gpu_Buffer_Handle(0) {
		log.warnf("[BF_GPU] mesh sync: vertex buffer create failed for asset %v", asset)
		return GPU_MESH_INVALID
	}
	if !backend.upload_buffer(vb_handle, raw_data(cooked.vertex_data), u64(len(cooked.vertex_data))) {
		log.warnf("[BF_GPU] mesh sync: vertex buffer upload failed for asset %v", asset)
		backend.destroy_buffer(vb_handle)
		return GPU_MESH_INVALID
	}
	ib_usage := Gpu_Buffer_Usage{.Index_Buffer, .Shader_Device_Address}
	ib_handle := backend.create_asset_buffer(ib_usage, u64(len(cooked.index_data)), cooked.index_stride)
	if ib_handle == Gpu_Buffer_Handle(0) {
		log.warnf("[BF_GPU] mesh sync: index buffer create failed for asset %v", asset)
		backend.destroy_buffer(vb_handle)
		return GPU_MESH_INVALID
	}
	if !backend.upload_buffer(ib_handle, raw_data(cooked.index_data), u64(len(cooked.index_data))) {
		log.warnf("[BF_GPU] mesh sync: index buffer upload failed for asset %v", asset)
		backend.destroy_buffer(vb_handle)
		backend.destroy_buffer(ib_handle)
		return GPU_MESH_INVALID
	}

	// If the store already had an entry, defer the previous buffers. Capture
	// `prev` before registering: the register call overwrites the slot in place.
	defer_prev_mesh_buffers(store, asset, current_completion, pending)

	gpu_mesh := GPU_Mesh {
		vertex_buffer  = u32(vb_handle),
		index_buffer   = u32(ib_handle),
		vertex_offset  = 0,
		index_offset   = 0,
		index_count    = cooked.index_count,
		lod_index_count = {cooked.index_count, 0, 0, 0},
		meshlet_offset = 0,
		meshlet_count  = 0,
		bounds         = cooked.bounds,
		material       = GPU_MATERIAL_INVALID,
	}
	id := gpu_mesh_register(store, asset, gpu_mesh)
	return id
}

// gpu_asset_sync_texture creates (or replaces) the GPU_Texture payload.
// Use gpu_asset_sync_texture_report when the caller needs the failure reason.
gpu_asset_sync_texture :: proc(
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	asset: Asset_ID,
	cooked: ^Cooked_Texture_Asset,
	current_completion: u64,
	pending: ^Asset_Sync_Pending = nil,
) -> GPU_Texture_ID {
	id, _ := gpu_asset_sync_texture_report(store, backend, asset, cooked, current_completion, pending)
	return id
}

// gpu_asset_sync_texture_report is gpu_asset_sync_texture with the backend's
// failure reason attached (empty on success).
gpu_asset_sync_texture_report :: proc(
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	asset: Asset_ID,
	cooked: ^Cooked_Texture_Asset,
	current_completion: u64,
	pending: ^Asset_Sync_Pending = nil,
) -> (id: GPU_Texture_ID, error_message: string) {
	if !gpu_store_is_valid(store) || cooked == nil || asset == Asset_ID(0) {
		return GPU_TEXTURE_INVALID, "invalid texture sync arguments"
	}
	if backend == nil ||
	   backend.create_image == nil ||
	   backend.create_image_view == nil ||
	   backend.create_sampler == nil ||
	   backend.upload_image == nil ||
	   backend.destroy_image == nil ||
	   backend.destroy_image_view == nil ||
	   backend.destroy_sampler == nil {
		log.warnf("[BF_GPU] texture sync: backend unavailable; deferring asset %v", asset)
		return GPU_TEXTURE_INVALID, "backend unavailable"
	}

	mip_count := max(cooked.mip_count, 1)
	image_desc := Image_Description {
		format       = cooked.format,
		extent       = Image_Extent_2D{cooked.width, cooked.height},
		mip_count    = mip_count,
		array_layers = 1,
		samples      = 1,
		usage        = cooked.usage,
		name         = "Asset.Texture",
	}
	image_handle: Gpu_Image_Handle
	if cooked.sparse && backend.create_sparse_image != nil {
		image_handle = backend.create_sparse_image(image_desc)
		if image_handle == Gpu_Image_Handle(0) {
			fmt.printfln("[BF_GPU/VT] sparse path failed for asset %v; falling back to full image", asset)
		}
	}
	if image_handle == Gpu_Image_Handle(0) {
		image_handle = backend.create_image(image_desc)
	}
	if image_handle == Gpu_Image_Handle(0) {
		return GPU_TEXTURE_INVALID, backend_error(backend, "image creation failed")
	}
	view_desc := image_view_description_default(image_handle, .View_2D, cooked.format)
	view_desc.mip_count = mip_count
	view_handle := backend.create_image_view(view_desc)
	if view_handle == Gpu_Image_View_Handle(0) {
		backend.destroy_image(image_handle)
		return GPU_TEXTURE_INVALID, backend_error(backend, "image view creation failed")
	}
	sampler_handle := backend.create_sampler(cooked.sampler)
	if sampler_handle == Gpu_Sampler_Handle(0) {
		backend.destroy_image_view(view_handle)
		backend.destroy_image(image_handle)
		return GPU_TEXTURE_INVALID, backend_error(backend, "sampler creation failed")
	}

	// Defer the previous image / sampler so the GPU can finish sampling the old
	// texture before it disappears.
	defer_prev_texture_handles(store, asset, current_completion, pending)

	if !backend.upload_image(image_handle, raw_data(cooked.data), u64(len(cooked.data)), mip_count) {
		backend.destroy_image_view(view_handle)
		backend.destroy_sampler(sampler_handle)
		backend.destroy_image(image_handle)
		return GPU_TEXTURE_INVALID, backend_error(backend, "image upload failed")
	}

	bindless := u32(0xFFFFFFFF)
	if image_view, view_ok := VULKAN_IMAGE_VIEW_MAP[view_handle]; view_ok {
		if sampler, sampler_ok := VULKAN_SAMPLER_MAP[sampler_handle]; sampler_ok {
			tex_index := vulkan_descriptor_bind_texture(image_handle, image_view, .SHADER_READ_ONLY_OPTIMAL)
			sam_index := vulkan_descriptor_bind_sampler(sampler_handle, sampler)
			if tex_index != 0xFFFFFFFF && sam_index != 0xFFFFFFFF {
				bindless = (sam_index << 24) | (tex_index & 0x00FFFFFF)
			}
		}
	}

	gpu_tex := GPU_Texture {
		image_id   = u32(image_handle),
		sampler_id = u32(sampler_handle),
		bindless_index = bindless,
		width      = cooked.width,
		height     = cooked.height,
		mip_count  = mip_count,
		flags      = cooked.virtual_texture ? TEXTURE_FLAG_VIRTUAL_TEXTURE : 0,
	}
	_ = view_handle // referenced through the image's paired view internally
	return gpu_texture_register(store, asset, gpu_tex), ""
}

// backend_error returns the backend's last error, or `fallback` when none.
@(private)
backend_error :: proc(backend: ^GPU_Backend, fallback: string) -> string {
	if backend == nil || backend.last_error == nil do return fallback
	message := backend.last_error()
	if len(message) == 0 do return fallback
	return fmt.tprintf("%s: %s", fallback, message)
}

// gpu_asset_sync_material creates (or replaces) the GPU_Material payload.
// Texture refs resolve through the store; unresolved refs map to
// GPU_TEXTURE_INVALID and are re-resolved later.
gpu_asset_sync_material :: proc(
	store: ^GPU_Resource_Store,
	asset: Asset_ID,
	cooked: ^Cooked_Material_Asset,
) -> GPU_Material_ID {
	return gpu_asset_sync_material_slot(store, asset, 0, "", cooked)
}

// gpu_asset_sync_material_slot creates (or replaces) one material inside a
// shared .bmat container. `index` / `name` are the identity the model loader
// resolves against.
gpu_asset_sync_material_slot :: proc(
	store: ^GPU_Resource_Store,
	asset: Asset_ID,
	index: u32,
	name: string,
	cooked: ^Cooked_Material_Asset,
) -> GPU_Material_ID {
	if !gpu_store_is_valid(store) || cooked == nil || asset == Asset_ID(0) do return GPU_MATERIAL_INVALID

	base := resolve_texture_ref(store, cooked.base_colour_texture)
	normal := resolve_texture_ref(store, cooked.normal_texture)
	orm := resolve_texture_ref(store, cooked.orm_texture)
	metallic := resolve_texture_ref(store, cooked.metallic_texture)
	roughness := resolve_texture_ref(store, cooked.roughness_texture)
	occlusion := resolve_texture_ref(store, cooked.occlusion_texture)
	emissive := resolve_texture_ref(store, cooked.emissive_texture)
	tthermal := resolve_texture_ref(store, cooked.custom_texture_0)
	// A material is a VT candidate when any of its textures was cooked as one.
	virtual_texture :=
		gpu_texture_is_virtual(store, base) || gpu_texture_is_virtual(store, normal) ||
		gpu_texture_is_virtual(store, orm) || gpu_texture_is_virtual(store, metallic) ||
		gpu_texture_is_virtual(store, roughness) || gpu_texture_is_virtual(store, occlusion) ||
		gpu_texture_is_virtual(store, emissive)

	gpu_mat := GPU_Material {
		// Standard shader variant id: 1 = foliage standard (subsurface active),
		// 0 = plain standard. Graphs that cannot flatten to the standard surface
		// are resolved to generated variants by the editor/cook.
		shader_id           = abs(cooked.subsurface_colour.x) + abs(cooked.subsurface_colour.y) + abs(cooked.subsurface_colour.z) > 1e-4 ? 1 : 0,
		base_colour         = cooked.base_colour,
		emissive_colour     = cooked.emissive_colour,
		emissive_intensity  = cooked.emissive_intensity,
		metalness           = cooked.metalness,
		roughness           = cooked.roughness,
		ao_strength         = cooked.ao_strength,
		subsurface_colour   = cooked.subsurface_colour,
		texture_base_colour = base,
		texture_normal      = normal,
		texture_orm         = orm,
		texture_metallic    = metallic,
		texture_roughness   = roughness,
		texture_occlusion   = occlusion,
		texture_emissive    = emissive,
		texture_custom_0 = tthermal,
		source_base_colour  = cooked.base_colour_texture,
		source_normal       = cooked.normal_texture,
		source_orm          = cooked.orm_texture,
		source_metallic     = cooked.metallic_texture,
		source_roughness    = cooked.roughness_texture,
		source_occlusion    = cooked.occlusion_texture,
		source_emissive     = cooked.emissive_texture,
		source_custom_0 = cooked.custom_texture_0,
		flags = material_pack_flags(
			cooked.double_sided, cooked.transparent, cooked.alpha_tested,
			cooked.alpha_to_coverage, virtual_texture,
		),
	}
	return gpu_material_register_slot(store, asset, index, name, gpu_mat)
}

// resolve_texture_ref maps an Asset_Ref to a GPU_Texture_ID; an empty or
// unregistered ref yields GPU_TEXTURE_INVALID (retried later).
@(private)
resolve_texture_ref :: proc(store: ^GPU_Resource_Store, ref: Asset_Ref) -> GPU_Texture_ID {
	if !gpu_store_is_valid(store) do return GPU_TEXTURE_INVALID
	if ref.id == Asset_ID(0) do return GPU_TEXTURE_INVALID
	return gpu_texture_find(store, ref.id)
}

@(private)
gpu_texture_is_virtual :: proc(store: ^GPU_Resource_Store, id: GPU_Texture_ID) -> bool {
	if !gpu_store_is_valid(store) || id == GPU_TEXTURE_INVALID do return false
	if int(id) >= len(store.textures) do return false
	return store.textures[u32(id)].flags & TEXTURE_FLAG_VIRTUAL_TEXTURE != 0
}


// Packs the material flags into Gpu_Material.flags. `virtual_texture` is set
// when any of the material's textures was cooked as a VT candidate.
material_pack_flags :: proc(
	double_sided, transparent, alpha_tested, alpha_to_coverage, virtual_texture: bool,
) -> u32 {
	f: u32 = 0
	if double_sided       do f |= MATERIAL_FLAG_DOUBLE_SIDED
	if transparent        do f |= MATERIAL_FLAG_TRANSPARENT
	if alpha_tested       do f |= MATERIAL_FLAG_ALPHA_TESTED
	if alpha_to_coverage  do f |= MATERIAL_FLAG_ALPHA_TO_COVERAGE
	if virtual_texture    do f |= MATERIAL_FLAG_VIRTUAL_TEXTURE
	return f
}

// gpu_asset_sync_model creates (or replaces) the GPU_Model payload. Unresolved
// mesh refs produce a partial model and .Pending_Asset until they arrive.
gpu_asset_sync_model :: proc(
	store: ^GPU_Resource_Store,
	asset: Asset_ID,
	cooked: ^Cooked_Model_Asset,
) -> GPU_Model_ID {
	if !gpu_store_is_valid(store) || cooked == nil || asset == Asset_ID(0) do return GPU_MODEL_INVALID

	first_mesh := u32(INVALID_INDEX)
	mesh_count: u32 = 0
	for ref in cooked.meshes {
		if ref.id == Asset_ID(0) do continue
		if id := gpu_mesh_find(store, ref.id); id != GPU_Mesh_ID(0) {
			idx := u32(id)
			if first_mesh == u32(INVALID_INDEX) || idx < first_mesh do first_mesh = idx
			mesh_count += 1
		}
	}

	gpu_model := GPU_Model {
		meshes_offset = first_mesh,
		meshes_count  = mesh_count,
		bounds        = cooked.bounds,
		flags         = cooked.flags,
	}
	return gpu_model_register(store, asset, gpu_model)
}

// ---------------------------------------------------------------------------
// Unregister: drops the mapping and defers the GPU resources.
// ---------------------------------------------------------------------------

gpu_asset_unregister_mesh :: proc(
	store: ^GPU_Resource_Store,
	asset: Asset_ID,
	current_completion: u64,
	pending: ^Asset_Sync_Pending,
) -> bool {
	if !gpu_store_is_valid(store) || asset == Asset_ID(0) do return false
	if pending == nil {
		log.warn("[BF_GPU] unregister_mesh called without pending list; resources will leak")
		return gpu_mesh_unregister(store, asset)
	}
	defer_prev_mesh_buffers(store, asset, current_completion, pending)
	return gpu_mesh_unregister(store, asset)
}

gpu_asset_unregister_texture :: proc(
	store: ^GPU_Resource_Store,
	asset: Asset_ID,
	current_completion: u64,
	pending: ^Asset_Sync_Pending,
) -> bool {
	if !gpu_store_is_valid(store) || asset == Asset_ID(0) do return false
	if pending == nil {
		log.warn("[BF_GPU] unregister_texture called without pending list; resources will leak")
		return gpu_texture_unregister(store, asset)
	}
	defer_prev_texture_handles(store, asset, current_completion, pending)
	return gpu_texture_unregister(store, asset)
}

gpu_asset_unregister_material :: proc(store: ^GPU_Resource_Store, asset: Asset_ID) -> bool {
	return gpu_material_unregister(store, asset)
}

gpu_asset_unregister_model :: proc(store: ^GPU_Resource_Store, asset: Asset_ID) -> bool {
	return gpu_model_unregister(store, asset)
}

// Hook for the eventual material-to-texture ref table; currently a no-op.
gpu_asset_resolve_material_textures :: proc(store: ^GPU_Resource_Store) -> u32 {
	_ = store
	return 0
}