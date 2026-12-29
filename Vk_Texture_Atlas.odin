// BF_GPU/Vk_Texture_Atlas.odin
//
// Material texture atlases. Cooked textures that share format, extent and mip
// count are packed into one texture2DArray image: the bindless array then holds
// one descriptor per group instead of one per texture, and the driver sees a
// single packed allocation per group. A material texture word carries
// (atlas slot, layer); cube textures and non-material images stay on the flat
// texture2D binding.
//
// Atlases are immutable: each load batch creates one array sized exactly to its
// group. Individual layers are never rewritten, but an atlas is reference
// counted: when its last live layer is released the whole image, view and
// descriptor slot are reclaimed, so a texture reload does not leak layers until
// shutdown.

package BF_GPU

import "core:log"
import vk "vendor:vulkan"

// Texture_Atlas_Record is the live state of one created atlas. Layers are
// reclaimed as a unit when live_layers reaches zero.
@(private)
Texture_Atlas_Record :: struct {
	image:       Gpu_Image_Handle,
	view:        Gpu_Image_View_Handle,
	atlas_index: u32,
	live_layers: u32,
}

@(private)
ATLAS_RECORDS: map[u32]Texture_Atlas_Record

Texture_Atlas_Upload :: struct {
	asset:     Asset_ID,
	width:     u32,
	height:    u32,
	mip_count: u32,
	format:    Image_Format,
	sampler:   Sampler_Description,
	usage:     Image_Usage,
	data:      []u8,
	virtual_texture: bool,
}

@(private)
Texture_Atlas_Key :: struct {
	format:    Image_Format,
	width:     u32,
	height:    u32,
	mip_count: u32,
	usage:     Image_Usage,
}

@(private)
Texture_Atlas_Group :: struct {
	key:     Texture_Atlas_Key,
	members: [dynamic]int,
}

// texture_is_atlas reports whether a bindless texture word is the packed atlas
// form (bit 23); flat texture2D indices stay below that bit.
texture_is_atlas :: #force_inline proc(bindless_index: u32) -> bool {
	return (bindless_index & 0x00800000) != 0
}

// Pack an atlas slot and layer into the low 24 bits of a material texture word.
// Bit 23 marks the atlas form; bits 0..13 are the atlas, bits 14..21 the layer.
texture_atlas_pack :: #force_inline proc(atlas, layer: u32) -> u32 {
	return 0x00800000 | ((layer & 0xFF) << 14) | (atlas & 0x3FFF)
}

// gpu_texture_atlas_upload_batch groups `uploads` and registers one atlas per
// group. Returns the number of textures registered; uploads in a failed group
// are left unregistered so the caller can report them.
gpu_texture_atlas_upload_batch :: proc(
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	uploads: []Texture_Atlas_Upload,
) -> u32 {
	if !gpu_store_is_valid(store) || backend == nil do return 0
	if backend.create_image == nil ||
	   backend.create_image_view == nil ||
	   backend.create_sampler == nil ||
	   backend.upload_image == nil {
		return 0
	}

	groups: [dynamic]Texture_Atlas_Group
	defer {
		for &group in groups do delete(group.members)
		delete(groups)
	}
	group_by_key := make(map[Texture_Atlas_Key]int, len(uploads))
	defer delete(group_by_key)

	for upload, index in uploads {
		if upload.width == 0 || upload.height == 0 || len(upload.data) == 0 do continue
		key := Texture_Atlas_Key {
			format    = upload.format,
			width     = upload.width,
			height    = upload.height,
			mip_count = upload.mip_count,
			usage     = upload.usage,
		}
		group_index, found := group_by_key[key]
		if !found {
			group_index = len(groups)
			append(&groups, Texture_Atlas_Group{key = key})
			group_by_key[key] = group_index
		}
		append(&groups[group_index].members, index)
	}

	registered: u32
	for &group in groups {
		registered += texture_atlas_upload_group(store, backend, &group, uploads)
	}
	return registered
}

// VMA image validation caps an image at 256 array layers, so a larger compatible
// group is split across several atlases.
TEXTURE_ATLAS_MAX_LAYERS :: 256

@(private)
texture_atlas_upload_group :: proc(
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	group: ^Texture_Atlas_Group,
	uploads: []Texture_Atlas_Upload,
) -> u32 {
	key := group.key
	if len(group.members) == 0 do return 0

	// A short mip chain would splice the next texture into this layer; drop the
	// member rather than corrupt the atlas.
	valid: [dynamic]int
	defer delete(valid)
	for index in group.members {
		upload := uploads[index]
		expected := texture_atlas_layer_bytes(upload.format, upload.width, upload.height, upload.mip_count)
		if expected == 0 || u64(len(upload.data)) < expected do continue
		append(&valid, index)
	}

	registered: u32
	for start := 0; start < len(valid); start += TEXTURE_ATLAS_MAX_LAYERS {
		end := min(start + TEXTURE_ATLAS_MAX_LAYERS, len(valid))
		registered += texture_atlas_create(store, backend, key, valid[start:end], uploads)
	}
	return registered
}

@(private)
texture_atlas_create :: proc(
	store: ^GPU_Resource_Store,
	backend: ^GPU_Backend,
	key: Texture_Atlas_Key,
	members: []int,
	uploads: []Texture_Atlas_Upload,
) -> u32 {
	capacity := u32(len(members))
	if capacity == 0 do return 0

	layer_bytes: u64
	for index in members do layer_bytes += texture_atlas_layer_bytes(
		uploads[index].format, uploads[index].width, uploads[index].height, uploads[index].mip_count,
	)

	image_desc := image_description_default(key.format, {key.width, key.height}, key.usage)
	image_desc.mip_count = key.mip_count
	image_desc.array_layers = capacity
	image_desc.name = "TextureAtlas"
	image_handle := backend.create_image(image_desc)
	if image_handle == GPU_IMAGE_INVALID do return 0

	view_desc := image_view_description_default(image_handle, .View_2D_Array, key.format)
	view_desc.mip_count = key.mip_count
	view_desc.layer_count = capacity
	view_handle := backend.create_image_view(view_desc)
	if view_handle == GPU_IMAGE_VIEW_INVALID {
		backend.destroy_image(image_handle)
		return 0
	}
	array_view, view_ok := VULKAN_IMAGE_VIEW_MAP[view_handle]
	if !view_ok || array_view == {} {
		backend.destroy_image_view(view_handle)
		backend.destroy_image(image_handle)
		return 0
	}

	// The upload expects layer-major data (all mips of layer 0, then layer 1).
	concat := make([]u8, int(layer_bytes), context.temp_allocator)
	defer delete(concat, context.temp_allocator)
	offset := 0
	for index in members {
		upload := uploads[index]
		expected := int(texture_atlas_layer_bytes(upload.format, upload.width, upload.height, upload.mip_count))
		copy(concat[offset:offset + expected], upload.data[:expected])
		offset += expected
	}
	if !backend.upload_image(image_handle, raw_data(concat), layer_bytes, key.mip_count) {
		backend.destroy_image_view(view_handle)
		backend.destroy_image(image_handle)
		return 0
	}

	atlas_index := vulkan_descriptor_bind_texture_atlas(image_handle, array_view, .SHADER_READ_ONLY_OPTIMAL)
	if atlas_index == INVALID_DESCRIPTOR_INDEX {
		backend.destroy_image_view(view_handle)
		backend.destroy_image(image_handle)
		return 0
	}

	registered: u32
	for index, layer in members {
		upload := uploads[index]
		sampler_handle := backend.create_sampler(upload.sampler)
		if sampler_handle == GPU_SAMPLER_INVALID do continue
		sampler, sampler_ok := VULKAN_SAMPLER_MAP[sampler_handle]
		if !sampler_ok {
			backend.destroy_sampler(sampler_handle)
			continue
		}
		sampler_index := vulkan_descriptor_bind_sampler(sampler_handle, sampler)
		if sampler_index == INVALID_DESCRIPTOR_INDEX {
			backend.destroy_sampler(sampler_handle)
			continue
		}

		gpu_tex := GPU_Texture {
			image_id       = 0, // owned by the atlas image, not the texture entry
			sampler_id     = u32(sampler_handle),
			bindless_index = (sampler_index << 24) | texture_atlas_pack(atlas_index, u32(layer)),
			width          = upload.width,
			height         = upload.height,
			mip_count      = upload.mip_count,
			flags          = upload.virtual_texture ? TEXTURE_FLAG_VIRTUAL_TEXTURE : 0,
		}
		if gpu_texture_register(store, upload.asset, gpu_tex) != GPU_TEXTURE_INVALID {
			registered += 1
		} else {
			backend.destroy_sampler(sampler_handle)
		}
	}

	if registered == 0 {
		// No layer landed; release the atlas rather than leak its slot.
		vulkan_descriptor_unbind_texture_atlas(image_handle)
		backend.destroy_image_view(view_handle)
		backend.destroy_image(image_handle)
		return 0
	}

	if ATLAS_RECORDS.allocator.procedure == nil {
		ATLAS_RECORDS = make(map[u32]Texture_Atlas_Record, 16, context.allocator)
	}
	ATLAS_RECORDS[atlas_index] = Texture_Atlas_Record {
		image       = image_handle,
		view        = view_handle,
		atlas_index = atlas_index,
		live_layers = registered,
	}
	return registered
}

// texture_atlas_release_texture drops one layer's reference to its atlas. The
// atlas image is reclaimed once the last layer goes away. Called when a texture
// entry is replaced or unregistered; standalone textures are a no-op.
texture_atlas_release_texture :: proc(texture: GPU_Texture) {
	if !texture_is_atlas(texture.bindless_index) do return

	atlas := texture.bindless_index & 0x3FFF
	record, ok := ATLAS_RECORDS[atlas]
	if !ok do return

	if texture.sampler_id != 0 {
		vulkan_backend_destroy_sampler(Gpu_Sampler_Handle(texture.sampler_id))
	}
	if record.live_layers > 0 {
		record.live_layers -= 1
	}
	if record.live_layers == 0 {
		vulkan_descriptor_unbind_texture_atlas(record.image)
		vulkan_backend_destroy_image_view(record.view)
		vulkan_backend_destroy_image(record.image)
		delete_key(&ATLAS_RECORDS, atlas)
	} else {
		ATLAS_RECORDS[atlas] = record
	}
}

// texture_atlas_registry_shutdown releases the host bookkeeping. GPU images and
// views are owned by the backend maps and retired during device teardown.
texture_atlas_registry_shutdown :: proc() {
	delete(ATLAS_RECORDS)
	ATLAS_RECORDS = {}
}

// texture_atlas_layer_bytes is the tightly packed size of one layer's mip chain.
@(private)
texture_atlas_layer_bytes :: proc(format: Image_Format, width, height, mip_count: u32) -> u64 {
	vk_format := image_format_to_vk(format)
	if vk_format == .UNDEFINED do return 0
	levels := max(mip_count, 1)
	total: u64
	for level in 0 ..< levels {
		total += u64(vulkan_image_mip_size(vk_format, width, height, level))
	}
	return total
}
