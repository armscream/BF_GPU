// BF_GPU/Skin_Loader.odin
//
// Cooked skeleton / clip ingestion for the GPU skinning path. A `.bmodel` with
// a SKELETONS section names its `.bSK`; the runtime parses it, finds the
// `.bANIM` whose skeleton id matches, and packs the GPU payloads the palette
// compute pass and the vertex shader consume. Skin bindings are interleaved
// into packed vertex order, matching the `.bSKM` skin array order.

package BF_GPU

import "base:runtime"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:time"
import formats "../../Shared/Asset_Formats"

// loader_load_clips reads every `.bANIM` under `animations/` that references
// `skeleton_id` with a matching joint count, uploads each clip's dense frame
// grid, and returns the clips sorted by name. A read / parse / upload failure
// skips that clip; the model then keeps its rest pose if none survive.
@(private)
loader_load_clips :: proc(
	loader: ^Asset_Loader,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	skeleton_id: u64,
	joint_count: int,
) -> (clips: [dynamic]Skin_Clip) {
	clips = make([dynamic]Skin_Clip, 0, 4, gpu.allocator)
	if loader == nil || !loader.initialized do return

	dir := "animations"
	owned_dir := false
	if len(loader.root) > 0 {
		joined, join_err := filepath.join({loader.root, "animations"}, loader.allocator)
		if join_err != nil do return
		dir = joined
		owned_dir = true
	}
	defer {
		if owned_dir do delete(dir, loader.allocator)
	}

	entries, read_err := os.read_directory_by_path(dir, -1, loader.allocator)
	if read_err != nil do return
	defer {
		for entry in entries do os.file_info_delete(entry, loader.allocator)
		delete(entries, loader.allocator)
	}

	for entry in entries {
		if entry.type != .Regular do continue
		if !strings.equal_fold(os.ext(entry.name), ".bANIM") do continue

		path, join_err := filepath.join({dir, entry.name}, loader.allocator)
		if join_err != nil do continue
		file_data, file_err := os.read_entire_file(path, loader.allocator)
		delete(path, loader.allocator)
		if file_err != nil do continue

		view, parsed := formats.banim_view_parse(file_data, loader.allocator)
		if !parsed {
			delete(file_data, loader.allocator)
			continue
		}

		frame_count := int(view.header.frame_count)
		valid := view.header.skeleton_id == skeleton_id &&
		         int(view.header.joint_count) == joint_count &&
		         frame_count > 0 &&
		         len(view.frames) >= frame_count * joint_count
		if !valid {
			formats.banim_view_destroy(&view)
			delete(file_data, loader.allocator)
			continue
		}

		frame_total := frame_count * joint_count
		blob := make([]Gpu_Clip_Frame, frame_total, loader.allocator)
		for i in 0 ..< frame_total {
			src := view.frames[i]
			blob[i] = Gpu_Clip_Frame {
				position = {src.position[0], src.position[1], src.position[2], 0},
				rotation = src.rotation,
				scale    = {src.scale[0], src.scale[1], src.scale[2], 0},
			}
		}
		bytes := mem.byte_slice(raw_data(blob), len(blob) * size_of(Gpu_Clip_Frame))

		usage := Gpu_Buffer_Usage{.Storage_Buffer, .Shader_Device_Address}
		handle := backend.create_asset_buffer(usage, u64(len(bytes)), 16)
		queued := handle != Gpu_Buffer_Handle(0) && queue_asset_upload(gpu, handle, bytes)
		if queued {
			append(&clips, Skin_Clip {
				name        = strings.clone(formats.banim_name(&view), gpu.allocator),
				clip_frames = backend.get_device_address(handle),
				frame_count = u32(frame_count),
				sample_rate = view.header.sample_rate,
				duration    = view.header.duration,
			})
		} else if handle != Gpu_Buffer_Handle(0) {
			backend.destroy_buffer(handle)
		}

		delete(blob, loader.allocator)
		formats.banim_view_destroy(&view)
		delete(file_data, loader.allocator)
	}

	slice.sort_by(clips[:], proc(a, b: Skin_Clip) -> bool {
		return strings.compare(a.name, b.name) < 0
	})
	return clips
}

// loader_load_skin builds the per-asset skeleton, rest pose, inverse bind and
// clip tables plus the interleaved per-vertex skin bindings, appends one
// Gpu_Skin_Model, and returns its index (Gpu_SKIN_MODEL_ROOT when the model is
// not skinned). Missing or invalid skeleton / clip data degrades the model to
// static instead of failing the load.
@(private)
loader_load_skin :: proc(
	loader: ^Asset_Loader,
	backend: ^GPU_Backend,
	gpu: ^GPU_Scene,
	source: string,
	skeleton_source: string,
	slots: []Model_Slot,
	total_vertices: u32,
) -> (index: u32, ok: bool) {
	index = Gpu_SKIN_MODEL_ROOT
	if len(skeleton_source) == 0 do return index, true

	skel_bytes, skel_path, read_ok := read_asset_file(loader, skeleton_source)
	if !read_ok {
		fmt.printfln("[BF_GPU] skin: could not read %q; %q stays static", skeleton_source, source)
		return index, true
	}
	delete(skel_path, loader.allocator)
	defer delete(skel_bytes, loader.allocator)

	skel, skel_ok := formats.bsk_view_parse(skel_bytes, loader.allocator)
	if !skel_ok {
		fmt.printfln("[BF_GPU] skin: invalid skeleton %q", skeleton_source)
		return index, true
	}
	defer formats.bsk_view_destroy(&skel)

	joint_count := int(skel.header.joint_count)
	if joint_count <= 0 do return index, true

	any_skin := false
	for &slot in slots {
		if formats.bmesh_has_skin(&slot.view) {
			any_skin = true
			break
		}
	}
	if !any_skin {
		fmt.printfln("[BF_GPU] skin: %q has a skeleton but no cooked skin data", source)
		return index, true
	}

	// -- skeleton tables --
	joints_blob := make([]Gpu_Skeleton_Joint, joint_count, loader.allocator)
	defer delete(joints_blob, loader.allocator)
	for joint, i in skel.joints {
		if i >= joint_count do break
		joints_blob[i] = Gpu_Skeleton_Joint{meta = {joint.parent, 0, 0, 0}}
	}

	rest_blob := make([]Gpu_Skeleton_Rest, joint_count, loader.allocator)
	defer delete(rest_blob, loader.allocator)
	for local, i in skel.local {
		if i >= joint_count do break
		rest_blob[i] = Gpu_Skeleton_Rest {
			position = {local.position[0], local.position[1], local.position[2], 0},
			rotation = local.rotation,
			scale    = {local.scale[0], local.scale[1], local.scale[2], 0},
		}
	}

	ibm_blob := make([]u8, joint_count * size_of(formats.BSK_Mat4), loader.allocator)
	defer delete(ibm_blob, loader.allocator)
	if len(skel.inverse_bind) > 0 {
		byte_count := min(len(skel.inverse_bind), joint_count) * size_of(formats.BSK_Mat4)
		runtime.mem_copy(raw_data(ibm_blob), raw_data(skel.inverse_bind), byte_count)
	}

	// -- rest-pose frame (fallback when the model has no cooked clip) --
	clip_blob := make([]Gpu_Clip_Frame, joint_count, loader.allocator)
	defer delete(clip_blob, loader.allocator)
	for j in 0 ..< joint_count {
		if j >= len(skel.local) do continue
		src := skel.local[j]
		clip_blob[j] = Gpu_Clip_Frame {
			position = {src.position[0], src.position[1], src.position[2], 0},
			rotation = src.rotation,
			scale    = {src.scale[0], src.scale[1], src.scale[2], 0},
		}
	}

	// -- interleaved per-vertex bindings in packed vertex order --
	skin_blob := make([]Gpu_Vertex_Skin_Data, int(total_vertices), loader.allocator)
	defer delete(skin_blob, loader.allocator)
	for &slot in slots {
		view := &slot.view
		if !formats.bmesh_has_skin(view) do continue
		src_indices := formats.bmesh_skin_indices(view)
		src_weights := formats.bmesh_skin_weights(view)
		src_base := int(slot.submesh.vertex_offset)
		count := int(slot.submesh.vertex_count)
		for v in 0 ..< count {
			src := src_base + v
			dst := int(slot.vertex_base) + v
			if src < 0 || src >= len(src_indices) || src >= len(src_weights) do continue
			if dst < 0 || dst >= len(skin_blob) do continue
			skin_blob[dst] = Gpu_Vertex_Skin_Data {
				bone_indices = src_indices[src].indices,
				bone_weights = src_weights[src].weights,
			}
		}
	}

	// -- upload payloads (one per table) --
	joints_blob_bytes := mem.byte_slice(raw_data(joints_blob), len(joints_blob) * size_of(Gpu_Skeleton_Joint))
	rest_blob_bytes := mem.byte_slice(raw_data(rest_blob), len(rest_blob) * size_of(Gpu_Skeleton_Rest))
	clip_blob_bytes := mem.byte_slice(raw_data(clip_blob), len(clip_blob) * size_of(Gpu_Clip_Frame))
	skin_blob_bytes := mem.byte_slice(raw_data(skin_blob), len(skin_blob) * size_of(Gpu_Vertex_Skin_Data))

	blob_bytes := [5][]u8{joints_blob_bytes, rest_blob_bytes, ibm_blob, clip_blob_bytes, skin_blob_bytes}
	addresses: [5]u64
	created: [5]Gpu_Buffer_Handle
	created_count := 0
	upload_ok := true
	for bytes, i in blob_bytes {
		if len(bytes) == 0 do continue
		usage := Gpu_Buffer_Usage{.Storage_Buffer, .Shader_Device_Address}
		handle := backend.create_asset_buffer(usage, u64(len(bytes)), 16)
		if handle == Gpu_Buffer_Handle(0) {
			upload_ok = false
			break
		}
		created[created_count] = handle
		created_count += 1
		if !queue_asset_upload(gpu, handle, bytes) {
			upload_ok = false
			break
		}
		addresses[i] = backend.get_device_address(handle)
	}
	if !upload_ok {
		for i in 0 ..< created_count do backend.destroy_buffer(created[i])
		fmt.printfln("[BF_GPU] skin: payload upload failed for %q; model stays static", source)
		return Gpu_SKIN_MODEL_ROOT, true
	}

	palette_base := gpu.skin_palette_joints
	index = u32(len(gpu.skin_models))
	append(&gpu.skin_models, Gpu_Skin_Model {
		skeleton_joints       = addresses[0],
		skeleton_rest         = addresses[1],
		skeleton_inverse_bind = addresses[2],
		clip_frames           = addresses[3], // rest fallback until a clip is selected
		skin_data             = addresses[4],
		palette               = 0, // filled with the live palette address each frame
		joint_count           = u32(joint_count),
		frame_count           = 1,
		sample_rate           = 0,
		duration              = 0,
		frame                 = 0,
		is_skinned            = 1,
		palette_base          = palette_base,
	})

	clips := loader_load_clips(loader, backend, gpu, formats.bsk_skeleton_id(&skel), joint_count)
	append(&gpu.skin_model_clips, Skin_Model_Clips {
		clips         = clips,
		active        = 0,
		clock_start   = time.tick_now(),
		clock_started = true,
	})
	gpu.skin_palette_joints += u32(joint_count)

	// Default clip: BF_SKIN_CLIP=<name> when it matches, otherwise the first
	// clip in name order. The model stays on its rest pose when no clip exists.
	if len(gpu.skin_model_clips[index].clips) > 0 {
		active: u32 = 0
		if default_name := os.get_env_alloc("BF_SKIN_CLIP", context.temp_allocator);
		   len(default_name) > 0 {
			for clip, i in gpu.skin_model_clips[index].clips {
				if strings.equal_fold(clip.name, default_name) {
					active = u32(i)
					break
				}
			}
		}
		_ = gpu_skin_select_clip(gpu, index, active)
	}
	ok = true
	return
}
