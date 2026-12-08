// BF_GPU/Vk_Vt_Stream.odin
//
// Device-side driver for the virtual-texture streaming loop. It owns the CPU
// streamer (Vt_Streamer), the per-frame host-visible page table the material
// shaders read (Vt_Page_State[]), and the register / feedback-ingest / tile
// upload pump. Everything runs only when BF_GPU_VT_STREAM is set and the device
// exposes the sparse path; the default path stays on bind-all.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:os"
import "core:sync"
import formats "../../Shared/Asset_Formats"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Tile uploads performed per frame. Each upload is a bind + blocking copy, so
// the cap bounds the frame stall while the mip streams in.
VT_STREAM_UPLOAD_CAP :: 16

// One page-table entry per bindless texture slot, so a shader can index by the
// slot it already has in the material's packed texture word.
VT_PAGE_TABLE_CAPACITY :: DESCRIPTOR_BINDLESS_TEXTURES_MAX

// Residency words for the mip-0 page bitmasks. One word covers 32 pages; 4 MiB
// holds 8192 textures at the 4096-page maximum (a 4096 px texture at 64 px
// granularity), so no texture runs out of room in practice.
VT_RESIDENCY_WORD_CAPACITY :: 1 << 20

Vulkan_Vt_Page_Table :: struct {
	buffer: Vulkan_Buffer,
	mapped: [^]Vt_Page_State,
}

// Vt_Residency_Info locates a texture's page bits inside the shared residency
// buffer. `tiles_x` is 0 when the buffer was full, which tells the shader to
// fall back to the conservative LOD floor.
Vt_Residency_Info :: struct {
	base:    u32,
	tiles_x: u32,
}

Vulkan_Vt_Stream_State :: struct {
	streamer:      Vt_Streamer,
	page_tables:   [MAX_FRAMES_IN_FLIGHT]Vulkan_Vt_Page_Table,
	// Single host-written buffer of mip-0 page bits shared by every texture.
	residency:      Vulkan_Buffer,
	residency_bits: [^]u32,
	residency_next: u32,
	residency_info: map[GPU_Texture_ID]Vt_Residency_Info,
	// Slot -> image handle, so the pump never reads the descriptor map the
	// loader thread is mutating.
	texture_handles: map[GPU_Texture_ID]Gpu_Image_Handle,
	// Cloned cooked mip chains retained for the streamer. The streamer only
	// borrows its source bytes, so these are owned and freed here.
	owned_sources: [dynamic]Vt_Texture_Source,
	mutex:         sync.Mutex,
	initialized:   bool,
	logged_ingest: bool,
	pump_logs:     int,
}

@(private)
VULKAN_VT_STREAM: Vulkan_Vt_Stream_State

@(private)
VT_STREAM_FLAG_INIT: bool
@(private)
VT_STREAM_FLAG: bool

// vulkan_vt_stream_enabled reports whether the streaming path was requested.
// Read once so the loader, renderer and shader-facing table agree.
vulkan_vt_stream_enabled :: proc() -> bool {
	if !VT_STREAM_FLAG_INIT {
		VT_STREAM_FLAG_INIT = true
		value, ok := os.lookup_env_alloc("BF_GPU_VT_STREAM", context.temp_allocator)
		VT_STREAM_FLAG = ok && len(value) > 0
	}
	return VT_STREAM_FLAG
}

vulkan_vt_stream_initialized :: #force_inline proc() -> bool {
	return VULKAN_VT_STREAM.initialized
}

vulkan_vt_page_table_addr :: proc(slot: int) -> u64 {
	state := &VULKAN_VT_STREAM
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0
	return u64(state.page_tables[slot].buffer.device_address)
}

vulkan_vt_residency_addr :: proc() -> u64 {
	state := &VULKAN_VT_STREAM
	if !state.initialized do return 0
	return u64(state.residency.device_address)
}

// vulkan_vt_stream_init creates the page tables and streamer. Failure is
// non-fatal: the shader path stays off because the address stays zero.
vulkan_vt_stream_init :: proc() -> bool {
	if !vulkan_vt_stream_enabled() do return false
	state := &VULKAN_VT_STREAM
	if state.initialized do return true
	if VULKAN_STATE.device == nil || VULKAN_STATE.allocator == nil do return false

	vt_streamer_init(&state.streamer, VT_FEEDBACK_CAPACITY)
	state.owned_sources = make([dynamic]Vt_Texture_Source)
	state.texture_handles = make(map[GPU_Texture_ID]Gpu_Image_Handle, 16)
	state.residency_info = make(map[GPU_Texture_ID]Vt_Residency_Info, 16)

	residency_size := vk.DeviceSize(VT_RESIDENCY_WORD_CAPACITY * size_of(u32))
	residency_buf, residency_ok := vulkan_create_buffer(
		residency_size,
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.CPU_ONLY,
	)
	if !residency_ok {
		log.error("[BF_GPU/VT] residency buffer creation failed")
		vulkan_vt_stream_shutdown()
		return false
	}
	residency_raw: rawptr
	if vma.MapMemory(VULKAN_STATE.allocator, residency_buf.allocation, &residency_raw) != .SUCCESS ||
	   residency_raw == nil {
		log.error("[BF_GPU/VT] residency buffer map failed")
		vulkan_destroy_buffer_now(&residency_buf)
		vulkan_vt_stream_shutdown()
		return false
	}
	state.residency = residency_buf
	state.residency_bits = cast([^]u32)residency_raw
	for k in 0 ..< VT_RESIDENCY_WORD_CAPACITY {
		state.residency_bits[k] = 0
	}

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		size := vk.DeviceSize(VT_PAGE_TABLE_CAPACITY * size_of(Vt_Page_State))
		buf, ok := vulkan_create_buffer(size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .CPU_ONLY)
		if !ok {
			log.errorf("[BF_GPU/VT] page table %d creation failed", i)
			vulkan_vt_stream_shutdown()
			return false
		}
		mapped: rawptr
		if vma.MapMemory(VULKAN_STATE.allocator, buf.allocation, &mapped) != .SUCCESS || mapped == nil {
			log.errorf("[BF_GPU/VT] page table %d map failed", i)
			vulkan_destroy_buffer_now(&buf)
			vulkan_vt_stream_shutdown()
			return false
		}
		entries := cast([^]Vt_Page_State)mapped
		for k in 0 ..< VT_PAGE_TABLE_CAPACITY {
			entries[k] = Vt_Page_State{texture_id = VT_PAGE_STATE_INVALID}
		}
		state.page_tables[i] = Vulkan_Vt_Page_Table{buffer = buf, mapped = entries}
	}
	state.initialized = true
	log.info("[BF_GPU/VT] streamer ready (feedback loop + page tables)")
	return true
}

vulkan_vt_stream_shutdown :: proc() {
	state := &VULKAN_VT_STREAM
	for &table in state.page_tables {
		if table.mapped != nil && table.buffer.allocation != nil && VULKAN_STATE.allocator != nil {
			vma.UnmapMemory(VULKAN_STATE.allocator, table.buffer.allocation)
		}
		if table.buffer.buffer != {} {
			vulkan_destroy_buffer_now(&table.buffer)
		}
		table = {}
	}
	for src in state.owned_sources {
		delete(src.mip_chain)
		delete(src.mips)
	}
	delete(state.owned_sources)
	delete(state.texture_handles)
	delete(state.residency_info)
	if state.residency_bits != nil && state.residency.allocation != nil && VULKAN_STATE.allocator != nil {
		vma.UnmapMemory(VULKAN_STATE.allocator, state.residency.allocation)
	}
	if state.residency.buffer != {} {
		vulkan_destroy_buffer_now(&state.residency)
	}
	vt_streamer_destroy(&state.streamer)
	state^ = {}
}

// vulkan_vt_stream_register_texture wires a freshly created sparse streaming
// image into the streamer. `tex_index` is the bindless slot the material word
// carries, so feedback entries need no translation. The cooked mip chain is
// cloned because the loader frees its parse buffers at the end of the step.
vulkan_vt_stream_register_texture :: proc(
	tex_index: u32,
	image_handle: Gpu_Image_Handle,
	view: ^formats.Btex_View,
) -> bool {
	state := &VULKAN_VT_STREAM
	if !state.initialized || view == nil || tex_index >= VT_PAGE_TABLE_CAPACITY do return false
	img, ok := VULKAN_IMAGE_MAP[image_handle]
	if !ok || img == nil || img.sparse == nil do return false
	sparse := img.sparse
	if !sparse.streaming || sparse.mip0_tiles == 0 do return false

	gran := sparse.granularity.width
	tile_bytes := u64(vulkan_sparse_tile_bytes(sparse))
	tiles_x, _ := vt_tile_grid(sparse.width, sparse.height, gran)

	sync.mutex_lock(&state.mutex)
	defer sync.mutex_unlock(&state.mutex)

	key := GPU_Texture_ID(tex_index)
	vt_streamer_register_geometry(&state.streamer, key, gran, sparse.mip0_tiles, tile_bytes)
	vt_streamer_set_levels_above_zero(&state.streamer, key, true)

	// Reserve this texture's page bits. Running out falls back to the whole-mip
	// LOD floor, so registration still succeeds.
	words := (sparse.mip0_tiles + 31) / 32
	info := Vt_Residency_Info{}
	if state.residency_next + words <= VT_RESIDENCY_WORD_CAPACITY {
		info = Vt_Residency_Info{base = state.residency_next, tiles_x = tiles_x}
		state.residency_next += words
	} else {
		log.warn("[BF_GPU/VT] residency bits exhausted; texture falls back to whole-mip LOD clamp")
	}
	state.residency_info[key] = info

	src := Vt_Texture_Source {
		mip_chain = make([]u8, len(view.mip_chain), state.streamer.allocator),
		mips      = make([]formats.BTEX_Mip_Entry, len(view.mips), state.streamer.allocator),
		header    = view.header,
	}
	copy(src.mip_chain, view.mip_chain)
	copy(src.mips, view.mips)
	append(&state.owned_sources, src)
	vt_streamer_set_source(&state.streamer, key, src)
	state.texture_handles[key] = image_handle

	initial_floor: u32 = sparse.mip_count > 1 ? 1 : 0
	for &table in state.page_tables {
		table.mapped[tex_index] = Vt_Page_State {
			texture_id = u32(image_handle),
			width      = sparse.width,
			height     = sparse.height,
			lod_floor  = initial_floor,
			tile_size  = gran,
			mip_count  = sparse.mip_count,
			residency_base = info.base,
			tiles_x        = info.tiles_x,
		}
	}
	fmt.printfln(
		"[BF_GPU/VT] stream texture slot=%d handle=%v %dx%d mips=%d tiles=%d tile_bytes=%d",
		tex_index, image_handle, sparse.width, sparse.height, sparse.mip_count,
		sparse.mip0_tiles, tile_bytes,
	)
	return true
}

// vulkan_vt_stream_sample parses the feedback buffer a completed frame slot left
// behind and enqueues its page requests. Call after the slot's timeline wait.
vulkan_vt_stream_sample :: proc(slot: int) -> u32 {
	state := &VULKAN_VT_STREAM
	if !state.initialized do return 0
	feedback := vulkan_vt_feedback_sample(slot)
	if feedback == nil do return 0

	sync.mutex_lock(&state.mutex)
	defer sync.mutex_unlock(&state.mutex)
	queued := vt_streamer_ingest_feedback(&state.streamer, feedback)
	if queued > 0 && !state.logged_ingest {
		state.logged_ingest = true
		fmt.printfln("[BF_GPU/VT] feedback ingested %d request(s)", queued)
	}
	return queued
}

// vulkan_vt_stream_pump binds + uploads this step's claimed mip-0 tiles and
// refreshes every page table's LOD floor so the shader can drop its clamp as
// soon as mip 0 is fully resident.
vulkan_vt_stream_pump :: proc() -> int {
	state := &VULKAN_VT_STREAM
	if !state.initialized do return 0

	sync.mutex_lock(&state.mutex)
	defer sync.mutex_unlock(&state.mutex)

	uploads: [dynamic]Vt_Streamer_Upload
	defer delete(uploads)
	planned := vt_streamer_plan(&state.streamer, VT_STREAM_UPLOAD_CAP, &uploads)

	uploaded := 0
	for u in uploads {
		defer delete(u.data, state.streamer.allocator)
		handle, found := state.texture_handles[u.texture]
		if !found do continue
		img, ok := VULKAN_IMAGE_MAP[handle]
		if !ok || img == nil || img.sparse == nil do continue
		offset := img.sparse.mip0_base + vk.DeviceSize(u.memory_offset)
		if !vulkan_sparse_upload_tile(img, u.tile, offset, u.data) do continue
		// Mark the page resident so the shader may sample mip 0 for it on the
		// next frame. Bits are monotonic: pages are never evicted.
		if info, known := state.residency_info[u.texture]; known && info.tiles_x > 0 {
			word, bit := vt_page_bit(info.tiles_x, u32(u.tile.x), u32(u.tile.y))
			state.residency_bits[info.base + word] |= bit
		}
		uploaded += 1
	}

	for tex_index in state.streamer.textures {
		floor := vt_streamer_lod_floor(&state.streamer, GPU_Texture_ID(tex_index))
		for &table in state.page_tables {
			entry := &table.mapped[tex_index]
			if entry.texture_id != VT_PAGE_STATE_INVALID {
				entry.lod_floor = u32(floor)
			}
		}
	}

	if uploaded > 0 && state.pump_logs < 8 {
		state.pump_logs += 1
		fmt.printfln("[BF_GPU/VT] streamed %d tile(s) (planned %d)", uploaded, planned)
	}
	return uploaded
}
