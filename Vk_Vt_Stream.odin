// BF_GPU/Vk_Vt_Stream.odin
//
// Device-side driver for the virtual-texture streaming loop. It owns the CPU
// streamer (Vt_Streamer), the per-frame device-local page table the material
// shaders read (Vt_Page_State[]), the page-residency bits, and the register /
// feedback-ingest / tile upload pump. Everything runs only when BF_GPU_VT_STREAM
// is set and the device exposes the sparse path; the default path stays on
// bind-all.
//
// The page table and residency bits are read per fragment, so they live in
// device-local memory, not the host-visible feedback buffer. Each frame slot has
// its own copy; the pump copies only that slot's dirty ranges through a small
// staging buffer while the slot is idle, and the shader reads that slot's
// addresses from the frame context.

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

// Vt_Copy is one staging-to-device buffer copy gathered into a single submit.
Vt_Copy :: struct {
	dst:        vk.Buffer,
	src:        rawptr,
	size:       u64,
	dst_offset: u64,
}

Vulkan_Vt_Page_Table :: struct {
	device: Vulkan_Buffer,
	host:   []Vt_Page_State,
	dirty:  bool,
}

Vulkan_Vt_Residency :: struct {
	device: Vulkan_Buffer,
	host:   []u32,
}

// Vt_Residency_Info locates a texture's page bits inside the shared residency
// buffer. `tiles_x` is 0 when the buffer was full, which tells the shader to
// fall back to the conservative LOD floor. `dirty_slots` is a bit per frame slot
// whose device copy still lacks recent page bits.
Vt_Residency_Info :: struct {
	base:        u32,
	words:       u32,
	tiles_x:     u32,
	dirty_slots: u32,
}

Vulkan_Vt_Stream_State :: struct {
	streamer:    Vt_Streamer,
	page_tables: [MAX_FRAMES_IN_FLIGHT]Vulkan_Vt_Page_Table,
	residency:   [MAX_FRAMES_IN_FLIGHT]Vulkan_Vt_Residency,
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
	return u64(state.page_tables[slot].device.device_address)
}

vulkan_vt_residency_addr :: proc(slot: int) -> u64 {
	state := &VULKAN_VT_STREAM
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0
	return u64(state.residency[slot].device.device_address)
}

// vulkan_vt_stream_init creates the device-local page tables and residency bits
// plus their host mirrors, then pushes the initial contents so the shader never
// reads uninitialized device memory. Failure is non-fatal: the shader path stays
// off because the published addresses stay zero.
vulkan_vt_stream_init :: proc() -> bool {
	if !vulkan_vt_stream_enabled() do return false
	state := &VULKAN_VT_STREAM
	if state.initialized do return true
	if VULKAN_STATE.device == nil || VULKAN_STATE.allocator == nil do return false

	vt_streamer_init(&state.streamer, VT_FEEDBACK_CAPACITY)
	state.owned_sources = make([dynamic]Vt_Texture_Source)
	state.texture_handles = make(map[GPU_Texture_ID]Gpu_Image_Handle, 16)
	state.residency_info = make(map[GPU_Texture_ID]Vt_Residency_Info, 16)

	table_bytes := u64(VT_PAGE_TABLE_CAPACITY * size_of(Vt_Page_State))
	residency_bytes := u64(VT_RESIDENCY_WORD_CAPACITY * size_of(u32))

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		table, table_ok := vulkan_create_buffer(
			vk.DeviceSize(table_bytes),
			{.STORAGE_BUFFER, .TRANSFER_DST, .SHADER_DEVICE_ADDRESS},
			.GPU_ONLY,
		)
		if !table_ok {
			log.errorf("[BF_GPU/VT] page table %d creation failed", i)
			vulkan_vt_stream_shutdown()
			return false
		}
		host := make([]Vt_Page_State, VT_PAGE_TABLE_CAPACITY)
		for k in 0 ..< VT_PAGE_TABLE_CAPACITY {
			host[k] = Vt_Page_State{texture_id = VT_PAGE_STATE_INVALID}
		}
		state.page_tables[i] = Vulkan_Vt_Page_Table{device = table, host = host}

		bits, bits_ok := vulkan_create_buffer(
			vk.DeviceSize(residency_bytes),
			{.STORAGE_BUFFER, .TRANSFER_DST, .SHADER_DEVICE_ADDRESS},
			.GPU_ONLY,
		)
		if !bits_ok {
			log.errorf("[BF_GPU/VT] residency %d creation failed", i)
			vulkan_vt_stream_shutdown()
			return false
		}
		state.residency[i] = Vulkan_Vt_Residency{
			device = bits,
			host   = make([]u32, VT_RESIDENCY_WORD_CAPACITY),
		}
	}

	// Seed every slot's device copy from the zeroed/invalid host mirrors.
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		copies := [2]Vt_Copy {
			{
				dst = state.page_tables[i].device.buffer,
				src = rawptr(raw_data(state.page_tables[i].host)),
				size = table_bytes,
				dst_offset = 0,
			},
			{
				dst = state.residency[i].device.buffer,
				src = rawptr(raw_data(state.residency[i].host)),
				size = residency_bytes,
				dst_offset = 0,
			},
		}
		if !vulkan_vt_sync_copies(copies[:]) {
			log.errorf("[BF_GPU/VT] initial table upload %d failed", i)
			vulkan_vt_stream_shutdown()
			return false
		}
		state.page_tables[i].dirty = false
	}

	state.initialized = true
	log.info("[BF_GPU/VT] streamer ready (device-local page tables + residency bits)")
	return true
}

vulkan_vt_stream_shutdown :: proc() {
	state := &VULKAN_VT_STREAM
	for &table in state.page_tables {
		if table.device.buffer != {} do vulkan_destroy_buffer_now(&table.device)
		delete(table.host)
		table = {}
	}
	for &bits in state.residency {
		if bits.device.buffer != {} do vulkan_destroy_buffer_now(&bits.device)
		delete(bits.host)
		bits = {}
	}
	for src in state.owned_sources {
		delete(src.mip_chain)
		delete(src.mips)
	}
	delete(state.owned_sources)
	delete(state.texture_handles)
	delete(state.residency_info)
	vt_streamer_destroy(&state.streamer)
	state^ = {}
}

// vulkan_vt_sync_copies gathers every region into one staging buffer, records a
// copy per region into a scratch command buffer, and submits + waits so the
// device buffers are current before the frame records. A trailing barrier makes
// the writes visible to the shading stages.
vulkan_vt_sync_copies :: proc(copies: []Vt_Copy) -> bool {
	if len(copies) == 0 do return true
	total: u64
	for c in copies do total += c.size
	if total == 0 do return true

	staging_data := make([]u8, int(total), context.temp_allocator)
	offset: u64
	for c in copies {
		src := cast([^]u8)c.src
		copy(staging_data[int(offset):int(offset + c.size)], src[:int(c.size)])
		offset += c.size
	}

	staging, staging_alloc, staging_ok := vulkan_create_asset_staging_buffer(raw_data(staging_data), total)
	if !staging_ok do return false
	defer vulkan_destroy_staging_buffer(staging, staging_alloc)

	pool := vulkan_asset_upload_pool()
	if pool == {} do return false
	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(VULKAN_STATE.device, &alloc_info, &cmd) != .SUCCESS do return false
	defer vk.FreeCommandBuffers(VULKAN_STATE.device, pool, 1, &cmd)
	if !vulkan_begin_command_buffer(cmd) do return false

	offset = 0
	for c in copies {
		region := vk.BufferCopy {
			srcOffset = vk.DeviceSize(offset),
			dstOffset = vk.DeviceSize(c.dst_offset),
			size      = vk.DeviceSize(c.size),
		}
		vk.CmdCopyBuffer(cmd, staging, c.dst, 1, &region)
		offset += c.size
	}

	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.TRANSFER},
		srcAccessMask = {.TRANSFER_WRITE},
		dstStageMask  = {.ALL_COMMANDS},
		dstAccessMask = {.SHADER_READ},
	}
	dep := vk.DependencyInfo {
		sType                = .DEPENDENCY_INFO,
		memoryBarrierCount   = 1,
		pMemoryBarriers      = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)

	if !vulkan_end_command_buffer(cmd) do return false
	return vulkan_submit_graphics_and_wait(cmd)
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
		info = Vt_Residency_Info {
			base        = state.residency_next,
			words       = words,
			tiles_x     = tiles_x,
			dirty_slots = 0b111,
		}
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
		table.host[tex_index] = Vt_Page_State {
			texture_id     = u32(image_handle),
			width          = sparse.width,
			height         = sparse.height,
			lod_floor      = initial_floor,
			tile_size      = gran,
			mip_count      = sparse.mip_count,
			residency_base = info.base,
			tiles_x        = info.tiles_x,
		}
		table.dirty = true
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

// vulkan_vt_stream_pump binds + uploads this step's claimed mip-0 tiles, sets
// their residency bits in every host mirror, and copies this slot's dirty table
// and residency ranges to device memory. It runs while the slot is idle (the
// frame's timeline wait has completed).
vulkan_vt_stream_pump :: proc() -> int {
	state := &VULKAN_VT_STREAM
	if !state.initialized do return 0

	sync.mutex_lock(&state.mutex)
	defer sync.mutex_unlock(&state.mutex)

	uploads: [dynamic]Vt_Streamer_Upload
	defer delete(uploads)
	planned := vt_streamer_plan(&state.streamer, VT_STREAM_UPLOAD_CAP, &uploads)

	slot := int(VULKAN_STATE.frame_index)
	slot_bit := u32(1) << u32(slot)

	uploaded := 0
	for u in uploads {
		defer delete(u.data, state.streamer.allocator)
		handle, found := state.texture_handles[u.texture]
		if !found do continue
		img, ok := VULKAN_IMAGE_MAP[handle]
		if !ok || img == nil || img.sparse == nil do continue
		offset := img.sparse.mip0_base + vk.DeviceSize(u.memory_offset)
		if !vulkan_sparse_upload_tile(img, u.tile, offset, u.data) do continue

		// Mark the page resident in every slot's host mirror; pages are never
		// evicted, so the bits are monotonic.
		if info, known := state.residency_info[u.texture]; known && info.tiles_x > 0 {
			word, bit := vt_page_bit(info.tiles_x, u32(u.tile.x), u32(u.tile.y))
			for &res in state.residency {
				res.host[info.base + word] |= bit
			}
			info.dirty_slots = 0b111
			state.residency_info[u.texture] = info
		}
		uploaded += 1
	}

	// Fallback textures (residency buffer exhausted) use the whole-mip floor. It
	// only changes when the streamer newly completes mip 0, so this is rare.
	for tex_index, info in state.residency_info {
		if info.tiles_x > 0 do continue
		floor := u32(vt_streamer_lod_floor(&state.streamer, GPU_Texture_ID(tex_index)))
		for &table in state.page_tables {
			entry := &table.host[tex_index]
			if entry.texture_id != VT_PAGE_STATE_INVALID && entry.lod_floor != floor {
				entry.lod_floor = floor
				table.dirty = true
			}
		}
	}

	// Gather this slot's dirty device ranges.
	copies: [dynamic]Vt_Copy
	defer delete(copies)
	dirty_keys: [dynamic]GPU_Texture_ID
	defer delete(dirty_keys)

	if state.page_tables[slot].dirty {
		append(&copies, Vt_Copy {
			dst        = state.page_tables[slot].device.buffer,
			src        = rawptr(raw_data(state.page_tables[slot].host)),
			size       = u64(VT_PAGE_TABLE_CAPACITY * size_of(Vt_Page_State)),
			dst_offset = 0,
		})
	}
	for tex_index, info in state.residency_info {
		if info.tiles_x == 0 || (info.dirty_slots & slot_bit) == 0 do continue
		append(&dirty_keys, tex_index)
		append(&copies, Vt_Copy {
			dst        = state.residency[slot].device.buffer,
			src        = rawptr(&state.residency[slot].host[info.base]),
			size       = u64(info.words) * 4,
			dst_offset = u64(info.base) * 4,
		})
	}

	if len(copies) > 0 && vulkan_vt_sync_copies(copies[:]) {
		state.page_tables[slot].dirty = false
		for key in dirty_keys {
			info := state.residency_info[key]
			info.dirty_slots &~= slot_bit
			state.residency_info[key] = info
		}
	}

	if uploaded > 0 && state.pump_logs < 8 {
		state.pump_logs += 1
		fmt.printfln("[BF_GPU/VT] streamed %d tile(s) (planned %d)", uploaded, planned)
	}
	return uploaded
}
