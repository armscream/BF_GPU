// BF_GPU/Vk_Vt_Stream.odin
//
// Device-side driver for the virtual-texture streaming loop. It owns the CPU
// streamer (Vt_Streamer), the per-frame device-local page table the material
// shaders read (Vt_Page_State[]), the page-residency bits, and the register /
// feedback-ingest / tile upload pump. Streaming is on by default and only runs
// when the device exposes the sparse path; set BF_GPU_VT_STREAM=0 to keep the
// bind-all path.
//
// The page table and residency bits are read per fragment, so they live in
// device-local memory. Each frame slot has its own copy. The pump batches every
// sparse bind into one vkQueueBindSparse, stages the tile bytes and dirty table
// ranges into that slot's staging buffer, and the frame's existing upload pass
// records the copies -- no per-tile or per-table submit.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:os"
import "core:sync"
import formats "../../Shared/Asset_Formats"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Tile uploads performed per frame.
VT_STREAM_UPLOAD_CAP :: 16

// One page-table entry per bindless texture slot, so a shader can index by the
// slot it already has in the material's packed texture word.
VT_PAGE_TABLE_CAPACITY :: DESCRIPTOR_BINDLESS_TEXTURES_MAX

// Residency words for the mip-0 page bitmasks. One word covers 32 pages; 4 MiB
// holds 8192 textures at the 4096-page maximum (a 4096 px texture at 64 px
// granularity), so no texture runs out of room in practice.
VT_RESIDENCY_WORD_CAPACITY :: 1 << 20

// Per-slot staging buffer. Holds a full page table (288 KiB), a frame of tile
// bytes (16 x 64 KiB pages) and the dirty residency ranges. Residency that does
// not fit stays dirty and uploads on a later frame.
VT_STAGE_BYTES :: 1 << 20

// Vt_Sync_Copy is one host-pointer buffer copy, used only for the one-time
// initial seeding of the device-local tables.
Vt_Sync_Copy :: struct {
	dst:        vk.Buffer,
	src:        rawptr,
	size:       u64,
	dst_offset: u64,
}

// Vt_Staged_Copy is one buffer copy recorded in the frame upload pass; the
// source bytes already sit at `staging_offset` in the slot's staging buffer.
Vt_Staged_Copy :: struct {
	dst:            vk.Buffer,
	staging_offset: u64,
	size:           u64,
	dst_offset:     u64,
}

// Vt_Tile_Copy is one mip-0 page copy recorded in the frame upload pass.
Vt_Tile_Copy :: struct {
	image:          vk.Image,
	aspect:         vk.ImageAspectFlags,
	level:          u32,
	x0, y0:         u32,
	ew, eh:         u32,
	staging_offset: u64,
}

// Vt_Transition is one image subresource layout transition bracketing a batch of
// tile copies. `first` selects UNDEFINED as the source layout.
Vt_Transition :: struct {
	image:  vk.Image,
	aspect: vk.ImageAspectFlags,
	level:  u32,
	first:  bool,
}

Vt_Frame_Pending :: struct {
	buffer_copies: [dynamic]Vt_Staged_Copy,
	tile_copies:   [dynamic]Vt_Tile_Copy,
	transitions:   [dynamic]Vt_Transition,
	dirty_keys:    [dynamic]GPU_Texture_ID,
}

// Vt_Bind_Accum collects one image's sparse page binds for the batched submit.
@(private)
Vt_Bind_Accum :: struct {
	image:  vk.Image,
	aspect: vk.ImageAspectFlags,
	binds:  [dynamic]vk.SparseImageMemoryBind,
}

// Vt_Resolved_Tile is one planned upload resolved to an image and page rect.
@(private)
Vt_Resolved_Tile :: struct {
	image:   vk.Image,
	sparse:  ^Sparse_Image,
	aspect:  vk.ImageAspectFlags,
	level:   u32,
	x0, y0:  u32,
	ew, eh:  u32,
	data:    []u8,
	texture: GPU_Texture_ID,
	tile:    Vt_Tile,
}

Vulkan_Vt_Stage :: struct {
	buffer: Vulkan_Buffer,
	mapped: [^]u8,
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
	staging:     [MAX_FRAMES_IN_FLIGHT]Vulkan_Vt_Stage,
	pending:     Vt_Frame_Pending,
	// Timeline signalled by each batched vkQueueBindSparse. The frame submission
	// that records the page copies waits on `pending_bind_value`, so the CPU
	// never blocks on the bind.
	bind_timeline:      vk.Semaphore,
	bind_timeline_value: u64,
	pending_bind_value:  u64,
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

// vulkan_vt_stream_enabled reports whether the streaming path is requested.
// Read once so the loader, renderer and shader-facing table agree. Streaming is
// on by default; set BF_GPU_VT_STREAM=0 (or off/false) to fall back to bind-all.
vulkan_vt_stream_enabled :: proc() -> bool {
	if !VT_STREAM_FLAG_INIT {
		VT_STREAM_FLAG_INIT = true
		value, ok := os.lookup_env_alloc("BF_GPU_VT_STREAM", context.temp_allocator)
		disabled := ok && (value == "0" || value == "off" || value == "false")
		VT_STREAM_FLAG = !disabled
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

// vulkan_vt_bind_wait returns the bind timeline and the value the next frame
// submission must wait on (0 when this frame bound no pages).
vulkan_vt_bind_wait :: proc() -> (sem: vk.Semaphore, value: u64) {
	state := &VULKAN_VT_STREAM
	if !state.initialized do return {}, 0
	return state.bind_timeline, state.pending_bind_value
}

// vulkan_vt_stream_init creates the device-local page tables, residency bits,
// staging buffers and host mirrors, then pushes the initial contents so the
// shader never reads uninitialized device memory. Failure is non-fatal: the
// shader path stays off because the published addresses stay zero.
vulkan_vt_stream_init :: proc() -> bool {
	if !vulkan_vt_stream_enabled() do return false
	state := &VULKAN_VT_STREAM
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.allocator == nil do return false

	vt_streamer_init(&state.streamer, VT_FEEDBACK_CAPACITY)
	state.owned_sources = make([dynamic]Vt_Texture_Source)
	state.texture_handles = make(map[GPU_Texture_ID]Gpu_Image_Handle, 16)
	state.residency_info = make(map[GPU_Texture_ID]Vt_Residency_Info, 16)
	state.pending.buffer_copies = make([dynamic]Vt_Staged_Copy, 0, 32)
	state.pending.tile_copies = make([dynamic]Vt_Tile_Copy, 0, VT_STREAM_UPLOAD_CAP)
	state.pending.transitions = make([dynamic]Vt_Transition, 0, 8)
	state.pending.dirty_keys = make([dynamic]GPU_Texture_ID, 0, 16)

	sem_type := vk.SemaphoreTypeCreateInfo {
		sType         = .SEMAPHORE_TYPE_CREATE_INFO,
		semaphoreType = .TIMELINE,
		initialValue  = 0,
	}
	sem_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
		pNext = &sem_type,
	}
	if vk.CreateSemaphore(BF_GPU_STATE.vulkan.device, &sem_info, nil, &state.bind_timeline) != .SUCCESS {
		log.error("[BF_GPU/VT] bind timeline creation failed")
		vulkan_vt_stream_shutdown()
		return false
	}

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

		stage_buf, stage_ok := vulkan_create_buffer(
			vk.DeviceSize(VT_STAGE_BYTES),
			{.TRANSFER_SRC},
			.CPU_ONLY,
		)
		if !stage_ok {
			log.errorf("[BF_GPU/VT] staging %d creation failed", i)
			vulkan_vt_stream_shutdown()
			return false
		}
		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, stage_buf.allocation, &mapped) != .SUCCESS || mapped == nil {
			log.errorf("[BF_GPU/VT] staging %d map failed", i)
			vulkan_destroy_buffer_now(&stage_buf)
			vulkan_vt_stream_shutdown()
			return false
		}
		state.staging[i] = Vulkan_Vt_Stage{buffer = stage_buf, mapped = cast([^]u8)mapped}
	}

	// Seed every slot's device copy from the zeroed/invalid host mirrors.
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		copies := [2]Vt_Sync_Copy {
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
	for &stage in state.staging {
		if stage.mapped != nil && stage.buffer.allocation != nil && BF_GPU_STATE.vulkan.allocator != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, stage.buffer.allocation)
		}
		if stage.buffer.buffer != {} do vulkan_destroy_buffer_now(&stage.buffer)
		stage = {}
	}
	delete(state.pending.buffer_copies)
	delete(state.pending.tile_copies)
	delete(state.pending.transitions)
	delete(state.pending.dirty_keys)
	if state.bind_timeline != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, state.bind_timeline, nil)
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
// copy per region into a scratch command buffer, and submits + waits. Used only
// to seed the device-local tables once at startup.
vulkan_vt_sync_copies :: proc(copies: []Vt_Sync_Copy) -> bool {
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
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS do return false
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)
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
	vulkan_vt_write_barrier(cmd)

	if !vulkan_end_command_buffer(cmd) do return false
	return vulkan_submit_graphics_and_wait(cmd)
}

@(private)
vulkan_vt_write_barrier :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.TRANSFER},
		srcAccessMask = {.TRANSFER_WRITE},
		dstStageMask  = {.ALL_COMMANDS},
		dstAccessMask = {.SHADER_READ},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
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

	gran_w := sparse.granularity.width
	gran_h := sparse.granularity.height
	tile_bytes := u64(vulkan_sparse_tile_bytes(sparse))
	tiles_x, _ := vt_tile_grid(sparse.width, sparse.height, gran_w, gran_h)

	sync.mutex_lock(&state.mutex)
	defer sync.mutex_unlock(&state.mutex)

	key := GPU_Texture_ID(tex_index)
	vt_streamer_register_geometry(&state.streamer, key, gran_w, gran_h, sparse.mip0_tiles, tile_bytes)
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
			tile_width     = gran_w,
			tile_height    = gran_h,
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

// vulkan_vt_stream_pump plans this step's mip-0 tiles, binds every page in one
// vkQueueBindSparse, stages the tile bytes and dirty table ranges into the
// current slot's staging buffer, and queues the copies for the frame's upload
// pass. It runs after image acquire and before recording, while the slot is idle.
vulkan_vt_stream_pump :: proc() -> int {
	state := &VULKAN_VT_STREAM
	if !state.initialized do return 0

	sync.mutex_lock(&state.mutex)
	defer sync.mutex_unlock(&state.mutex)

	clear(&state.pending.buffer_copies)
	clear(&state.pending.tile_copies)
	clear(&state.pending.transitions)
	clear(&state.pending.dirty_keys)
	state.pending_bind_value = 0

	uploads: [dynamic]Vt_Streamer_Upload
	defer delete(uploads)
	planned := vt_streamer_plan(&state.streamer, VT_STREAM_UPLOAD_CAP, &uploads)

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	slot_bit := u32(1) << u32(slot)
	stage := &state.staging[slot]

	// Resolve each tile to its image and build the sparse-bind group.
	groups: [dynamic]Vt_Bind_Accum
	defer {
		for &g in groups do delete(g.binds)
		delete(groups)
	}
	resolved: [dynamic]Vt_Resolved_Tile
	defer delete(resolved)

	for u in uploads {
		handle, found := state.texture_handles[u.texture]
		if !found do continue
		img, ok := VULKAN_IMAGE_MAP[handle]
		if !ok || img == nil || img.sparse == nil do continue
		sparse := img.sparse
		offset := sparse.mip0_base + vk.DeviceSize(u.memory_offset)

		level := u32(u.tile.mip)
		mw := max(sparse.width >> level, 1)
		mh := max(sparse.height >> level, 1)
		x0 := u32(u.tile.x) * sparse.granularity.width
		y0 := u32(u.tile.y) * sparse.granularity.height
		if x0 >= mw || y0 >= mh do continue
		ew := min(sparse.granularity.width, mw - x0)
		eh := min(sparse.granularity.height, mh - y0)

		gi := -1
		for &g, i in groups {
			if g.image == sparse.image {
				gi = i
				break
			}
		}
		if gi < 0 {
			append(&groups, Vt_Bind_Accum{image = sparse.image, aspect = sparse.aspect})
			gi = len(groups) - 1
		}
		append(&groups[gi].binds, vk.SparseImageMemoryBind {
			subresource  = {aspectMask = sparse.aspect, mipLevel = level, arrayLayer = 0},
			offset       = {i32(x0), i32(y0), 0},
			extent       = {ew, eh, 1},
			memory       = sparse.memory,
			memoryOffset = offset,
		})
		append(&resolved, Vt_Resolved_Tile {
			image   = sparse.image,
			sparse  = sparse,
			aspect  = sparse.aspect,
			level   = level,
			x0      = x0,
			y0      = y0,
			ew      = ew,
			eh      = eh,
			data    = u.data,
			texture = u.texture,
			tile    = u.tile,
		})
	}

	if len(resolved) > 0 {
		bind_groups := make([]Vt_Bind_Group, len(groups), context.temp_allocator)
		for g, i in groups {
			bind_groups[i] = Vt_Bind_Group{image = g.image, binds = g.binds[:]}
		}
		state.bind_timeline_value += 1
		bind_value := state.bind_timeline_value
		if vulkan_sparse_bind_tiles(bind_groups, state.bind_timeline, bind_value) {
			state.pending_bind_value = bind_value
		} else {
			state.bind_timeline_value -= 1
			log.error("[BF_GPU/VT] batched sparse bind failed; skipping this frame's tiles")
			clear(&resolved)
		}
	}

	// Transitions are per (image, level); the first one for a level starts at
	// UNDEFINED because the loader bound only the levels above zero.
	for r in resolved {
		found := false
		for &tr in state.pending.transitions {
			if tr.image == r.image && tr.level == r.level {
				found = true
				break
			}
		}
		if !found {
			first := !r.sparse.mip_layout_init[r.level]
			if first do r.sparse.mip_layout_init[r.level] = true
			append(&state.pending.transitions, Vt_Transition {
				image  = r.image,
				aspect = r.aspect,
				level  = r.level,
				first  = first,
			})
		}
	}

	// Fallback textures (residency buffer exhausted) use the whole-mip floor.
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

	stage_offset: u64 = 0
	stage_bytes := u64(VT_STAGE_BYTES)

	// Page table first: it always has to fit.
	if state.page_tables[slot].dirty {
		table_bytes := u64(VT_PAGE_TABLE_CAPACITY * size_of(Vt_Page_State))
		src := cast([^]u8)raw_data(state.page_tables[slot].host)
		copy(stage.mapped[int(stage_offset):int(stage_offset + table_bytes)], src[:int(table_bytes)])
		append(&state.pending.buffer_copies, Vt_Staged_Copy {
			dst            = state.page_tables[slot].device.buffer,
			staging_offset = stage_offset,
			size           = table_bytes,
			dst_offset     = 0,
		})
		stage_offset += table_bytes
	}

	// Tile bytes.
	uploaded := 0
	for r in resolved {
		size := u64(len(r.data))
		if size == 0 || stage_offset + size > stage_bytes do continue
		copy(stage.mapped[int(stage_offset):int(stage_offset + size)], r.data)
		append(&state.pending.tile_copies, Vt_Tile_Copy {
			image          = r.image,
			aspect         = r.aspect,
			level          = r.level,
			x0             = r.x0,
			y0             = r.y0,
			ew             = r.ew,
			eh             = r.eh,
			staging_offset = stage_offset,
		})
		stage_offset += size
		uploaded += 1

		if info, known := state.residency_info[r.texture]; known && info.tiles_x > 0 {
			word, bit := vt_page_bit(info.tiles_x, u32(r.tile.x), u32(r.tile.y))
			for &res in state.residency {
				res.host[info.base + word] |= bit
			}
			info.dirty_slots = 0b111
			state.residency_info[r.texture] = info
		}
	}

	// Dirty residency ranges, as many as fit this frame.
	for tex_index, info in state.residency_info {
		if info.tiles_x == 0 || (info.dirty_slots & slot_bit) == 0 do continue
		size := u64(info.words) * 4
		if stage_offset + size > stage_bytes do continue
		src := cast([^]u8)raw_data(state.residency[slot].host[info.base:])
		copy(stage.mapped[int(stage_offset):int(stage_offset + size)], src[:int(size)])
		append(&state.pending.buffer_copies, Vt_Staged_Copy {
			dst            = state.residency[slot].device.buffer,
			staging_offset = stage_offset,
			size           = size,
			dst_offset     = u64(info.base) * 4,
		})
		append(&state.pending.dirty_keys, tex_index)
		stage_offset += size
	}

	// Data slices are staged; release them.
	for u in uploads do delete(u.data, state.streamer.allocator)

	if uploaded > 0 && state.pump_logs < 8 {
		state.pump_logs += 1
		fmt.printfln("[BF_GPU/VT] staged %d tile(s) (planned %d)", uploaded, planned)
	}
	return uploaded
}

// vulkan_vt_record_frame_uploads records the pump's staged tile and buffer copies
// into the frame's existing upload pass, so nothing is submitted separately.
vulkan_vt_record_frame_uploads :: proc(cmd: vk.CommandBuffer) {
	state := &VULKAN_VT_STREAM
	if !state.initialized do return
	pending := &state.pending
	if len(pending.transitions) == 0 && len(pending.tile_copies) == 0 && len(pending.buffer_copies) == 0 {
		return
	}
	sync.mutex_lock(&state.mutex)
	defer sync.mutex_unlock(&state.mutex)
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	stage := state.staging[slot].buffer.buffer

	for tr in pending.transitions {
		vulkan_image_barrier(
			cmd, tr.image,
			tr.first ? vk.PipelineStageFlags2{.TOP_OF_PIPE} : vk.PipelineStageFlags2{.ALL_COMMANDS},
			{},
			{.COPY}, {.TRANSFER_WRITE},
			tr.first ? vk.ImageLayout.UNDEFINED : vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL,
			.TRANSFER_DST_OPTIMAL,
			tr.aspect, tr.level, 1,
		)
	}
	for tc in pending.tile_copies {
		region := vk.BufferImageCopy {
			bufferOffset     = vk.DeviceSize(tc.staging_offset),
			bufferRowLength  = 0,
			bufferImageHeight = 0,
			imageSubresource = {aspectMask = tc.aspect, mipLevel = tc.level, baseArrayLayer = 0, layerCount = 1},
			imageOffset      = {i32(tc.x0), i32(tc.y0), 0},
			imageExtent      = {tc.ew, tc.eh, 1},
		}
		vk.CmdCopyBufferToImage(cmd, stage, tc.image, .TRANSFER_DST_OPTIMAL, 1, &region)
	}
	for tr in pending.transitions {
		vulkan_image_barrier(
			cmd, tr.image,
			{.COPY}, {.TRANSFER_WRITE}, {.ALL_COMMANDS}, {.SHADER_READ},
			.TRANSFER_DST_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL,
			tr.aspect, tr.level, 1,
		)
	}

	for bc in pending.buffer_copies {
		region := vk.BufferCopy {
			srcOffset = vk.DeviceSize(bc.staging_offset),
			dstOffset = vk.DeviceSize(bc.dst_offset),
			size      = vk.DeviceSize(bc.size),
		}
		vk.CmdCopyBuffer(cmd, stage, bc.dst, 1, &region)
	}
	if len(pending.buffer_copies) > 0 do vulkan_vt_write_barrier(cmd)

	// The copies are now in the frame command buffer; the host dirty flags move
	// with them. The staging buffer is not reused until this slot cycles, after
	// its submission completed.
	state.page_tables[slot].dirty = false
	slot_bit := u32(1) << u32(slot)
	for key in pending.dirty_keys {
		info := state.residency_info[key]
		info.dirty_slots &~= slot_bit
		state.residency_info[key] = info
	}
	clear(&pending.transitions)
	clear(&pending.tile_copies)
	clear(&pending.buffer_copies)
	clear(&pending.dirty_keys)
}
