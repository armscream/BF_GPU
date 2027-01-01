// BF_GPU/Vt_Core.odin
//
// CPU-side virtual-texture residency model: page geometry over a packed .btex
// mip chain, a fixed-capacity physical tile-pool allocator, the GPU feedback
// contract, and the request queue the tile uploader drains under a per-frame
// cap. Everything here is pure so it is unit-tested without a device; the
// sparse image creation and tile binding live in Vk_Sparse.odin.

package BF_GPU

import formats "../../Shared/Asset_Formats"

// Vt_Tile addresses one page of a mip. x/y are tile indices, not texels.
Vt_Tile :: struct {
	mip: u8,
	x:   u16,
	y:   u16,
}

// Vt_Residency_Request is one feedback request resolved to a tile.
Vt_Residency_Request :: struct {
	texture: u32,
	tile:    Vt_Tile,
}

// ----------------------------------------------------------------------------
// Page geometry.
// ----------------------------------------------------------------------------

// vt_block_extent returns a format's block size in texels. RGBA8 blocks are
// 1x1; BC formats are 4x4.
vt_block_extent :: proc(format: u32) -> (w, h: u32) {
	switch format {
	case formats.BTEX_FORMAT_BC1, formats.BTEX_FORMAT_BC7, formats.BTEX_FORMAT_BC5:
		return 4, 4
	}
	return 1, 1
}

// vt_row_bytes returns a mip row's byte pitch for `format`.
vt_row_bytes :: proc(width, format: u32) -> u32 {
	bw, _ := vt_block_extent(format)
	bpb := formats.btex_bytes_per_block(format)
	return (width + bw - 1) / bw * bpb
}

// vt_tile_grid returns the tile counts along each axis for a mip. `tile_width`
// and `tile_height` are the sparse granularity in texels (format-derived, not
// assumed); compressed formats can report non-square pages.
vt_tile_grid :: proc(width, height, tile_width, tile_height: u32) -> (tx, ty: u32) {
	tw := max(tile_width, 1)
	th := max(tile_height, 1)
	return (width + tw - 1) / tw, (height + th - 1) / th
}

// vt_tile_count returns the number of tiles in a mip.
vt_tile_count :: proc(width, height, tile_width, tile_height: u32) -> u32 {
	tx, ty := vt_tile_grid(width, height, tile_width, tile_height)
	return tx * ty
}

// vt_tile_storage_size returns the tightly packed byte size of a tile, with the
// sub-rect clamped to the mip extent and rounded to whole blocks.
vt_tile_storage_size :: proc(
	entry: formats.BTEX_Mip_Entry,
	format: u32,
	tile: Vt_Tile,
	tile_width, tile_height: u32,
) -> u32 {
	bw, bh := vt_block_extent(format)
	bpb := formats.btex_bytes_per_block(format)
	tw := max(tile_width, 1)
	th := max(tile_height, 1)

	x0 := min(u32(tile.x) * tw, entry.width)
	y0 := min(u32(tile.y) * th, entry.height)
	x1 := min(x0 + tw, entry.width)
	y1 := min(y0 + th, entry.height)
	if x1 <= x0 || y1 <= y0 do return 0

	blocks_x := (x1 - x0 + bw - 1) / bw
	blocks_y := (y1 - y0 + bh - 1) / bh
	return blocks_x * blocks_y * bpb
}

// vt_tile_copy_out copies a tile from the packed mip chain into `dst` (tightly
// packed, no row padding). Returns the bytes written, or 0 when the tile or
// destination is invalid.
vt_tile_copy_out :: proc(
	view: ^formats.Btex_View,
	tile: Vt_Tile,
	tile_width, tile_height: u32,
	dst: []u8,
) -> u32 {
	mip := int(tile.mip)
	if view == nil || mip < 0 || mip >= len(view.mips) do return 0
	entry := view.mips[mip]
	format := view.header.format
	bw, bh := vt_block_extent(format)
	bpb := formats.btex_bytes_per_block(format)
	tw := max(tile_width, 1)
	th := max(tile_height, 1)

	x0 := min(u32(tile.x) * tw, entry.width)
	y0 := min(u32(tile.y) * th, entry.height)
	x1 := min(x0 + tw, entry.width)
	y1 := min(y0 + th, entry.height)
	if x1 <= x0 || y1 <= y0 do return 0

	blocks_x := (x1 - x0 + bw - 1) / bw
	blocks_y := (y1 - y0 + bh - 1) / bh
	row_bytes := blocks_x * bpb
	need := int(row_bytes * blocks_y)
	if len(dst) < need do return 0

	pitch := int(vt_row_bytes(entry.width, format))
	base_x := int((x0 / bw) * bpb + entry.offset)
	base_y := int(y0 / bh)

	for row in 0 ..< int(blocks_y) {
		src := (base_y + row) * pitch + base_x
		end := src + int(row_bytes)
		if src < 0 || end > len(view.mip_chain) do return 0
		copy(dst[row * int(row_bytes):], view.mip_chain[src:end])
	}
	return u32(need)
}

// ----------------------------------------------------------------------------
// Physical tile pool. `capacity` tiles are addressed by dense index; the
// Vulkan binding maps an index to a (memory block, offset) pair.
// ----------------------------------------------------------------------------

Vt_Tile_Pool :: struct {
	capacity: u32,
	free:     [dynamic]u32,
}

vt_pool_init :: proc(pool: ^Vt_Tile_Pool, capacity: u32, allocator := context.allocator) {
	pool.capacity = capacity
	pool.free = make([dynamic]u32, 0, capacity, allocator)
	// Fill in reverse so the first allocation hands out index 0.
	for i := int(capacity) - 1; i >= 0; i -= 1 {
		append(&pool.free, u32(i))
	}
}

vt_pool_destroy :: proc(pool: ^Vt_Tile_Pool) {
	delete(pool.free)
	pool^ = {}
}

vt_pool_used :: #force_inline proc(pool: ^Vt_Tile_Pool) -> u32 {
	return pool.capacity - u32(len(pool.free))
}

vt_pool_alloc :: proc(pool: ^Vt_Tile_Pool) -> (index: u32, ok: bool) {
	if pool == nil || len(pool.free) == 0 do return 0, false
	return pop(&pool.free), true
}

vt_pool_free :: proc(pool: ^Vt_Tile_Pool, index: u32) {
	if pool == nil || index >= pool.capacity do return
	append(&pool.free, index)
}

// ----------------------------------------------------------------------------
// GPU feedback contract. The material shaders append entries to an SSBO whose
// first block is Vt_Feedback_Header; a compute pass then compacts them into the
// request queue below. x/y hold tile indices, so 8K textures at 128-texel pages
// need at most 64.
// ----------------------------------------------------------------------------

VT_FEEDBACK_HEADER_BYTES :: 16

Vt_Feedback_Header :: struct #packed {
	count:    u32,
	capacity: u32,
	reserved: u64,
}
#assert(size_of(Vt_Feedback_Header) == VT_FEEDBACK_HEADER_BYTES)

Vt_Feedback_Entry :: struct #packed {
	texture: u32,
	mip:     u32,
	x:       u32,
	y:       u32,
}
#assert(size_of(Vt_Feedback_Entry) == 16)

vt_feedback_entry_offset :: #force_inline proc(index: u32) -> u64 {
	return u64(VT_FEEDBACK_HEADER_BYTES) + u64(index) * u64(size_of(Vt_Feedback_Entry))
}

// Vt_Page_State is the per-bindless-texture record the material shader reads
// before sampling: it identifies a streaming virtual texture and carries the
// geometry the shader needs to pick a mip-0 page plus the finest mip it may
// sample. Mirrors VtPageState in FrameGlobalContext.glsl. `texture_id` is
// VT_PAGE_STATE_INVALID for ordinary (non-virtual) textures.
Vt_Page_State :: struct {
	texture_id:     u32,
	width:          u32,
	height:         u32,
	lod_floor:      u32,
	tile_width:     u32,
	tile_height:    u32,
	mip_count:      u32,
	residency_base: u32,
	tiles_x:        u32,
}
#assert(size_of(Vt_Page_State) == 36)

VT_PAGE_STATE_INVALID :: u32(0xFFFFFFFF)

// vt_page_bit maps a mip-0 tile to the residency-buffer word and bit the host
// sets and the shader tests. `tiles_x` is the mip-0 page column count.
vt_page_bit :: #force_inline proc(tiles_x: u32, tile_x, tile_y: u32) -> (word, bit: u32) {
	index := tile_y * tiles_x + tile_x
	return index >> 5, u32(1) << (index & 31)
}

vt_feedback_to_request :: #force_inline proc(entry: Vt_Feedback_Entry) -> Vt_Residency_Request {
	return Vt_Residency_Request {
		texture = entry.texture,
		tile    = Vt_Tile { mip = u8(entry.mip), x = u16(entry.x), y = u16(entry.y) },
	}
}

// ----------------------------------------------------------------------------
// Residency uploader planner. One instance owns the physical pool for a single
// VT image (uniform tile size) and turns a step's candidate tiles into capped
// bind + upload work, skipping tiles that already have backing.
// ----------------------------------------------------------------------------

Vt_Upload_Work :: struct {
	tile:          Vt_Tile,
	pool_index:    u32,
	memory_offset: u64,
}

Vt_Tile_Residency :: struct {
	pool:       Vt_Tile_Pool,
	tile_bytes: u64,
	resident:   map[Vt_Tile]u32,
}

vt_residency_init :: proc(
	r: ^Vt_Tile_Residency,
	capacity: u32,
	tile_bytes: u64,
	allocator := context.allocator,
) {
	vt_pool_init(&r.pool, capacity, allocator)
	r.tile_bytes = tile_bytes
	r.resident = make(map[Vt_Tile]u32, capacity, allocator)
}

vt_residency_destroy :: proc(r: ^Vt_Tile_Residency) {
	vt_pool_destroy(&r.pool)
	delete(r.resident)
	r^ = {}
}

vt_residency_is_resident :: #force_inline proc(r: ^Vt_Tile_Residency, tile: Vt_Tile) -> bool {
	return tile in r.resident
}

// vt_residency_claim backs up to `cap` not-yet-resident tiles from `tiles` and
// appends their bind + upload work. Returns how many were newly claimed; the
// pool filling up ends the step early.
vt_residency_claim :: proc(
	r: ^Vt_Tile_Residency,
	tiles: []Vt_Tile,
	cap: u32,
	out: ^[dynamic]Vt_Upload_Work,
) -> u32 {
	claimed: u32
	for tile in tiles {
		if claimed >= cap do break
		if tile in r.resident do continue
		index, ok := vt_pool_alloc(&r.pool)
		if !ok do break
		r.resident[tile] = index
		append(out, Vt_Upload_Work {
			tile          = tile,
			pool_index    = index,
			memory_offset = u64(index) * r.tile_bytes,
		})
		claimed += 1
	}
	return claimed
}

// ----------------------------------------------------------------------------
// Request queue: deduplicated, bounded, drained a capped number at a time.
// ----------------------------------------------------------------------------

Vt_Request_Queue :: struct {
	entries: [dynamic]Vt_Residency_Request,
	pending: map[Vt_Residency_Request]bool,
	cap:     u32,
}

vt_requests_init :: proc(q: ^Vt_Request_Queue, cap: u32, allocator := context.allocator) {
	q.cap = cap
	q.entries = make([dynamic]Vt_Residency_Request, 0, cap, allocator)
	q.pending = make(map[Vt_Residency_Request]bool, cap, allocator)
}

vt_requests_destroy :: proc(q: ^Vt_Request_Queue) {
	delete(q.entries)
	delete(q.pending)
	q^ = {}
}

vt_requests_reset :: proc(q: ^Vt_Request_Queue) {
	clear(&q.entries)
	clear(&q.pending)
}

// vt_requests_push appends a request unless it is already queued or the queue is
// full. Returns true when the request was accepted.
vt_requests_push :: proc(q: ^Vt_Request_Queue, req: Vt_Residency_Request) -> bool {
	if q == nil || len(q.entries) >= int(q.cap) do return false
	if req in q.pending do return false
	q.pending[req] = true
	append(&q.entries, req)
	return true
}

// vt_requests_take moves up to `max` queued requests into `out`, leaving the
// rest queued for the next step. Returns how many were taken.
vt_requests_take :: proc(
	q: ^Vt_Request_Queue,
	out: ^[dynamic]Vt_Residency_Request,
	max_count: u32,
) -> u32 {
	if q == nil || out == nil do return 0
	n := min(int(max_count), len(q.entries))
	if n <= 0 do return 0
	for i in 0 ..< n {
		req := q.entries[i]
		append(out, req)
		delete_key(&q.pending, req)
	}
	if n > 0 {
		remaining := len(q.entries) - n
		for i in 0 ..< remaining do q.entries[i] = q.entries[i + n]
		resize(&q.entries, remaining)
	}
	return u32(n)
}
