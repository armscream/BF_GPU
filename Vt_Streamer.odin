// BF_GPU/Vt_Streamer.odin
//
// Virtual-texture streaming orchestration above the pure Vt_Core planner: it
// owns per-texture residency pools, ingests the shader feedback buffer, claims
// page requests under a per-step cap, extracts the tile bytes from the retained
// cooked mip chain, and reports the finest resident mip so the material shader
// can clamp its LOD until higher detail streams in.
//
// The device bind + copy is performed by the caller from the produced
// Vt_Streamer_Upload list (vulkan_sparse_bind_tile + a staging blit); keeping
// that out of here keeps the planner unit-testable without a device.

package BF_GPU

import "base:runtime"
import formats "../../Shared/Asset_Formats"

// Vt_Texture_Source is the retained cooked mip chain a tile uploader copies
// from. The asset loader owns the backing bytes; the streamer only borrows them.
Vt_Texture_Source :: struct {
	mip_chain: []u8,
	mips:      []formats.BTEX_Mip_Entry,
	header:    formats.BTEX_Header_Info,
}

// Vt_Stream_Texture is one virtual texture's residency state plus its page
// geometry and mip source.
Vt_Stream_Texture :: struct {
	source:      Vt_Texture_Source,
	tile_width:  u32,
	tile_height: u32,
	residency:   Vt_Tile_Residency,
	// True when every level above mip 0 is bound and uploaded up front, so the
	// shader can clamp to mip 1 while mip-0 pages stream in.
	levels_above_zero: bool,
}

// Vt_Streamer_Upload is one claimed tile ready to bind + copy: `data` holds the
// tightly packed tile bytes, `memory_offset` is where the spare-image bind must
// point inside the texture's tile pool.
Vt_Streamer_Upload :: struct {
	texture:       GPU_Texture_ID,
	tile:          Vt_Tile,
	pool_index:    u32,
	memory_offset: u64,
	data:          []u8,
}

Vt_Streamer :: struct {
	textures:  map[GPU_Texture_ID]Vt_Stream_Texture,
	requests:  Vt_Request_Queue,
	allocator: runtime.Allocator,
}

vt_streamer_init :: proc(
	s: ^Vt_Streamer,
	request_cap: u32,
	allocator := context.allocator,
) {
	s.allocator = allocator
	s.textures = make(map[GPU_Texture_ID]Vt_Stream_Texture, 16, allocator)
	vt_requests_init(&s.requests, request_cap, allocator)
}

vt_streamer_destroy :: proc(s: ^Vt_Streamer) {
	for _, &t in s.textures {
		vt_residency_destroy(&t.residency)
	}
	delete(s.textures)
	vt_requests_destroy(&s.requests)
	s^ = {}
}

// vt_streamer_register_geometry sizes a texture's residency pool. `tile_bytes`
// is the format-derived size of one full page; the executor binds at
// pool_index * tile_bytes.
vt_streamer_register_geometry :: proc(
	s: ^Vt_Streamer,
	texture: GPU_Texture_ID,
	tile_width: u32,
	tile_height: u32,
	pool_capacity: u32,
	tile_bytes: u64,
) {
	state := Vt_Stream_Texture {
		tile_width  = tile_width,
		tile_height = tile_height,
	}
	vt_residency_init(&state.residency, pool_capacity, tile_bytes, s.allocator)
	s.textures[texture] = state
}

// vt_streamer_set_levels_above_zero records that the image was loaded with its
// non-zero mip levels already resident. The LOD floor then falls back to mip 1
// instead of reporting the whole chain unusable while mip 0 streams.
vt_streamer_set_levels_above_zero :: proc(
	s: ^Vt_Streamer,
	texture: GPU_Texture_ID,
	resident: bool,
) {
	if state, ok := s.textures[texture]; ok {
		state.levels_above_zero = resident
		s.textures[texture] = state
	}
}

// vt_streamer_set_source attaches the retained mip chain used to fill tiles.
vt_streamer_set_source :: proc(
	s: ^Vt_Streamer,
	texture: GPU_Texture_ID,
	source: Vt_Texture_Source,
) {
	if state, ok := s.textures[texture]; ok {
		state.source = source
		s.textures[texture] = state
	}
}

// vt_streamer_ingest_feedback parses a feedback buffer (Vt_Feedback_Header
// followed by Vt_Feedback_Entry[count]) and enqueues each request, dropping
// duplicates and unknown textures. Returns the number newly queued.
vt_streamer_ingest_feedback :: proc(s: ^Vt_Streamer, feedback: []u8) -> u32 {
	if len(feedback) < VT_FEEDBACK_HEADER_BYTES do return 0
	header := (^Vt_Feedback_Header)(raw_data(feedback))
	count := int(min(header.count, header.capacity))
	max_entries := (len(feedback) - VT_FEEDBACK_HEADER_BYTES) / size_of(Vt_Feedback_Entry)
	count = min(count, max_entries)

	queued: u32
	entries := cast([^]Vt_Feedback_Entry)(raw_data(feedback[VT_FEEDBACK_HEADER_BYTES:]))
	for i in 0 ..< count {
		req := vt_feedback_to_request(entries[i])
		if _, known := s.textures[GPU_Texture_ID(req.texture)]; !known do continue
		if vt_requests_push(&s.requests, req) do queued += 1
	}
	return queued
}

// vt_stream_requests_pop_head removes the front request and its pending marker.
@(private)
vt_stream_requests_pop_head :: proc(s: ^Vt_Streamer) -> Vt_Residency_Request {
	req := s.requests.entries[0]
	remaining := len(s.requests.entries) - 1
	for i in 0 ..< remaining do s.requests.entries[i] = s.requests.entries[i + 1]
	resize(&s.requests.entries, remaining)
	delete_key(&s.requests.pending, req)
	return req
}

// vt_streamer_plan drains up to `cap` queued requests, claims each tile from its
// texture's pool, extracts the tile bytes, and appends ready uploads to `out`.
// Uploads own their `data`; the caller deletes it after the blit is recorded.
// A request whose tile cannot be claimed (pool full) stays queued for a later
// step; it is only dropped once its tile is resident or unrecoverable.
vt_streamer_plan :: proc(
	s: ^Vt_Streamer,
	cap: u32,
	out: ^[dynamic]Vt_Streamer_Upload,
) -> u32 {
	if s == nil || out == nil || cap == 0 do return 0

	taken := 0
	claimed: u32
	for taken < int(cap) && len(s.requests.entries) > 0 {
		req := s.requests.entries[0]
		key := GPU_Texture_ID(req.texture)
		state, ok := s.textures[key]
		if !ok {
			_ = vt_stream_requests_pop_head(s)
			taken += 1
			continue
		}

		work: [dynamic]Vt_Upload_Work
		if vt_residency_claim(&state.residency, []Vt_Tile{req.tile}, 1, &work) == 0 {
			delete(work)
			// Pool exhausted for this texture: stop and leave the rest queued.
			break
		}
		// Persist the pool / resident mutation (dynamic-array length changes are
		// local to the value copy above).
		s.textures[key] = state
		_ = vt_stream_requests_pop_head(s)
		taken += 1
		w := work[0]
		delete(work)

		size := vt_tile_storage_size(
			state.source.mips[req.tile.mip], state.source.header.format, req.tile,
			state.tile_width, state.tile_height,
		)
		if size == 0 do continue
		data := make([]u8, size, s.allocator)
		view := formats.Btex_View {
			header = state.source.header,
			mips   = state.source.mips,
			mip_chain = state.source.mip_chain,
		}
		if vt_tile_copy_out(&view, req.tile, state.tile_width, state.tile_height, data) == 0 {
			delete(data, s.allocator)
			continue
		}
		append(out, Vt_Streamer_Upload {
			texture       = GPU_Texture_ID(req.texture),
			tile          = w.tile,
			pool_index    = w.pool_index,
			memory_offset = w.memory_offset,
			data          = data,
		})
		claimed += 1
	}
	return claimed
}

// vt_streamer_mip_resident reports whether every page of `mip` already has
// backing, so the shader may sample that level without holes.
vt_streamer_mip_resident :: proc(s: ^Vt_Streamer, texture: GPU_Texture_ID, mip: u8) -> bool {
	state, ok := s.textures[texture]
	if !ok do return false
	h := state.source.header
	if int(mip) >= int(h.mip_count) do return false
	w := max(h.width >> u32(mip), 1)
	hh := max(h.height >> u32(mip), 1)
	tx, ty := vt_tile_grid(w, hh, state.tile_width, state.tile_height)
	for y in 0 ..< ty {
		for x in 0 ..< tx {
			if !vt_residency_is_resident(&state.residency, Vt_Tile{mip = mip, x = u16(x), y = u16(y)}) {
				return false
			}
		}
	}
	return true
}

// vt_streamer_lod_floor returns the finest mip that is safe to sample fully.
// Mip 0 counts as safe only once every one of its pages is resident; otherwise
// the floor is 1 when the loader bound the levels above zero, and `mip_count`
// when nothing usable is bound. The material shader clamps its sampled LOD to
// at least this level so it never reads an unbound page while detail streams.
vt_streamer_lod_floor :: proc(s: ^Vt_Streamer, texture: GPU_Texture_ID) -> u8 {
	state, ok := s.textures[texture]
	if !ok do return 0
	h := state.source.header
	if h.mip_count <= 1 do return 0
	if vt_streamer_mip_resident(s, texture, 0) do return 0
	if state.levels_above_zero do return 1
	return u8(h.mip_count)
}
