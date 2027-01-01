// BF_GPU/tests_vt_streamer.odin
//
// Unit tests for the virtual-texture streamer planner: feedback ingestion with
// duplicate collapse, page claims, tile extraction from the retained mip chain,
// and the finest-resident-mip report the shader LOD clamp reads.

package BF_GPU

import "core:testing"
import formats "../../Shared/Asset_Formats"

// vt_streamer_test_source builds an 8x8 RGBA8 two-mip chain (256 + 64 bytes).
// The caller owns `chain` and `mips`.
vt_streamer_test_source :: proc() -> (src: Vt_Texture_Source, chain: []u8, mips: []formats.BTEX_Mip_Entry) {
	chain = make([]u8, 256 + 64)
	for i in 0 ..< len(chain) do chain[i] = u8(i)
	mips = make([]formats.BTEX_Mip_Entry, 2)
	mips[0] = {width = 8, height = 8, offset = 0,   size = 256}
	mips[1] = {width = 4, height = 4, offset = 256, size = 64}
	src = Vt_Texture_Source {
		mip_chain = chain,
		mips      = mips,
		header    = formats.BTEX_Header_Info {
			width     = 8,
			height    = 8,
			mip_count = 2,
			format    = formats.BTEX_FORMAT_RGBA8,
		},
	}
	return
}

@(test)
vt_streamer_ingests_dedupes_and_plans :: proc(t: ^testing.T) {
	src, chain, mips := vt_streamer_test_source()
	defer {
		delete(chain)
		delete(mips)
	}

	s: Vt_Streamer
	vt_streamer_init(&s, 16)
	defer vt_streamer_destroy(&s)
	vt_streamer_register_geometry(&s, GPU_Texture_ID(5), 4, 4, 8, 64)
	vt_streamer_set_source(&s, GPU_Texture_ID(5), src)

	// Three entries, one duplicate: only two unique requests are queued.
	fb := make([]u8, VT_FEEDBACK_HEADER_BYTES + 3 * size_of(Vt_Feedback_Entry))
	defer delete(fb)
	(^Vt_Feedback_Header)(raw_data(fb))^ = {count = 3, capacity = 64}
	entries := cast([^]Vt_Feedback_Entry)(raw_data(fb[VT_FEEDBACK_HEADER_BYTES:]))
	entries[0] = {texture = 5, mip = 0, x = 0, y = 0}
	entries[1] = {texture = 5, mip = 0, x = 0, y = 0}
	entries[2] = {texture = 5, mip = 0, x = 1, y = 0}

	testing.expect_value(t, vt_streamer_ingest_feedback(&s, fb), u32(2))

	uploads: [dynamic]Vt_Streamer_Upload
	defer {
		for u in uploads do delete(u.data)
		delete(uploads)
	}
	testing.expect_value(t, vt_streamer_plan(&s, 8, &uploads), u32(2))
	testing.expect_value(t, len(uploads), 2)
	for u in uploads {
		testing.expect_value(t, len(u.data), 64)
		testing.expect_value(t, u.memory_offset, u64(u.pool_index) * 64)
	}

	// Mip 1 is still unbound and mip 0 is missing two tiles, so nothing is fully
	// resident to clamp onto yet.
	testing.expect_value(t, vt_streamer_lod_floor(&s, GPU_Texture_ID(5)), u8(2))

	// Feed the remaining mip-0 tiles and the single mip-1 tile.
	fb2 := make([]u8, VT_FEEDBACK_HEADER_BYTES + 3 * size_of(Vt_Feedback_Entry))
	defer delete(fb2)
	(^Vt_Feedback_Header)(raw_data(fb2))^ = {count = 3, capacity = 64}
	e2 := cast([^]Vt_Feedback_Entry)(raw_data(fb2[VT_FEEDBACK_HEADER_BYTES:]))
	e2[0] = {texture = 5, mip = 0, x = 1, y = 1}
	e2[1] = {texture = 5, mip = 0, x = 0, y = 1}
	e2[2] = {texture = 5, mip = 1, x = 0, y = 0}
	vt_streamer_ingest_feedback(&s, fb2)

	uploads2: [dynamic]Vt_Streamer_Upload
	defer {
		for u in uploads2 do delete(u.data)
		delete(uploads2)
	}
	testing.expect_value(t, vt_streamer_plan(&s, 8, &uploads2), u32(3))
	testing.expect(t, vt_streamer_mip_resident(&s, GPU_Texture_ID(5), 1))
	testing.expect_value(t, vt_streamer_lod_floor(&s, GPU_Texture_ID(5)), u8(0))
}

// vt_streamer_lod_floor_falls_back_to_mip1_when_levels_above_zero_are_bound
// covers the streaming loader case: levels 1+ are uploaded up front, so the
// shader clamps to 1 until every mip-0 page has landed.
// vt_page_bit_maps_a_tile_to_its_residency_word_and_bit covers the shared
// host/shader bit layout (tiles_x columns, row-major index, word/bit split).
@(test)
vt_page_bit_maps_tile_index :: proc(t: ^testing.T) {
	word, bit := vt_page_bit(4, 0, 0)
	testing.expect_value(t, word, u32(0))
	testing.expect_value(t, bit, u32(1))

	word, bit = vt_page_bit(4, 3, 0)
	testing.expect_value(t, word, u32(0))
	testing.expect_value(t, bit, u32(0x8))

	// Row 8 of a 4-wide grid is tile index 32, the first bit of word 1.
	word, bit = vt_page_bit(4, 0, 8)
	testing.expect_value(t, word, u32(1))
	testing.expect_value(t, bit, u32(1))
}

@(test)
vt_streamer_lod_floor_uses_mip1_fallback :: proc(t: ^testing.T) {
	src, chain, mips := vt_streamer_test_source()
	defer {
		delete(chain)
		delete(mips)
	}

	s: Vt_Streamer
	vt_streamer_init(&s, 16)
	defer vt_streamer_destroy(&s)
	vt_streamer_register_geometry(&s, GPU_Texture_ID(3), 4, 4, 4, 64)
	vt_streamer_set_source(&s, GPU_Texture_ID(3), src)
	vt_streamer_set_levels_above_zero(&s, GPU_Texture_ID(3), true)

	// No mip-0 pages yet, but the loader bound the higher levels.
	testing.expect_value(t, vt_streamer_lod_floor(&s, GPU_Texture_ID(3)), u8(1))

	// Claim every mip-0 tile; now the floor drops to 0.
	fb := make([]u8, VT_FEEDBACK_HEADER_BYTES + 4 * size_of(Vt_Feedback_Entry))
	defer delete(fb)
	(^Vt_Feedback_Header)(raw_data(fb))^ = {count = 4, capacity = 64}
	e := cast([^]Vt_Feedback_Entry)(raw_data(fb[VT_FEEDBACK_HEADER_BYTES:]))
	e[0] = {texture = 3, mip = 0, x = 0, y = 0}
	e[1] = {texture = 3, mip = 0, x = 1, y = 0}
	e[2] = {texture = 3, mip = 0, x = 0, y = 1}
	e[3] = {texture = 3, mip = 0, x = 1, y = 1}
	vt_streamer_ingest_feedback(&s, fb)

	uploads: [dynamic]Vt_Streamer_Upload
	defer {
		for u in uploads do delete(u.data)
		delete(uploads)
	}
	testing.expect_value(t, vt_streamer_plan(&s, 8, &uploads), u32(4))
	testing.expect_value(t, vt_streamer_lod_floor(&s, GPU_Texture_ID(3)), u8(0))
}

@(test)
vt_streamer_pool_exhaustion_keeps_requests_queued :: proc(t: ^testing.T) {
	src, chain, mips := vt_streamer_test_source()
	defer {
		delete(chain)
		delete(mips)
	}

	s: Vt_Streamer
	vt_streamer_init(&s, 16)
	defer vt_streamer_destroy(&s)
	// Capacity of one tile only.
	vt_streamer_register_geometry(&s, GPU_Texture_ID(9), 4, 4, 1, 64)
	vt_streamer_set_source(&s, GPU_Texture_ID(9), src)

	fb := make([]u8, VT_FEEDBACK_HEADER_BYTES + 2 * size_of(Vt_Feedback_Entry))
	defer delete(fb)
	(^Vt_Feedback_Header)(raw_data(fb))^ = {count = 2, capacity = 64}
	entries := cast([^]Vt_Feedback_Entry)(raw_data(fb[VT_FEEDBACK_HEADER_BYTES:]))
	entries[0] = {texture = 9, mip = 0, x = 0, y = 0}
	entries[1] = {texture = 9, mip = 0, x = 1, y = 0}
	vt_streamer_ingest_feedback(&s, fb)

	uploads: [dynamic]Vt_Streamer_Upload
	defer {
		for u in uploads do delete(u.data)
		delete(uploads)
	}
	// Only one claim fits the single-tile pool; the second request must survive
	// the step rather than being dropped.
	testing.expect_value(t, vt_streamer_plan(&s, 8, &uploads), u32(1))
	testing.expect_value(t, len(s.requests.entries), 1)
}
