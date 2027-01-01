// BF_GPU/tests_texture_stream.odin
//
// CPU-only texture streaming tests: the reduced-mip selector must drop the
// fewest top levels so the remaining tail fits the step budget, and fall back to
// a single level rather than returning an invalid range.

package BF_GPU

import "core:testing"
import formats "../../Shared/Asset_Formats"

@(test)
choose_reduced_mip_start_drops_top_levels_to_fit :: proc(t: ^testing.T) {
	// RGBA8 8x8 with four levels: 256 + 64 + 16 + 4 = 340 bytes.
	view := formats.Btex_View {
		header = formats.BTEX_Header_Info {width = 8, height = 8, mip_count = 4},
		mips = []formats.BTEX_Mip_Entry{{size = 256}, {size = 64}, {size = 16}, {size = 4}},
	}
	testing.expect_value(t, choose_reduced_mip_start(&view, 340), 0) // full chain fits
	testing.expect_value(t, choose_reduced_mip_start(&view, 84), 1)  // drop the 8x8 level
	testing.expect_value(t, choose_reduced_mip_start(&view, 19), 3)  // only the 1x1 level fits
	testing.expect_value(t, choose_reduced_mip_start(&view, 3), 3)   // nothing fits: keep 1x1
	testing.expect_value(t, choose_reduced_mip_start(&view, 0), 0)   // unbounded, do not reduce
}

@(test)
material_pack_flags_carries_virtual_texture :: proc(t: ^testing.T) {
	with_vt := material_pack_flags(false, false, false, false, true)
	testing.expect(t, with_vt & MATERIAL_FLAG_VIRTUAL_TEXTURE != 0)
	plain := material_pack_flags(false, false, false, false, false)
	testing.expect(t, plain & MATERIAL_FLAG_VIRTUAL_TEXTURE == 0)
}

@(test)
vt_tile_copy_out_rgba8 :: proc(t: ^testing.T) {
	chain := make([]u8, 8 * 8 * 4)
	defer delete(chain)
	for i in 0 ..< len(chain) do chain[i] = u8(i & 0xFF)

	view := formats.Btex_View {
		header = formats.BTEX_Header_Info {
			width = 8, height = 8, mip_count = 1, format = formats.BTEX_FORMAT_RGBA8,
		},
		mips = []formats.BTEX_Mip_Entry{{width = 8, height = 8, offset = 0, size = 256}},
		mip_chain = chain,
	}

	dst := make([]u8, 64)
	defer delete(dst)
	n := vt_tile_copy_out(&view, {mip = 0, x = 1, y = 0}, 4, 4, dst)
	testing.expect_value(t, n, u32(64))
	// Tile x=1 covers texel columns 4..7; the row pitch is 32 bytes, so each
	// tile row is bytes [16..32) of its source row.
	for row in 0 ..< 4 {
		for c in 0 ..< 16 {
			testing.expect_value(t, dst[row * 16 + c], u8((row * 32 + 16 + c) & 0xFF))
		}
	}
}

@(test)
vt_tile_storage_size_uses_format_blocks :: proc(t: ^testing.T) {
	entry := formats.BTEX_Mip_Entry {width = 8, height = 8}
	// An 8-texel page over an 8x8 mip is 2x2 BC7 blocks of 16 bytes each.
	testing.expect_value(
		t, vt_tile_storage_size(entry, formats.BTEX_FORMAT_BC7, {mip = 0, x = 0, y = 0}, 8, 8), u32(64),
	)
	// A 4-texel page aligns to one block.
	testing.expect_value(
		t, vt_tile_storage_size(entry, formats.BTEX_FORMAT_BC7, {mip = 0, x = 1, y = 0}, 4, 4), u32(16),
	)
}

@(test)
vt_tile_grid_handles_non_square_granularity :: proc(t: ^testing.T) {
	// BC1 reports a 512x256 granularity on the test device; mip 0 of a 4096²
	// texture is an 8x16 grid, not an 8x8 one.
	tx, ty := vt_tile_grid(4096, 4096, 512, 256)
	testing.expect_value(t, tx, u32(8))
	testing.expect_value(t, ty, u32(16))
	testing.expect_value(t, vt_tile_count(4096, 4096, 512, 256), u32(128))

	// A 512x256 page over a 512x256 mip is one full BC7 page (128x64 blocks).
	entry := formats.BTEX_Mip_Entry {width = 512, height = 256}
	testing.expect_value(
		t,
		vt_tile_storage_size(entry, formats.BTEX_FORMAT_BC7, {mip = 0, x = 0, y = 0}, 512, 256),
		u32(128 * 64 * 16),
	)
}

@(test)
vt_tile_copy_out_non_square_page :: proc(t: ^testing.T) {
	// 16x8 BC1: 4x2 blocks of 8 bytes, row pitch 32. An 8x4 page at (1, 1)
	// starts at block (2, 1), i.e. the last 16 bytes of the mip.
	chain := make([]u8, 64)
	defer delete(chain)
	for i in 0 ..< len(chain) do chain[i] = u8(i)

	view := formats.Btex_View {
		header = formats.BTEX_Header_Info {
			width = 16, height = 8, mip_count = 1, format = formats.BTEX_FORMAT_BC1,
		},
		mips = []formats.BTEX_Mip_Entry{{width = 16, height = 8, offset = 0, size = 64}},
		mip_chain = chain,
	}
	entry := view.mips[0]
	testing.expect_value(
		t, vt_tile_storage_size(entry, view.header.format, {mip = 0, x = 1, y = 1}, 8, 4), u32(16),
	)

	dst := make([]u8, 16)
	defer delete(dst)
	testing.expect_value(t, vt_tile_copy_out(&view, {mip = 0, x = 1, y = 1}, 8, 4, dst), u32(16))
	for v, i in dst {
		testing.expect_value(t, v, u8(48 + i))
	}
}

@(test)
vt_pool_allocates_and_recycles :: proc(t: ^testing.T) {
	pool: Vt_Tile_Pool
	vt_pool_init(&pool, 4, context.allocator)
	defer vt_pool_destroy(&pool)

	a, ok_a := vt_pool_alloc(&pool)
	testing.expect(t, ok_a)
	testing.expect_value(t, a, u32(0))
	b, ok_b := vt_pool_alloc(&pool)
	testing.expect(t, ok_b)
	testing.expect_value(t, b, u32(1))
	testing.expect_value(t, vt_pool_used(&pool), u32(2))

	vt_pool_free(&pool, a)
	testing.expect_value(t, vt_pool_used(&pool), u32(1))
	c, ok_c := vt_pool_alloc(&pool)
	testing.expect(t, ok_c)
	testing.expect_value(t, c, a)

	_, ok_d := vt_pool_alloc(&pool)
	_, ok_e := vt_pool_alloc(&pool)
	_, ok_f := vt_pool_alloc(&pool)
	testing.expect(t, ok_d)
	testing.expect(t, ok_e)
	testing.expect(t, !ok_f)
}

@(test)
vt_requests_dedupe_cap_and_take :: proc(t: ^testing.T) {
	q: Vt_Request_Queue
	vt_requests_init(&q, 2, context.allocator)
	defer vt_requests_destroy(&q)

	a := Vt_Residency_Request {texture = 1, tile = {mip = 0, x = 0, y = 0}}
	b := Vt_Residency_Request {texture = 1, tile = {mip = 0, x = 1, y = 0}}
	c := Vt_Residency_Request {texture = 1, tile = {mip = 0, x = 2, y = 0}}
	testing.expect(t, vt_requests_push(&q, a))
	testing.expect(t, !vt_requests_push(&q, a))
	testing.expect(t, vt_requests_push(&q, b))
	testing.expect(t, !vt_requests_push(&q, c))

	out := make([dynamic]Vt_Residency_Request, 0, 4, context.allocator)
	defer delete(out)
	n := vt_requests_take(&q, &out, 1)
	testing.expect_value(t, n, u32(1))
	testing.expect(t, out[0] == a)
	testing.expect_value(t, len(q.entries), 1)

	n2 := vt_requests_take(&q, &out, 4)
	testing.expect_value(t, n2, u32(1))
	testing.expect(t, out[1] == b)
	testing.expect_value(t, len(q.entries), 0)

	// A drained request may be enqueued again.
	testing.expect(t, vt_requests_push(&q, a))
}

@(test)
vt_residency_claims_capped_new_tiles :: proc(t: ^testing.T) {
	r: Vt_Tile_Residency
	vt_residency_init(&r, 2, 4096, context.allocator)
	defer vt_residency_destroy(&r)

	tiles := []Vt_Tile {
		{mip = 0, x = 0, y = 0},
		{mip = 0, x = 1, y = 0},
		{mip = 0, x = 2, y = 0},
	}
	out := make([dynamic]Vt_Upload_Work, 0, 8, context.allocator)
	defer delete(out)

	n := vt_residency_claim(&r, tiles, 2, &out)
	testing.expect_value(t, n, u32(2))
	testing.expect(t, vt_residency_is_resident(&r, tiles[0]))
	testing.expect(t, vt_residency_is_resident(&r, tiles[1]))
	testing.expect(t, !vt_residency_is_resident(&r, tiles[2]))
	testing.expect_value(t, out[0].memory_offset, u64(0))
	testing.expect_value(t, out[1].memory_offset, u64(4096))

	// The two-tile pool is now exhausted, so the third tile cannot be claimed.
	out2 := make([dynamic]Vt_Upload_Work, 0, 8, context.allocator)
	defer delete(out2)
	testing.expect_value(t, vt_residency_claim(&r, tiles, 4, &out2), u32(0))
	testing.expect_value(t, len(out2), 0)
}
