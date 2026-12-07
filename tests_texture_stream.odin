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
