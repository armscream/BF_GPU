// BF_GPU/tests_texture_atlas.odin
//
// CPU-only texture atlas tests: the packed (atlas, layer) word must decode the
// same way the material shader decodes it, and the per-layer byte size must
// match the mip chain the loader concatenates.

package BF_GPU

import "core:testing"

@(test)
texture_atlas_pack_matches_shader_decode :: proc(t: ^testing.T) {
	atlas, layer := u32(1234), u32(17)
	packed := texture_atlas_pack(atlas, layer)

	// Bit 23 selects the texture2DArray path; the sampler byte stays clear so
	// the value can be combined with (sampler_index << 24).
	testing.expect(t, packed & 0x00800000 != 0)
	testing.expect_value(t, packed >> 24, u32(0))
	testing.expect_value(t, packed & 0x3FFF, atlas)
	testing.expect_value(t, (packed >> 14) & 0xFF, layer)

	// A flat bindless index (max 8191) must never look like an atlas entry.
	testing.expect(t, u32(8191) & 0x00800000 == 0)

	// The helper must agree with the shader-side test even with a sampler byte.
	with_sampler := (u32(9) << 24) | packed
	testing.expect(t, texture_is_atlas(with_sampler))
	testing.expect(t, !texture_is_atlas((u32(9) << 24) | 8191))
}

@(test)
texture_atlas_layer_bytes_sums_the_mip_chain :: proc(t: ^testing.T) {
	// RGBA8 4x4 at one mip is 64 bytes; adding the 2x2 and 1x1 levels adds 20.
	one := texture_atlas_layer_bytes(.R8G8B8A8_Unorm, 4, 4, 1)
	all := texture_atlas_layer_bytes(.R8G8B8A8_Unorm, 4, 4, 3)
	testing.expect_value(t, one, u64(64))
	testing.expect_value(t, all, u64(84))
}
