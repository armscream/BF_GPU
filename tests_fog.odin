// BF_GPU/tests_fog.odin
//
// CPU-only fog tests: the placed fog volume parameter packing must match the
// FogVolume.params layout the froxel and analytic fog shaders read.

package BF_GPU

import "core:testing"
import "../../Core"

@(test)
fog_volume_pack_params_clamps_anisotropy_and_sets_flags :: proc(t: ^testing.T) {
	packed := fog_volume_pack_params(0.6, false)
	testing.expect_value(t, packed, [4]f32{1.0, 0.6, 0.0, 0.0})
	packed = fog_volume_pack_params(2.0, true)
	testing.expect_value(t, packed, [4]f32{1.0, 0.95, 1.0, 0.0})
	packed = fog_volume_pack_params(-3.0, false)
	testing.expect_value(t, packed, [4]f32{1.0, -0.95, 0.0, 0.0})
	// The default anisotropy matches the global fog default so newly authored
	// volumes behave like the height fog until tuned.
	testing.expect_value(
		t, fog_volume_pack_params(Core.FOG_ANISOTROPY_DEFAULT, false)[1], f32(0.6))
}
