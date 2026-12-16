// Engine/src/Modules/BF_GPU/tests_terrain_decals.odin
//
// The micro-decal normal-depth layer: configure/stamp/sample and the promise
// that it is a separate layer (no height/topology interaction).
package BF_GPU

import "core:sync"
import "core:testing"

@(test)
test_terrain_decals_stamp_and_sample :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 256), "configure")
	centre, centre_ok := terrain_decals_sample(32, 32)
	testing.expect(t, centre_ok, "sample inside the layer")
	testing.expect_value(t, centre.coverage, f32(0))

	testing.expect(t, terrain_decal_stamp(32, 32, 4, 1, 0, 0.5, 1), "stamp")
	stamped, stamped_ok := terrain_decals_sample(32, 32)
	testing.expect(t, stamped_ok, "sample after stamp")
	testing.expect(t, stamped.coverage > 0.9, "centre coverage is full")
	testing.expect(t, stamped.normal.x > 0.9, "normal perturbation is preserved")
	testing.expect(t, abs(stamped.normal.y) < 0.1, "orthogonal normal component stays near zero")
	testing.expect(t, abs(stamped.depth - 0.5) < 0.02, "depth weight is stored")

	// Outside the ellipse there is no coverage.
	outside, outside_ok := terrain_decals_sample(32 + 4.5, 32)
	testing.expect(t, outside_ok, "sample outside radius is still inside the layer")
	testing.expect(t, outside.coverage < 0.01, "no coverage outside the radius")

	// A second stamp with a different normal blends the normal, not the height.
	testing.expect(t, terrain_decal_stamp(32, 32, 4, 0, 1, 0.9, 0.5), "second stamp")
	blended, _ := terrain_decals_sample(32, 32)
	testing.expect(t, blended.normal.y > blended.normal.x, "normal tilts toward the second stamp")
	testing.expect(t, blended.depth > 0.8, "depth keeps the strongest value")
}

@(test)
test_terrain_decals_configure_is_stable :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 128), "configure")
	revision := TERRAIN_DECALS.revision
	testing.expect(t, terrain_decal_stamp(16, 16, 2, 0, 1, 0.2, 1), "stamp")

	// Same bounds/resolution: a sculpt revision must not wipe painted decals.
	testing.expect(t, terrain_decals_configure(0, 0, 64, 128), "reconfigure same")
	testing.expect_value(t, TERRAIN_DECALS.revision, revision + 1)
	if sample, ok := terrain_decals_sample(16, 16); ok {
		testing.expect(t, sample.coverage > 0.9, "decals survive an unchanged configure")
	} else {
		testing.fail_now(t, "sample after unchanged configure")
	}

	// Moving the bounds starts a new texel frame and clears the layer.
	testing.expect(t, terrain_decals_configure(1, 0, 64, 128), "reconfigure moved")
	if sample, ok := terrain_decals_sample(16, 16); ok {
		testing.expect_value(t, sample.coverage, f32(0))
	} else {
		testing.fail_now(t, "sample after moved configure")
	}
}

@(test)
test_terrain_decal_shoulder_flattens_the_core :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 256), "configure")
	// A sample well inside the radius but not at the centre falls off under the
	// default smooth profile and stays stronger with a hard shoulder.
	testing.expect(t, terrain_decal_stamp_shaped(32, 32, 8, 1, 0, 0.5, 1, 0), "soft stamp")
	soft, soft_ok := terrain_decals_sample(32 + 5, 32)
	terrain_decals_clear()
	testing.expect(t, terrain_decals_configure(0, 0, 64, 256), "reconfigure")
	testing.expect(t, terrain_decal_stamp_shaped(32, 32, 8, 1, 0, 0.5, 1, 1), "shoulder stamp")
	hard, hard_ok := terrain_decals_sample(32 + 5, 32)
	testing.expect(t, soft_ok && hard_ok, "samples inside the layer")
	testing.expect(t, hard.coverage > soft.coverage, "the shoulder keeps the core stronger")
}

@(test)
test_terrain_decals_resolution_is_capped :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_decals_clear()

	testing.expect(t, terrain_decals_configure(0, 0, 64, 1_000_000), "configure huge")
	testing.expect_value(t, TERRAIN_DECALS.resolution, TERRAIN_DECAL_MAX_RES)
	testing.expect_value(t, len(TERRAIN_DECALS.texels), int(TERRAIN_DECAL_MAX_TEXELS))

	testing.expect(t, terrain_decals_configure(0, 0, 64, 1), "configure tiny")
	testing.expect_value(t, TERRAIN_DECALS.resolution, TERRAIN_DECAL_MIN_RES)
}
