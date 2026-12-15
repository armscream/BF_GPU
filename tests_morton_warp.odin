// CPU-only tests for the Morton warp-sort selection gates. These are pure and
// do not touch BF_GPU_STATE.vulkan, so they need no mutex under the parallel runner.

package BF_GPU

import "core:testing"

@(test)
morton_warp_sort_opt_in_requires_explicit_enable :: proc(t: ^testing.T) {
	testing.expect(t, !morton_warp_sort_opt_in(""))
	testing.expect(t, !morton_warp_sort_opt_in("0"))
	testing.expect(t, !morton_warp_sort_opt_in("off"))
	testing.expect(t, !morton_warp_sort_opt_in("false"))
	testing.expect(t, morton_warp_sort_opt_in("1"))
	testing.expect(t, morton_warp_sort_opt_in("true"))
	testing.expect(t, morton_warp_sort_opt_in("on"))
}

@(test)
morton_warp_sort_select_rejects_unsupported_device :: proc(t: ^testing.T) {
	testing.expect(t, !morton_warp_sort_select(false, 32, 256, 2048))
}

@(test)
morton_warp_sort_select_rejects_bad_grouping :: proc(t: ^testing.T) {
	// Zero or unknown subgroup size.
	testing.expect(t, !morton_warp_sort_select(true, 0, 256, 2048))
	// Workgroup smaller than a subgroup.
	testing.expect(t, !morton_warp_sort_select(true, 64, 32, 2048))
	// Workgroup not a whole number of subgroups.
	testing.expect(t, !morton_warp_sort_select(true, 32, 48, 2048))
}

@(test)
morton_warp_sort_select_rejects_small_or_non_pow2_sorts :: proc(t: ^testing.T) {
	// Sort smaller than one subgroup leaves lanes inactive.
	testing.expect(t, !morton_warp_sort_select(true, 32, 256, 16))
	// Zero is not a valid sort size.
	testing.expect(t, !morton_warp_sort_select(true, 32, 256, 0))
	// Non-power-of-two count is not a bitonic network.
	testing.expect(t, !morton_warp_sort_select(true, 32, 256, 96))
}

@(test)
morton_warp_sort_select_accepts_valid_configurations :: proc(t: ^testing.T) {
	// NVIDIA wave32, 256-lane workgroup, full 2048-element sort.
	testing.expect(t, morton_warp_sort_select(true, 32, 256, 2048))
	// Sort exactly one subgroup.
	testing.expect(t, morton_warp_sort_select(true, 32, 256, 32))
	// AMD wave64: 256 is four waves, sort of one wave.
	testing.expect(t, morton_warp_sort_select(true, 64, 256, 64))
}
