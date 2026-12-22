// CPU-only tests for the architecture profile classifier and the fast-path
// toggles it derives. The resolve function takes every hardware input explicitly.

package BF_GPU

import "core:testing"
import "core:sync"

// Tests that assign the package-global BF_GPU_STATE.vulkan.profile run in the parallel
// test runner, so serialise them.
@(private)
GPU_PROFILE_TEST_MUTEX: sync.Mutex

PCI_NVIDIA  :: u32(0x10DE)
PCI_AMD     :: u32(0x1002)
PCI_INTEL   :: u32(0x8086)
PCI_UNKNOWN :: u32(0x1234)

RTX_3080_ID :: u32(0x2206) // GA102, Ampere
GTX_1080_ID :: u32(0x1B80) // GP104, Pascal
RX_6800_ID  :: u32(0x73BF) // Navi 21, RDNA2

@(test)
gpu_profile_rtx_3080_takes_modern_fast_paths :: proc(t: ^testing.T) {
	p := gpu_profile_resolve(
		PCI_NVIDIA, RTX_3080_ID,
		false, // discrete
		true,  // descriptor buffer capable
		true,  // dedicated compute queue
		48 * 1024, // 48 KiB shared
		32,
		true,
	)
	testing.expect_value(t, p.vendor, Gpu_Vendor.Nvidia)
	testing.expect_value(t, p.family, Gpu_Family.Nvidia_Ampere)
	testing.expect(t, p.discrete)
	testing.expect(t, p.prefer_descriptor_buffer)
	testing.expect(t, p.prefer_big_shared_sort)
	testing.expect(t, p.prefer_async_compute)
	testing.expect_value(t, p.preferred_compute_workgroup, u32(32))
	testing.expect(t, gpu_profile_prefers_fresh_hiz_prepass(p))
}

@(test)
gpu_profile_pascal_stays_on_descriptor_sets :: proc(t: ^testing.T) {
	p := gpu_profile_resolve(PCI_NVIDIA, GTX_1080_ID, false, true, true, 48 * 1024, 32, true)
	testing.expect_value(t, p.family, Gpu_Family.Nvidia_Pascal)
	testing.expect(t, !p.prefer_descriptor_buffer)
	// Big shared sort is capability-driven, so a Pascal card with enough
	// shared memory still gets it. Async compute needs a modern family.
	testing.expect(t, p.prefer_big_shared_sort)
	testing.expect(t, !p.prefer_async_compute)
}

@(test)
gpu_profile_amd_uses_wavefront_sized_workgroup :: proc(t: ^testing.T) {
	p := gpu_profile_resolve(PCI_AMD, RX_6800_ID, false, true, true, 64 * 1024, 64, true)
	testing.expect_value(t, p.vendor, Gpu_Vendor.AMD)
	testing.expect_value(t, p.family, Gpu_Family.AMD_RDNA)
	testing.expect(t, p.prefer_descriptor_buffer)
	testing.expect(t, p.prefer_async_compute)
	testing.expect_value(t, p.preferred_compute_workgroup, u32(64))
}

@(test)
gpu_profile_integrated_intel_opts_out_of_descriptor_buffer :: proc(t: ^testing.T) {
	p := gpu_profile_resolve(PCI_INTEL, 0x9A60, true, true, false, 64 * 1024, 16, true)
	testing.expect_value(t, p.family, Gpu_Family.Intel_Legacy)
	testing.expect(t, !p.discrete)
	testing.expect(t, !p.prefer_descriptor_buffer)
	testing.expect(t, !p.prefer_async_compute)
	// Integrated parts skip the fresh Hi-Z prepass and stay on the temporal
	// pyramid.
	testing.expect(t, !gpu_profile_prefers_fresh_hiz_prepass(p))
	// Subgroup sizes below 32 are clamped up; the workgroup stays a power of
	// two.
	testing.expect_value(t, p.preferred_compute_workgroup, u32(32))
}

@(test)
gpu_profile_unknown_vendor_is_conservative :: proc(t: ^testing.T) {
	p := gpu_profile_resolve(PCI_UNKNOWN, 0, false, true, true, 128 * 1024, 32, true)
	testing.expect_value(t, p.vendor, Gpu_Vendor.Unknown)
	testing.expect_value(t, p.family, Gpu_Family.Unknown)
	testing.expect(t, !p.prefer_descriptor_buffer)
	testing.expect(t, !p.prefer_async_compute)
	testing.expect(t, gpu_profile_prefers_fresh_hiz_prepass(p))
}

@(test)
gpu_profile_requires_capability_for_descriptor_buffer :: proc(t: ^testing.T) {
	p := gpu_profile_resolve(PCI_NVIDIA, RTX_3080_ID, false, false, true, 48 * 1024, 32, true)
	testing.expect_value(t, p.family, Gpu_Family.Nvidia_Ampere)
	testing.expect(t, !p.prefer_descriptor_buffer)
}

@(test)
gpu_profile_fastpath_toggle_disables_accelerators :: proc(t: ^testing.T) {
	p := gpu_profile_resolve(PCI_NVIDIA, RTX_3080_ID, false, true, true, 48 * 1024, 32, false)
	testing.expect(t, !p.prefer_descriptor_buffer)
	testing.expect(t, !p.prefer_big_shared_sort)
	testing.expect(t, !p.prefer_async_compute)
	// Workgroup sizing is a correctness/perf hint, not an accelerator, so it
	// is still resolved when the fast path is off.
	testing.expect_value(t, p.preferred_compute_workgroup, u32(32))
}

@(test)
gpu_vendor_ids_map_to_vendors :: proc(t: ^testing.T) {
	testing.expect_value(t, gpu_vendor_from_id(PCI_NVIDIA), Gpu_Vendor.Nvidia)
	testing.expect_value(t, gpu_vendor_from_id(PCI_AMD), Gpu_Vendor.AMD)
	testing.expect_value(t, gpu_vendor_from_id(0x1022), Gpu_Vendor.AMD)
	testing.expect_value(t, gpu_vendor_from_id(PCI_INTEL), Gpu_Vendor.Intel)
	testing.expect_value(t, gpu_vendor_from_id(PCI_UNKNOWN), Gpu_Vendor.Unknown)
}

@(test)
gpu_floor_pow2_rounds_down :: proc(t: ^testing.T) {
	testing.expect_value(t, gpu_floor_pow2(0), u32(0))
	testing.expect_value(t, gpu_floor_pow2(1), u32(1))
	testing.expect_value(t, gpu_floor_pow2(3), u32(2))
	testing.expect_value(t, gpu_floor_pow2(2048), u32(2048))
	testing.expect_value(t, gpu_floor_pow2(3000), u32(2048))
	testing.expect_value(t, gpu_floor_pow2(4096), u32(4096))
}

@(test)
compute_workgroup_follows_profile :: proc(t: ^testing.T) {
	sync.mutex_lock(&GPU_PROFILE_TEST_MUTEX)
	defer sync.mutex_unlock(&GPU_PROFILE_TEST_MUTEX)

	previous := BF_GPU_STATE.vulkan.profile
	defer BF_GPU_STATE.vulkan.profile = previous

	BF_GPU_STATE.vulkan.profile = gpu_profile_resolve(PCI_AMD, RX_6800_ID, false, true, true, 64 * 1024, 64, true)
	testing.expect_value(t, vulkan_compute_workgroup(32), u32(64))

	// No profile resolved: the caller's fallback wins.
	BF_GPU_STATE.vulkan.profile = {}
	testing.expect_value(t, vulkan_compute_workgroup(32), u32(32))
	testing.expect_value(t, vulkan_compute_workgroup(64), u32(64))
}

@(test)
morton_shared_capacity_follows_profile :: proc(t: ^testing.T) {
	sync.mutex_lock(&GPU_PROFILE_TEST_MUTEX)
	defer sync.mutex_unlock(&GPU_PROFILE_TEST_MUTEX)

	previous := BF_GPU_STATE.vulkan.profile
	defer BF_GPU_STATE.vulkan.profile = previous

	// 48 KiB shared memory on a modern discrete part reaches the full 4,096
	// element capacity (MORTON_MAX_TRANSFORMS).
	BF_GPU_STATE.vulkan.profile = gpu_profile_resolve(PCI_NVIDIA, RTX_3080_ID, false, true, true, 48 * 1024, 32, true)
	testing.expect_value(t, vulkan_morton_shared_capacity(), u32(4096))

	// The fast-path kill switch drops back to the 16 KiB floor.
	BF_GPU_STATE.vulkan.profile = gpu_profile_resolve(PCI_NVIDIA, RTX_3080_ID, false, true, true, 48 * 1024, 32, false)
	testing.expect_value(t, vulkan_morton_shared_capacity(), u32(2048))
}
