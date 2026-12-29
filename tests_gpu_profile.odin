// CPU-only tests for the architecture profile classifier and the fast-path
// toggles it derives. The resolve function takes every hardware input explicitly.

package BF_GPU

import "core:testing"
import "core:sync"
import vk "vendor:vulkan"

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
	testing.expect(t, !p.prefer_descriptor_buffer)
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
	testing.expect(t, !p.prefer_descriptor_buffer)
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
	// Integrated parts keep their native subgroup width (down to 8) and stay
	// on the 16 KiB shared-sort floor even with 64 KiB available.
	testing.expect(t, !p.prefer_big_shared_sort)
	testing.expect_value(t, p.preferred_compute_workgroup, u32(16))
}

@(test)
gpu_profile_workgroup_tracks_igpu_subgroups_and_override :: proc(t: ^testing.T) {
	// Integrated Intel iGPUs report 8/16-wide subgroups; do not pad them to 32.
	testing.expect_value(t, gpu_profile_workgroup(8, true, 0), u32(8))
	testing.expect_value(t, gpu_profile_workgroup(16, true, 0), u32(16))
	testing.expect_value(t, gpu_profile_workgroup(4, true, 0), u32(8))
	// Discrete families keep the historical 32 floor.
	testing.expect_value(t, gpu_profile_workgroup(16, false, 0), u32(32))
	testing.expect_value(t, gpu_profile_workgroup(64, false, 0), u32(64))
	// BF_GPU_WORKGROUP still wins for A/B runs.
	testing.expect_value(t, gpu_profile_workgroup(16, true, 32), u32(32))
	testing.expect_value(t, gpu_profile_workgroup(32, false, 8), u32(8))
}

@(test)
morton_auto_disabled_for_low_tier_unless_forced :: proc(t: ^testing.T) {
	sync.mutex_lock(&GPU_PROFILE_TEST_MUTEX)
	defer sync.mutex_unlock(&GPU_PROFILE_TEST_MUTEX)

	prev_profile := BF_GPU_STATE.vulkan.profile
	prev_settings := BF_GPU_STATE.module.settings
	prev_read := GPU_LOW_TIER_OVERRIDE_READ
	prev_set := GPU_LOW_TIER_OVERRIDE_SET
	prev_value := GPU_LOW_TIER_OVERRIDE
	defer {
		BF_GPU_STATE.vulkan.profile = prev_profile
		BF_GPU_STATE.module.settings = prev_settings
		GPU_LOW_TIER_OVERRIDE_READ = prev_read
		GPU_LOW_TIER_OVERRIDE_SET = prev_set
		GPU_LOW_TIER_OVERRIDE = prev_value
	}
	GPU_LOW_TIER_OVERRIDE_READ = true
	GPU_LOW_TIER_OVERRIDE_SET = false

	BF_GPU_STATE.vulkan.profile = gpu_profile_resolve(PCI_INTEL, 0x9A60, true, true, false, 64 * 1024, 16, true)
	BF_GPU_STATE.module.settings = {}
	BF_GPU_STATE.module.settings.morton_clustering = true
	BF_GPU_STATE.module.settings.morton_auto = true
	testing.expect(t, !vulkan_morton_wanted())
	// BF_GPU_MORTON=1 clears morton_auto and still forces Morton on low tier.
	BF_GPU_STATE.module.settings.morton_auto = false
	testing.expect(t, vulkan_morton_wanted())

	// Discrete devices keep the measured auto mode.
	BF_GPU_STATE.vulkan.profile = gpu_profile_resolve(PCI_NVIDIA, RTX_3080_ID, false, true, true, 48 * 1024, 32, true)
	BF_GPU_STATE.module.settings.morton_auto = true
	testing.expect(t, vulkan_morton_wanted())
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
physical_device_selection_prefers_discrete_over_igpu :: proc(t: ^testing.T) {
	testing.expect(
		t,
		physical_device_type_score(vk.PhysicalDeviceType.DISCRETE_GPU) >
			physical_device_type_score(vk.PhysicalDeviceType.INTEGRATED_GPU),
	)
	testing.expect(
		t,
		physical_device_type_score(vk.PhysicalDeviceType.INTEGRATED_GPU) >
			physical_device_type_score(vk.PhysicalDeviceType.VIRTUAL_GPU),
	)
	testing.expect(
		t,
		physical_device_type_score(vk.PhysicalDeviceType.VIRTUAL_GPU) >
			physical_device_type_score(vk.PhysicalDeviceType.CPU),
	)
	testing.expect(t, physical_device_is_non_discrete(vk.PhysicalDeviceType.INTEGRATED_GPU))
	testing.expect(t, physical_device_is_non_discrete(vk.PhysicalDeviceType.CPU))
	testing.expect(t, !physical_device_is_non_discrete(vk.PhysicalDeviceType.DISCRETE_GPU))
}

@(test)
physical_device_override_matches_index_or_name :: proc(t: ^testing.T) {
	testing.expect(t, physical_device_override_matches("1", 1, "Any GPU"))
	testing.expect(t, !physical_device_override_matches("1", 0, "Any GPU"))
	testing.expect(t, physical_device_override_matches("radeon", 0, "AMD Radeon 780M"))
	testing.expect(t, physical_device_override_matches("780m", 0, "AMD Radeon 780M"))
	testing.expect(t, !physical_device_override_matches("nvidia", 0, "AMD Radeon 780M"))
	testing.expect(t, !physical_device_override_matches("", 0, "AMD Radeon 780M"))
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

	// Integrated parts stay on the floor even with 64 KiB shared memory.
	BF_GPU_STATE.vulkan.profile = gpu_profile_resolve(PCI_INTEL, 0x9A60, true, true, false, 64 * 1024, 16, true)
	testing.expect_value(t, vulkan_morton_shared_capacity(), u32(2048))
}
