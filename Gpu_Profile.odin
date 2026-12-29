// BF_GPU/Gpu_Profile.odin
//
// Device architecture profile resolved once at device creation from PCI vendor
// / device IDs and capability flags. Every fast-path toggle is capability-gated
// as well as profile-gated, so a misclassified device degrades to the baseline
// path. BF_GPU_FASTPATH=0 disables all toggles for A/B runs;
// BF_GPU_WORKGROUP=<n> overrides the compute workgroup size.

package BF_GPU

import "core:log"
import "core:os"
import "core:strconv"
import Core "../../Core"

// PCI vendor IDs as reported in VkPhysicalDeviceProperties.vendorID.
Gpu_Vendor :: enum u8 {
	Unknown,
	Nvidia,
	AMD,
	Intel,
	ARM,
	Qualcomm,
	Software,
}

// Fast-path class, not exact silicon. Ampere and Ada share a class; RDNA 1/2/3
// share one too.
Gpu_Family :: enum u8 {
	Unknown,
	Nvidia_Ampere, // Ampere / Ada (RTX 30 + 40, A-series)
	Nvidia_Turing, // Turing (RTX 20, GTX 16)
	Nvidia_Pascal, // Pascal (GTX 10)
	Nvidia_Legacy, // Maxwell and older
	AMD_RDNA,      // RDNA 1/2/3 and Vega discrete
	AMD_GCN,       // older discrete / APU
	Intel_Xe,      // Arc discrete
	Intel_Legacy,  // Gen9 integrated
}

// Immutable per-device classification plus derived fast-path toggles. A zero
// value means "not resolved": every toggle stays off.
Gpu_Profile :: struct {
	vendor:   Gpu_Vendor,
	family:   Gpu_Family,
	discrete: bool,

	vendor_id: u32,
	device_id: u32,

	// Derived fast-path toggles. All false when BF_GPU_FASTPATH is disabled
	// or the device lacks the required capability.
	prefer_descriptor_buffer:    bool,
	prefer_big_shared_sort:      bool,
	prefer_async_compute:        bool,
	preferred_compute_workgroup: u32,

	// Raw capability inputs, kept for logging / diagnostics.
	descriptor_buffer_capable: bool,
	max_compute_shared_memory: u32,
	subgroup_size:             u32,
}

// Reports whether the architecture fast paths may be applied.
gpu_fastpath_enabled :: proc() -> bool {
	env := os.get_env_alloc("BF_GPU_FASTPATH", context.temp_allocator)
	switch string(env) {
	case "0", "off", "false":
		return false
	}
	return true
}

// Returns BF_GPU_WORKGROUP as a valid workgroup size, or 0 when unset. An
// explicit override always wins over the profile.
@(private)
gpu_workgroup_override :: proc() -> u32 {
	env := os.get_env_alloc("BF_GPU_WORKGROUP", context.temp_allocator)
	if len(env) == 0 do return 0
	n, ok := strconv.parse_int(string(env), 10, nil)
	if !ok || n <= 0 do return 0
	return u32(min(n, 1024))
}

// Wavefront-aware compute workgroup: snap the subgroup size to a power of two
// in [min, 256]. Discrete families keep a 32-wide floor; integrated GPUs keep
// their native width down to 8 (Intel iGPU subgroups are commonly 8/16) so one
// workgroup does not span extra subgroups. BF_GPU_WORKGROUP overrides for A/B.
gpu_profile_workgroup :: proc(subgroup_size: u32, integrated: bool, override: u32) -> u32 {
	wg := subgroup_size
	if wg == 0 do wg = 32
	min_wg: u32 = 32
	if integrated do min_wg = 8
	if wg < min_wg do wg = min_wg
	if wg > 256 do wg = 256
	wg = gpu_floor_pow2(wg)
	if override > 0 do wg = override
	return wg
}

// Rounds n down to a power of two (0 stays 0).
@(private)
gpu_floor_pow2 :: proc(n: u32) -> u32 {
	if n == 0 do return 0
	r: u32 = 1
	for r <= n / 2 {
		r <<= 1
	}
	return r
}

@(private)
gpu_vendor_from_id :: proc(vendor_id: u32) -> Gpu_Vendor {
	switch vendor_id {
	case 0x10DE:
		return .Nvidia
	case 0x1002, 0x1022:
		return .AMD
	case 0x8086:
		return .Intel
	case 0x13B5:
		return .ARM
	case 0x5143:
		return .Qualcomm
	case 0x10005: // Mesa / llvmpipe
		return .Software
	}
	return .Unknown
}

@(private)
gpu_family_resolve :: proc(vendor: Gpu_Vendor, device_id: u32, integrated: bool) -> Gpu_Family {
	#partial switch vendor {
	case .Nvidia:
		// GA10x / GA100 / AD10x share the modern fast path. These ranges are
		// heuristics; capability gates still decide whether a path is safe.
		switch {
		case device_id >= 0x20B0 && device_id <= 0x28FF:
			return .Nvidia_Ampere
		case (device_id >= 0x1E00 && device_id <= 0x1FFF) ||
		     (device_id >= 0x2180 && device_id <= 0x21FF): // TU10x / TU11x
			return .Nvidia_Turing
		case device_id >= 0x1B00 && device_id <= 0x1DFF: // GP10x
			return .Nvidia_Pascal
		}
		return .Nvidia_Legacy
	case .AMD:
		if integrated do return .AMD_GCN
		return .AMD_RDNA
	case .Intel:
		if integrated do return .Intel_Legacy
		return .Intel_Xe
	}
	return .Unknown
}

// Pure classifier: all hardware/feature inputs are passed in so it can be
// unit-tested without a Vulkan device.
gpu_profile_resolve :: proc(
	vendor_id: u32,
	device_id: u32,
	integrated: bool,
	descriptor_buffer_capable: bool,
	dedicated_compute_queue: bool,
	max_compute_shared_memory: u32,
	subgroup_size: u32,
	fastpath: bool,
) -> Gpu_Profile {
	vendor := gpu_vendor_from_id(vendor_id)
	family := gpu_family_resolve(vendor, device_id, integrated)

	p := Gpu_Profile {
		vendor                    = vendor,
		family                    = family,
		discrete                  = !integrated,
		vendor_id                 = vendor_id,
		device_id                 = device_id,
		descriptor_buffer_capable = descriptor_buffer_capable,
		max_compute_shared_memory = max_compute_shared_memory,
		subgroup_size             = subgroup_size,
	}

	// Descriptor buffer: default-on for capable modern discrete families.
	// Pascal / GCN / integrated keep the well-trodden descriptor-set path.
	if fastpath && descriptor_buffer_capable && !integrated {
		#partial switch family {
		case .Nvidia_Ampere, .Nvidia_Turing, .AMD_RDNA, .Intel_Xe:
			p.prefer_descriptor_buffer = true
		}
	}

	// Big shared-memory sort: each element is a key + value pair (8 bytes).
	// 32 KiB reaches MORTON_MAX_TRANSFORMS (4096) instead of the 16 KiB Vulkan
	// minimum (2048). Integrated GPUs stay on the 16 KiB floor to keep shared
	// memory occupancy low; forced Morton still works through the global sort.
	if fastpath && !integrated && max_compute_shared_memory >= 32 * 1024 {
		p.prefer_big_shared_sort = true
	}

	// Async compute culling: only with a dedicated compute family on a modern
	// discrete GPU, where overlapping the culling chain with graphics pays off.
	if fastpath && !integrated && dedicated_compute_queue {
		#partial switch family {
		case .Nvidia_Ampere, .Nvidia_Turing, .AMD_RDNA, .Intel_Xe:
			p.prefer_async_compute = true
		}
	}

	p.preferred_compute_workgroup = gpu_profile_workgroup(
		subgroup_size,
		integrated,
		gpu_workgroup_override(),
	)

	return p
}

// gpu_profile_is_low_tier reports the shared integrated/low-end classification.
// It gates the automatic quality preset, sky-cube size, low-tier post targets and
// expensive optional passes. Discrete GPUs keep the authored settings.
gpu_profile_is_low_tier :: proc(p: Gpu_Profile) -> bool {
	if p.vendor == .Unknown do return false
	if !p.discrete do return true
	return p.family == .Intel_Legacy || p.family == .AMD_GCN
}

@(private)
GPU_LOW_TIER_OVERRIDE_READ: bool
@(private)
GPU_LOW_TIER_OVERRIDE_SET: bool
@(private)
GPU_LOW_TIER_OVERRIDE: bool

// gpu_low_tier is the runtime low-tier gate used by every renderer subsystem.
// It follows the device profile, with BF_GPU_LOW_TIER=0/1 forcing the high or
// low feature set for A/B verification on a single machine.
gpu_low_tier :: proc() -> bool {
	if !GPU_LOW_TIER_OVERRIDE_READ {
		GPU_LOW_TIER_OVERRIDE_READ = true
		env := os.get_env_alloc("BF_GPU_LOW_TIER", context.temp_allocator)
		switch {
		case env == "0" || env == "off" || env == "false":
			GPU_LOW_TIER_OVERRIDE_SET = true
			GPU_LOW_TIER_OVERRIDE = false
		case env == "1" || env == "on" || env == "true":
			GPU_LOW_TIER_OVERRIDE_SET = true
			GPU_LOW_TIER_OVERRIDE = true
		}
	}
	if GPU_LOW_TIER_OVERRIDE_SET do return GPU_LOW_TIER_OVERRIDE
	return gpu_profile_is_low_tier(BF_GPU_STATE.vulkan.profile)
}

// gpu_profile_prefers_fresh_hiz_prepass reports whether the auto Hi-Z path
// should build a fresh depth prepass. Integrated GPUs pay a much larger share
// of their frame for the extra prepass and re-cull than the tighter occlusion
// saves, so they default to the previous-frame pyramid. An unresolved profile
// keeps the historical prepass default.
gpu_profile_prefers_fresh_hiz_prepass :: proc(p: Gpu_Profile) -> bool {
	if p.vendor == .Unknown do return true
	return p.discrete
}

// Returns the profile resolved at device creation.
vulkan_gpu_profile :: proc() -> Gpu_Profile {
	return BF_GPU_STATE.vulkan.profile
}

// Specialization-constant ID the compute shaders expose as
// `layout(local_size_x_id = 0)`; host dispatch group math must use the same
// value fed to the pipeline.
COMPUTE_WORKGROUP_SPEC_ID :: u32(0)

// Derives a compute pass's x workgroup size from the GPU profile, falling back
// to the shader's pre-profile default when no profile was resolved.
vulkan_compute_workgroup :: proc(fallback: u32) -> u32 {
	wg := BF_GPU_STATE.vulkan.profile.preferred_compute_workgroup
	if wg == 0 do wg = fallback
	if wg < 1 do wg = 1
	if wg > 1024 do wg = 1024
	return wg
}

// Stable, human-readable labels for the diagnostics dumps (JSON and text).
gpu_vendor_name :: proc(v: Gpu_Vendor) -> string {
	switch v {
	case .Unknown:  return "unknown"
	case .Nvidia:   return "nvidia"
	case .AMD:      return "amd"
	case .Intel:    return "intel"
	case .ARM:      return "arm"
	case .Qualcomm: return "qualcomm"
	case .Software: return "software"
	}
	return "unknown"
}

gpu_family_name :: proc(f: Gpu_Family) -> string {
	switch f {
	case .Unknown:       return "unknown"
	case .Nvidia_Ampere: return "nvidia_ampere"
	case .Nvidia_Turing: return "nvidia_turing"
	case .Nvidia_Pascal: return "nvidia_pascal"
	case .Nvidia_Legacy: return "nvidia_legacy"
	case .AMD_RDNA:      return "amd_rdna"
	case .AMD_GCN:       return "amd_gcn"
	case .Intel_Xe:      return "intel_xe"
	case .Intel_Legacy:  return "intel_legacy"
	}
	return "unknown"
}

// Emits the one-line classification summary from vulkan_create_device.
vulkan_gpu_profile_log :: proc() {
	p := BF_GPU_STATE.vulkan.profile
	log.infof(
		"[BF_GPU/Vulkan] GPU profile: vendor=%v family=%v discrete=%v descriptorBuffer=%v bigSharedSort=%v asyncCompute=%v workgroup=%d subgroup=%d sharedMem=%dKiB",
		p.vendor,
		p.family,
		p.discrete,
		p.prefer_descriptor_buffer,
		p.prefer_big_shared_sort,
		p.prefer_async_compute,
		p.preferred_compute_workgroup,
		p.subgroup_size,
		p.max_compute_shared_memory / 1024,
	)
}
