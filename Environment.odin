// BF_GPU/Environment.odin
//
// Environment cubemap for image-based lighting. Source order: BF_ENV_HDR, the
// active source pushed by MapDB (level environment override or project
// environment_hdr fallback), a conventional assets/env *.hdr/.exr, then a
// procedural overcast sky. Equirect is converted to a sharp sky cube, a
// GGX-prefiltered specular chain and a cosine-convolved irradiance cube; the
// packed (sampler << 24 | cube index) is published in activeEnvironmentIndex.

package BF_GPU

import "base:runtime"
import "core:c"
import "core:log"
import "core:math"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"
import oexr "vendor:OpenEXRCore"
import vk "vendor:vulkan"

// 256² gives 9 mips; the coarsest is a single texel (average radiance).
ENV_CUBE_FACE_SIZE :: 256
ENV_CUBE_MIP_COUNT :: 9

// Dedicated sharp sky cube for the background pass (the prefiltered chain is
// too coarse to fill the screen). 1024 matches the 4K equirect's texel density.
SKY_CUBE_FACE_SIZE :: 1024
// Integrated/low-tier sky cube; a 1024^2 x6 RGBA16F cube (~50 MiB) thrashes a
// small shared-memory iGPU cache.
SKY_CUBE_LOW_TIER_FACE_SIZE :: 512

// Split-sum DFG lookup table (RG16F values stored in an RGBA16F 2D texture).
BRDF_LUT_SIZE :: 128

// Dedicated 32² diffuse irradiance cube, cosine-convolved from the sky, so
// directional sky light survives (darker toward the ground, brighter zenith).
IRRADIANCE_CUBE_FACE_SIZE :: 32

// Scene exposure key: average radiance is divided into this to derive exposure.
// 0.18 targets middle grey; a higher key lifts every environment-derived scene.
ENV_EXPOSURE_KEY :: f32(0.18)

// RGBA16F is the bake format and its max finite value is 65504. HDR sun/moon
// discs exceed that, so unbounded f16 conversion turns them into +inf; the
// composite then evaluates inf/inf in ACES/bloom and paints black holes. Clamp
// every radiance written to the cube to a finite half-float range.
ENV_RADIANCE_MAX :: f32(60000.0)

@(private)
env_sanitize_radiance :: proc(c: [3]f32) -> [3]f32 {
	out := c
	for &v in out {
		if !(v == v) || v < 0 do v = 0
		else if v > ENV_RADIANCE_MAX do v = ENV_RADIANCE_MAX
	}
	return out
}

@(private)
env_f16_sanitize :: proc(c: [3]f32) -> [3]f16 {
	s := env_sanitize_radiance(c)
	return {f16(s[0]), f16(s[1]), f16(s[2])}
}

// Scale for lights authored against the reference daylight sky (fog colour,
// terrain key/ambient). Returns 1.0 when no environment is active so the
// analytic fallbacks keep their original tuning.
environment_light_scale :: proc(env: ^Environment_GPU) -> f32 {
	if env == nil || env.bindless == INVALID_INDEX || !(env.exposure > 0.0) do return 1.0
	env_luma := ENV_EXPOSURE_KEY / env.exposure
	return clamp(env_luma / SUN_KEY_REFERENCE_LUMA, 0.001, 100.0)
}

// Luminance the key light is normalised to (~3, not sun-disc-bright: a broad
// specular lobe otherwise reads as polished metal) at the reference daylight
// sky luminance below. Darker skies scale the key with their mean radiance so
// the automatically derived exposure does not turn the moon into a second sun.
SUN_KEY_LUMINANCE :: f32(3.0)
SUN_KEY_REFERENCE_LUMA :: f32(0.85)

// Texels at or above this fraction of peak luminance form the key-light band.
SUN_BAND_FRACTION :: f32(0.10)
SUN_BAND_STRIDE   :: 4

// How much of the HDRI sun's hue survives into the key light (0 = white).
SUN_HUE_STRENGTH :: f32(0.25)

// Active environment source pushed by MapDB (level override or project
// fallback), copied at activation. BF_ENV_HDR still takes precedence for A/B
// runs. The string is borrowed from Project_Settings or staged by reload.
ENV_SOURCE_OVERRIDE: string

// gpu_environment_set_source sets the initial project HDR source
// (process-lifetime string borrowed from Project_Settings).
gpu_environment_set_source :: proc(path: string) {
	ENV_SOURCE_OVERRIDE = path
}

// ENV_SOURCE_BUFFER backs a live reload. Process-lifetime because
// ENV_SOURCE_OVERRIDE borrows from it afterwards.
ENV_SOURCE_BUFFER: [1024]u8
ENV_SOURCE_BUFFER_LEN: int
ENV_REBAKE_REQUESTED: bool

// ENV_RESOLVED_BUFFER records the source the last bake actually used.
ENV_RESOLVED_BUFFER: [1024]u8
ENV_RESOLVED_LEN: int

// Low-resolution procedural cube published immediately while a cold HDR bake
// runs on the worker thread, so the first frames still have IBL and sky.
ENV_FALLBACK_FACE_SIZE :: 32
ENV_FALLBACK_MIP_COUNT :: 6

@(private)
Env_Bake_Job :: struct {
	source_path: string, // heap-owned copy
	sky_size:    int,
	generation:  u64,
	done:        bool,
	cancelled:   bool,
	bake:        Env_Bake,
}

@(private)
Env_Async_State :: struct {
	lock:           sync.Mutex,
	thread:         ^thread.Thread,
	job:            ^Env_Bake_Job,
	generation:     u64,
	pending:        bool,
	pending_source: string, // heap-owned copy of the newest queued source
	shutdown:       bool,
}

@(private)
ENV_ASYNC: Env_Async_State

@(private)
ENV_BAKE_CANCEL: bool

@(private)
env_sky_cube_size :: proc() -> int {
	return gpu_low_tier() ? SKY_CUBE_LOW_TIER_FACE_SIZE : SKY_CUBE_FACE_SIZE
}

@(private)
env_bake_cancelled :: proc() -> bool {
	return sync.atomic_load(&ENV_BAKE_CANCEL)
}

// gpu_environment_request_source stages a new HDR source for the next submit
// step. Called from a DAG worker; the submit stage consumes it.
gpu_environment_request_source :: proc(path: string) -> bool {
	if len(path) > len(ENV_SOURCE_BUFFER) do return false
	ENV_SOURCE_BUFFER_LEN = copy(ENV_SOURCE_BUFFER[:], path)
	ENV_REBAKE_REQUESTED = true
	return true
}

// gpu_environment_reload_step queues a source switch without tearing down the
// current cubemaps: the previous bake keeps lighting the scene until the worker
// finishes the replacement.
gpu_environment_reload_step :: proc(backend: ^GPU_Backend, env: ^Environment_GPU) {
	if !ENV_REBAKE_REQUESTED do return
	ENV_REBAKE_REQUESTED = false
	if backend == nil do return

	ENV_SOURCE_OVERRIDE = string(ENV_SOURCE_BUFFER[:ENV_SOURCE_BUFFER_LEN])
	if env.bindless == INVALID_INDEX {
		_ = gpu_environment_create(backend, env)
		return
	}
	source_path, _ := env_resolve_source_path()
	env_async_request(source_path)
}

// Environment_GPU owns the baked environment cubemaps' GPU handles.
Environment_GPU :: struct {
	// Prefiltered specular cube (sampled by roughness mip).
	image:    Gpu_Image_Handle,
	view:     Gpu_Image_View_Handle,
	sampler:  Gpu_Sampler_Handle,
	// Sharp base cube for the sky background.
	sky_image:   Gpu_Image_Handle,
	sky_view:    Gpu_Image_View_Handle,
	// Cosine-convolved diffuse irradiance cube.
	irradiance_image: Gpu_Image_Handle,
	irradiance_view:  Gpu_Image_View_Handle,
	// Split-sum environment BRDF LUT (static per-process, 2D).
	brdf_lut_image: Gpu_Image_Handle,
	brdf_lut_view:  Gpu_Image_View_Handle,
	sky_face_size: u32,
	bindless: u32,
	// Scene exposure computed once from the average radiance. 1.0 when unavailable.
	exposure: f32,
	// Direction toward the brightest part of the environment (the sun disc), zero
	// when no HDRI loaded. The key light and shadow camera use it.
	sun_direction: [3]f32,
	// Key-light colour from that texel, luminance-normalised to SUN_KEY_LUMINANCE
	// and scaled by the environment's mean radiance.
	sun_radiance: [3]f32,
}

// Env_Equirect is a decoded linear-light equirectangular image (RGB f32).
Env_Equirect :: struct {
	pixels: []f32,
	width:  int,
	height: int,
}

// env_create_cube creates a sampled cube image + view and uploads the layer-major
// RGBA16F payload. Shared by the prefiltered, sky and irradiance cubemaps.
@(private)
env_create_2d :: proc(
	backend: ^GPU_Backend,
	size: int,
	pixels: []f16,
) -> (image: Gpu_Image_Handle, view: Gpu_Image_View_Handle, ok: bool) {
	if backend == nil || len(pixels) == 0 do return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false

	desc := Image_Description {
		format       = .R16G16B16A16_Sfloat,
		extent       = Image_Extent_2D{u32(size), u32(size)},
		mip_count    = 1,
		usage        = {.Sampled, .Transfer_Dst},
		array_layers = 1,
		samples      = 1,
		name         = "Environment.2D",
	}
	image = backend.create_image(desc)
	if image == GPU_IMAGE_INVALID {
		log.errorf("[BF_GPU] environment: %d² 2D image creation failed: %v", size, backend.last_error())
		return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false
	}
	view_desc := image_view_description_default(image, .View_2D, .R16G16B16A16_Sfloat)
	view = backend.create_image_view(view_desc)
	if view == GPU_IMAGE_VIEW_INVALID {
		backend.destroy_image(image)
		return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false
	}
	if !backend.upload_image(image, raw_data(pixels), u64(len(pixels) * size_of(f16)), 1) {
		backend.destroy_image_view(view)
		backend.destroy_image(image)
		return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false
	}
	return image, view, true
}

@(private)
env_create_cube :: proc(
	backend: ^GPU_Backend,
	size, mips: int,
	pixels: []f16,
) -> (image: Gpu_Image_Handle, view: Gpu_Image_View_Handle, ok: bool) {
	if backend == nil || len(pixels) == 0 do return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false

	desc := Image_Description {
		format       = .R16G16B16A16_Sfloat,
		extent       = Image_Extent_2D{u32(size), u32(size)},
		mip_count    = u32(mips),
		usage        = {.Sampled, .Transfer_Dst},
		array_layers = 6,
		samples      = 1,
		cube         = true,
		name         = "Environment.Cube",
	}
	image = backend.create_image(desc)
	if image == GPU_IMAGE_INVALID {
		log.errorf("[BF_GPU] environment: %d² cube image creation failed: %v", size, backend.last_error())
		return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false
	}

	view_desc := image_view_description_default(image, .View_Cube, .R16G16B16A16_Sfloat)
	view_desc.mip_count = u32(mips)
	view_desc.layer_count = 6
	view = backend.create_image_view(view_desc)
	if view == GPU_IMAGE_VIEW_INVALID {
		log.errorf("[BF_GPU] environment: %d² cube view creation failed: %v", size, backend.last_error())
		backend.destroy_image(image)
		return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false
	}

	if !backend.upload_image(image, raw_data(pixels), u64(len(pixels) * size_of(f16)), u32(mips)) {
		log.errorf("[BF_GPU] environment: %d² cube upload failed: %v", size, backend.last_error())
		backend.destroy_image_view(view)
		backend.destroy_image(image)
		return GPU_IMAGE_INVALID, GPU_IMAGE_VIEW_INVALID, false
	}
	return image, view, true
}

// gpu_environment_create builds, uploads and binds the environment cube. On
// failure it logs and leaves env.bindless INVALID_INDEX (analytic sky fallback).
gpu_environment_create :: proc(backend: ^GPU_Backend, env: ^Environment_GPU) -> bool {
	env.exposure = 1.0
	env.bindless = INVALID_INDEX
	if backend == nil ||
	   backend.create_image == nil ||
	   backend.create_image_view == nil ||
	   backend.create_sampler == nil ||
	   backend.upload_image == nil {
		return false
	}

	bake_start := time.tick_now()
	sync.mutex_lock(&ENV_ASYNC.lock)
	ENV_ASYNC.shutdown = false
	sync.mutex_unlock(&ENV_ASYNC.lock)
	source_path, _ := env_resolve_source_path()
	sky_size := env_sky_cube_size()

	// A warm cache stays synchronous: loading an .envcache is fast and keeps the
	// common start instant. Only a cold bake moves to the worker thread.
	bake: Env_Bake
	cache_path, cache_ok := env_bake_cache_path(source_path)
	if cache_ok {
		if cached, loaded := env_bake_cache_load(cache_path, source_path, sky_size); loaded {
			bake = cached
			log.infof("[BF_GPU] environment: loaded bake cache %q", cache_path)
		}
	}
	if bake.pixels != nil {
		ok := env_install_bake(backend, env, &bake, sky_size, ENV_CUBE_FACE_SIZE, ENV_CUBE_MIP_COUNT)
		if ok do ENV_RESOLVED_LEN = copy(ENV_RESOLVED_BUFFER[:], source_path)
		delete(bake.pixels)
		delete(bake.sky_pixels)
		delete(bake.irradiance_pixels)
		return ok
	}

	// Cold start: publish a low-resolution procedural cube immediately so the
	// first frames have IBL/sky, then bake the real HDR on the worker thread.
	fallback := env_build_fallback_bake()
	ok := env_install_bake(
		backend, env, &fallback, ENV_FALLBACK_FACE_SIZE,
		ENV_FALLBACK_FACE_SIZE, ENV_FALLBACK_MIP_COUNT,
	)
	if fallback.pixels != nil do delete(fallback.pixels)
	if fallback.sky_pixels != nil do delete(fallback.sky_pixels)
	if fallback.irradiance_pixels != nil do delete(fallback.irradiance_pixels)
	if !ok {
		env.bindless = INVALID_INDEX
		return false
	}
	env_async_request(source_path)
	// Record the requested source so an identical push from MapDB does not
	// discard this bake by superseding it with another job.
	ENV_RESOLVED_LEN = copy(ENV_RESOLVED_BUFFER[:], source_path)
	bake_ms := time.duration_milliseconds(time.tick_since(bake_start))
	log.infof(
		"[BF_GPU] environment: low-res fallback active (%d²), baking %q asynchronously (%.1fms)",
		ENV_FALLBACK_FACE_SIZE, source_path, bake_ms,
	)
	return true
}

// env_build_fallback_bake builds a tiny procedural sky cube used while a cold
// HDR bake runs on the worker.
@(private)
env_build_fallback_bake :: proc() -> Env_Bake {
	face := ENV_FALLBACK_FACE_SIZE
	base := env_build_base_cube_sized(nil, face)
	mips := env_build_base_mips_sized(base, face, ENV_FALLBACK_MIP_COUNT)
	bake := Env_Bake {
		pixels            = env_build_mip_chain_sized(mips[:ENV_FALLBACK_MIP_COUNT], face, ENV_FALLBACK_MIP_COUNT),
		sky_pixels        = env_build_sky_cube(nil, face),
		irradiance_pixels = env_build_irradiance_cube(mips[:ENV_FALLBACK_MIP_COUNT]),
		sun_direction     = env_normalize3({0.35, 0.85, 0.35}),
		sun_radiance      = {SUN_KEY_LUMINANCE, SUN_KEY_LUMINANCE * 0.94, SUN_KEY_LUMINANCE * 0.82},
	}
	env_free_base_mips(&mips, ENV_FALLBACK_MIP_COUNT)
	delete(base)
	return bake
}

// env_install_bake uploads a baked cube set and swaps it into env. Existing
// cubemaps stay valid until the new ones are ready; the old set is drained and
// released after a device wait so in-flight frames never sample freed images.
@(private)
env_install_bake :: proc(
	backend: ^GPU_Backend,
	env: ^Environment_GPU,
	bake: ^Env_Bake,
	sky_size, face_size, mip_count: int,
) -> bool {
	if bake == nil || bake.pixels == nil || bake.sky_pixels == nil || bake.irradiance_pixels == nil {
		return false
	}
	bake_start := time.tick_now()
	pixels := bake.pixels
	sky_pixels := bake.sky_pixels
	irr_pixels := bake.irradiance_pixels

	// Replacing a live environment rewrites bindless descriptors and destroys the
	// old images, so drain in-flight submissions first. Creating a fresh set on a
	// cold start (no old images) skips the wait.
	had_old := env.image != GPU_IMAGE_INVALID || env.sky_image != GPU_IMAGE_INVALID ||
		env.irradiance_image != GPU_IMAGE_INVALID
	if had_old && BF_GPU_STATE.vulkan.device != nil {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}

	image, view, image_ok := env_create_cube(backend, face_size, mip_count, pixels)
	if !image_ok do return false
	sky_image, sky_view, sky_ok := env_create_cube(backend, sky_size, 1, sky_pixels)
	if !sky_ok {
		backend.destroy_image_view(view)
		backend.destroy_image(image)
		return false
	}
	irr_image, irr_view, irr_ok := env_create_cube(backend, IRRADIANCE_CUBE_FACE_SIZE, 1, irr_pixels)
	if !irr_ok {
		backend.destroy_image_view(sky_view)
		backend.destroy_image(sky_image)
		backend.destroy_image_view(view)
		backend.destroy_image(image)
		return false
	}

	new_sampler := GPU_SAMPLER_INVALID
	sampler := env.sampler
	if sampler == GPU_SAMPLER_INVALID {
		sampler_desc := sampler_description_default()
		sampler_desc.address_u = .Clamp_To_Edge
		sampler_desc.address_v = .Clamp_To_Edge
		sampler_desc.address_w = .Clamp_To_Edge
		sampler_desc.max_lod = f32(ENV_CUBE_MIP_COUNT - 1)
		sampler = backend.create_sampler(sampler_desc)
		if sampler == GPU_SAMPLER_INVALID {
			log.errorf("[BF_GPU] environment: sampler creation failed: %v", backend.last_error())
			backend.destroy_image_view(irr_view)
			backend.destroy_image(irr_image)
			backend.destroy_image_view(sky_view)
			backend.destroy_image(sky_image)
			backend.destroy_image_view(view)
			backend.destroy_image(image)
			return false
		}
		new_sampler = sampler
	}

	brdf_image := env.brdf_lut_image
	brdf_view := env.brdf_lut_view
	new_brdf := false
	if brdf_image == GPU_IMAGE_INVALID {
		brdf_pixels := env_build_brdf_lut()
		defer delete(brdf_pixels)
		bi, bv, bok := env_create_2d(backend, BRDF_LUT_SIZE, brdf_pixels)
		if bok {
			brdf_image = bi
			brdf_view = bv
			new_brdf = true
		} else {
			log.warn("[BF_GPU] environment: BRDF LUT creation failed; using analytic fallback")
			brdf_image = GPU_IMAGE_INVALID
			brdf_view = GPU_IMAGE_VIEW_INVALID
		}
	}

	tex_index := INVALID_INDEX
	if vk_view, view_ok := VULKAN_IMAGE_VIEW_MAP[view]; view_ok {
		tex_index = vulkan_descriptor_bind_cube_texture(image, vk_view, .SHADER_READ_ONLY_OPTIMAL)
	}
	sam_index := INVALID_INDEX
	if env.sampler != GPU_SAMPLER_INVALID {
		sam_index = env.bindless >> 24
	} else if vk_sampler, sampler_ok := VULKAN_SAMPLER_MAP[sampler]; sampler_ok {
		sam_index = vulkan_descriptor_bind_sampler(sampler, vk_sampler)
	}
	if tex_index == INVALID_INDEX || sam_index == INVALID_INDEX {
		log.error("[BF_GPU] environment: bindless registration failed")
		if tex_index != INVALID_INDEX do vulkan_descriptor_unbind_cube_texture(image)
		if new_brdf {
			if brdf_view != GPU_IMAGE_VIEW_INVALID do backend.destroy_image_view(brdf_view)
			if brdf_image != GPU_IMAGE_INVALID do backend.destroy_image(brdf_image)
		}
		if new_sampler != GPU_SAMPLER_INVALID do backend.destroy_sampler(new_sampler)
		backend.destroy_image_view(irr_view)
		backend.destroy_image(irr_image)
		backend.destroy_image_view(sky_view)
		backend.destroy_image(sky_image)
		backend.destroy_image_view(view)
		backend.destroy_image(image)
		return false
	}

	// Swap out the previous cube set once nothing in flight can sample it.
	old_image := env.image
	old_view := env.view
	old_sky_image := env.sky_image
	old_sky_view := env.sky_view
	old_irr_image := env.irradiance_image
	old_irr_view := env.irradiance_view
	if old_image != GPU_IMAGE_INVALID || old_sky_image != GPU_IMAGE_INVALID ||
	   old_irr_image != GPU_IMAGE_INVALID {
		if old_image != GPU_IMAGE_INVALID {
			vulkan_descriptor_unbind_cube_texture(old_image)
			if old_view != GPU_IMAGE_VIEW_INVALID do backend.destroy_image_view(old_view)
			backend.destroy_image(old_image)
		}
		if old_sky_image != GPU_IMAGE_INVALID {
			if old_sky_view != GPU_IMAGE_VIEW_INVALID do backend.destroy_image_view(old_sky_view)
			backend.destroy_image(old_sky_image)
		}
		if old_irr_image != GPU_IMAGE_INVALID {
			if old_irr_view != GPU_IMAGE_VIEW_INVALID do backend.destroy_image_view(old_irr_view)
			backend.destroy_image(old_irr_image)
		}
	}

	env.image = image
	env.view = view
	env.sky_image = sky_image
	env.sky_view = sky_view
	env.irradiance_image = irr_image
	env.irradiance_view = irr_view
	if new_brdf {
		env.brdf_lut_image = brdf_image
		env.brdf_lut_view = brdf_view
	}
	env.sky_face_size = u32(sky_size)
	env.sampler = sampler
	env.bindless = (sam_index << 24) | (tex_index & 0x00FFFFFF)
	env.sun_direction = bake.sun_direction
	avg := env_average_radiance_sized(pixels, face_size, mip_count)
	luma := avg[0] * 0.2126 + avg[1] * 0.7152 + avg[2] * 0.0722
	env.exposure = ENV_EXPOSURE_KEY / max(luma, 1e-3)
	// Keep the key light's post-exposure intensity independent of the sky's
	// absolute brightness (a night HDRI otherwise gets a daytime-strength
	// moon once the auto exposure lifts the dim sky).
	sun_scale := clamp(luma / SUN_KEY_REFERENCE_LUMA, 0.001, 100.0)
	env.sun_radiance = {
		bake.sun_radiance[0] * sun_scale,
		bake.sun_radiance[1] * sun_scale,
		bake.sun_radiance[2] * sun_scale,
	}
	bake_ms := time.duration_milliseconds(time.tick_since(bake_start))
	log.infof(
		"[BF_GPU] environment cubemaps ready: prefilter=%d²x6/%dmips sky=%d²x6 irradiance=%d²x6 bindless=0x%08X avgRadiance=%.3f,%.3f,%.3f exposure=%.3f bake=%.1fms cached=%v",
		face_size, mip_count, sky_size, IRRADIANCE_CUBE_FACE_SIZE,
		env.bindless, avg[0], avg[1], avg[2], env.exposure, bake_ms, bake.from_cache,
	)
	if d := env.sun_direction; d[0] != 0 || d[1] != 0 || d[2] != 0 {
		c := env.sun_radiance
		log.infof("[BF_GPU] environment sun direction: %.3f,%.3f,%.3f colour: %.2f,%.2f,%.2f", d[0], d[1], d[2], c[0], c[1], c[2])
	}
	return true
}

// --- Asynchronous environment bake -----------------------------------------

@(private)
env_bake_job_free :: proc(job: ^Env_Bake_Job) {
	if job == nil do return
	if job.source_path != "" do delete(job.source_path, runtime.heap_allocator())
	if job.bake.pixels != nil do delete(job.bake.pixels, runtime.heap_allocator())
	if job.bake.sky_pixels != nil do delete(job.bake.sky_pixels, runtime.heap_allocator())
	if job.bake.irradiance_pixels != nil do delete(job.bake.irradiance_pixels, runtime.heap_allocator())
	free(job, runtime.heap_allocator())
}

@(private)
env_bake_compute :: proc(source_path: string, sky_size: int) -> Env_Bake {
	bake: Env_Bake
	cache_path, cache_ok := env_bake_cache_path(source_path)
	if cache_ok {
		if cached, loaded := env_bake_cache_load(cache_path, source_path, sky_size); loaded {
			log.infof("[BF_GPU] environment: loaded bake cache %q", cache_path)
			return cached
		}
	}
	if env_bake_cancelled() do return {}

	equirect: Env_Equirect
	src: ^Env_Equirect
	if len(source_path) > 0 {
		if loaded, load_ok := env_load_image(source_path); load_ok {
			equirect = loaded
			src = &equirect
			log.infof("[BF_GPU] environment source: %s", source_path)
		} else {
			log.warnf("[BF_GPU] environment: could not load %q; using procedural sky", source_path)
		}
	}
	if env_bake_cancelled() {
		if src != nil do delete(equirect.pixels)
		return {}
	}
	if src != nil {
		bake.sun_direction, bake.sun_radiance = env_find_sun(equirect)
	}
	if env_bake_cancelled() {
		if src != nil do delete(equirect.pixels)
		return {}
	}

	base := env_build_base_cube_sized(src, ENV_CUBE_FACE_SIZE)
	if base == nil {
		if src != nil do delete(equirect.pixels)
		return {}
	}
	mips := env_build_base_mips_sized(base, ENV_CUBE_FACE_SIZE, ENV_CUBE_MIP_COUNT)
	if !env_bake_cancelled() {
		bake.pixels = env_build_mip_chain_sized(mips[:], ENV_CUBE_FACE_SIZE, ENV_CUBE_MIP_COUNT)
	}
	if !env_bake_cancelled() {
		bake.sky_pixels = env_build_sky_cube(src, sky_size)
	}
	if !env_bake_cancelled() {
		bake.irradiance_pixels = env_build_irradiance_cube(mips[:])
	}
	env_free_base_mips(&mips, ENV_CUBE_MIP_COUNT)
	delete(base)
	if src != nil do delete(equirect.pixels)

	if env_bake_cancelled() || bake.pixels == nil || bake.sky_pixels == nil || bake.irradiance_pixels == nil {
		if bake.pixels != nil do delete(bake.pixels)
		if bake.sky_pixels != nil do delete(bake.sky_pixels)
		if bake.irradiance_pixels != nil do delete(bake.irradiance_pixels)
		return {}
	}
	if cache_ok && src != nil {
		env_bake_cache_store(cache_path, source_path, bake, sky_size)
	}
	return bake
}

@(private)
env_bake_worker :: proc(job: ^Env_Bake_Job) {
	context = runtime.default_context()
	context.allocator = runtime.heap_allocator()
	job.bake = env_bake_compute(job.source_path, job.sky_size)
	job.cancelled = env_bake_cancelled()
	sync.atomic_store(&job.done, true)
}

@(private)
env_async_spawn_locked :: proc(source_path: string) {
	// Caller holds ENV_ASYNC.lock.
	ENV_ASYNC.generation += 1
	sync.atomic_store(&ENV_BAKE_CANCEL, false)
	job := new(Env_Bake_Job, runtime.heap_allocator())
	job^ = Env_Bake_Job {
		source_path = strings.clone(source_path, runtime.heap_allocator()),
		sky_size    = env_sky_cube_size(),
		generation  = ENV_ASYNC.generation,
	}
	ENV_ASYNC.job = job
	started := thread.create_and_start_with_poly_data(job, env_bake_worker, name = "BF_GPU.EnvBake")
	if started == nil {
		// No worker available: compute under the heap allocator so the job still
		// frees uniformly in env_bake_job_free on the next poll.
		saved := context.allocator
		context.allocator = runtime.heap_allocator()
		job.bake = env_bake_compute(job.source_path, job.sky_size)
		context.allocator = saved
		job.cancelled = env_bake_cancelled()
		sync.atomic_store(&job.done, true)
		ENV_ASYNC.thread = nil
	} else {
		ENV_ASYNC.thread = started
	}
}

@(private)
env_async_request :: proc(source_path: string) {
	sync.mutex_lock(&ENV_ASYNC.lock)
	if ENV_ASYNC.shutdown {
		sync.mutex_unlock(&ENV_ASYNC.lock)
		return
	}
	// Coalesce identical requests: MapDB re-pushes the project default on map
	// load and superseding the in-flight bake would throw away the cold result.
	if ENV_ASYNC.pending {
		if ENV_ASYNC.pending_source == source_path {
			sync.mutex_unlock(&ENV_ASYNC.lock)
			return
		}
	} else if ENV_ASYNC.job != nil && ENV_ASYNC.job.source_path == source_path {
		sync.mutex_unlock(&ENV_ASYNC.lock)
		return
	} else if ENV_ASYNC.job == nil && source_path == string(ENV_RESOLVED_BUFFER[:ENV_RESOLVED_LEN]) {
		sync.mutex_unlock(&ENV_ASYNC.lock)
		return
	}
	if ENV_ASYNC.thread != nil || ENV_ASYNC.job != nil {
		// A newer source supersedes the in-flight bake; its result will be dropped.
		ENV_ASYNC.generation += 1
		if ENV_ASYNC.pending_source != "" do delete(ENV_ASYNC.pending_source, runtime.heap_allocator())
		ENV_ASYNC.pending_source = strings.clone(source_path, runtime.heap_allocator())
		ENV_ASYNC.pending = true
		sync.mutex_unlock(&ENV_ASYNC.lock)
		return
	}
	env_async_spawn_locked(source_path)
	sync.mutex_unlock(&ENV_ASYNC.lock)
}

// gpu_environment_poll_bake installs a finished background bake and starts any
// newer queued source. Call once per frame before scene descriptors are updated.
gpu_environment_poll_bake :: proc(backend: ^GPU_Backend, env: ^Environment_GPU) -> bool {
	if backend == nil || env == nil do return false
	install_job: ^Env_Bake_Job
	sync.mutex_lock(&ENV_ASYNC.lock)
	if ENV_ASYNC.job != nil && sync.atomic_load(&ENV_ASYNC.job.done) {
		if ENV_ASYNC.thread != nil {
			thread.join(ENV_ASYNC.thread)
			thread.destroy(ENV_ASYNC.thread)
			ENV_ASYNC.thread = nil
		}
		job := ENV_ASYNC.job
		ENV_ASYNC.job = nil
		if job.generation == ENV_ASYNC.generation && !job.cancelled && job.bake.pixels != nil {
			install_job = job
		} else {
			env_bake_job_free(job)
		}
		if ENV_ASYNC.pending && !ENV_ASYNC.shutdown {
			src := ENV_ASYNC.pending_source
			ENV_ASYNC.pending_source = ""
			ENV_ASYNC.pending = false
			env_async_spawn_locked(src)
			delete(src, runtime.heap_allocator())
		}
	}
	sync.mutex_unlock(&ENV_ASYNC.lock)

	if install_job == nil do return false
	changed := false
	if env_install_bake(
		backend, env, &install_job.bake, install_job.sky_size,
		ENV_CUBE_FACE_SIZE, ENV_CUBE_MIP_COUNT,
	) {
		ENV_RESOLVED_LEN = copy(ENV_RESOLVED_BUFFER[:], install_job.source_path)
		if BF_GPU_STATE.module.initialized {
			BF_GPU_STATE.module.frame_ctx.frame_ctx.active_environment_index = env.bindless
		}
		changed = true
	} else {
		log.warn("[BF_GPU] environment: async bake upload failed; keeping the current cubemaps")
	}
	env_bake_job_free(install_job)
	return changed
}

@(private)
env_async_shutdown :: proc() {
	sync.mutex_lock(&ENV_ASYNC.lock)
	ENV_ASYNC.shutdown = true
	sync.atomic_store(&ENV_BAKE_CANCEL, true)
	if ENV_ASYNC.pending_source != "" do delete(ENV_ASYNC.pending_source, runtime.heap_allocator())
	ENV_ASYNC.pending_source = ""
	ENV_ASYNC.pending = false
	worker := ENV_ASYNC.thread
	job := ENV_ASYNC.job
	ENV_ASYNC.thread = nil
	ENV_ASYNC.job = nil
	sync.mutex_unlock(&ENV_ASYNC.lock)
	if worker != nil {
		thread.join(worker)
		thread.destroy(worker)
	}
	if job != nil do env_bake_job_free(job)
	sync.mutex_lock(&ENV_ASYNC.lock)
	ENV_ASYNC.generation += 1
	ENV_ASYNC.shutdown = false
	sync.mutex_unlock(&ENV_ASYNC.lock)
	sync.atomic_store(&ENV_BAKE_CANCEL, false)
}

// gpu_environment_destroy releases the environment cube handles.
gpu_environment_destroy :: proc(backend: ^GPU_Backend, env: ^Environment_GPU) {
	env_async_shutdown()
	if backend == nil do return
	if env.sampler != GPU_SAMPLER_INVALID {
		backend.destroy_sampler(env.sampler)
	}
	if env.view != GPU_IMAGE_VIEW_INVALID {
		backend.destroy_image_view(env.view)
	}
	if env.image != GPU_IMAGE_INVALID {
		backend.destroy_image(env.image)
	}
	if env.sky_view != GPU_IMAGE_VIEW_INVALID {
		backend.destroy_image_view(env.sky_view)
	}
	if env.sky_image != GPU_IMAGE_INVALID {
		backend.destroy_image(env.sky_image)
	}
	if env.irradiance_view != GPU_IMAGE_VIEW_INVALID {
		backend.destroy_image_view(env.irradiance_view)
	}
	if env.irradiance_image != GPU_IMAGE_INVALID {
		backend.destroy_image(env.irradiance_image)
	}
	if env.brdf_lut_view != GPU_IMAGE_VIEW_INVALID {
		backend.destroy_image_view(env.brdf_lut_view)
	}
	if env.brdf_lut_image != GPU_IMAGE_INVALID {
		backend.destroy_image(env.brdf_lut_image)
	}
	env^ = Environment_GPU{bindless = INVALID_INDEX}
}

// -------------------------------
// Source resolution.
// -------------------------------

// Resolves a relative source path against the executable directory and the
// project root next to it, so a launcher whose working directory differs (rune
// runs from Project/rbs) still finds the project's files.
@(private)
env_resolve_relative :: proc(path: string) -> (resolved: string, ok: bool) {
	if len(path) == 0 || filepath.is_abs(path) do return "", false

	exe_dir, exe_err := os.get_executable_directory(context.allocator)
	if exe_err != nil do return "", false
	defer delete(exe_dir)

	joined, join_err := filepath.join({exe_dir, path}, context.allocator)
	if join_err == nil {
		if os.exists(joined) {
			return joined, true
		}
		delete(joined)
	}

	root, root_err := filepath.join({exe_dir, "..", ".."}, context.allocator)
	if root_err != nil do return "", false
	defer delete(root)

	joined, join_err = filepath.join({root, path}, context.allocator)
	if join_err == nil {
		if os.exists(joined) {
			return joined, true
		}
		delete(joined)
	}
	return "", false
}

@(private)
env_scan_dir :: proc(dir: string) -> (path: string, ok: bool) {
	if found, found_ok := env_find_image(dir); found_ok {
		return found, true
	}
	if filepath.is_abs(dir) do return "", false

	exe_dir, exe_err := os.get_executable_directory(context.allocator)
	if exe_err != nil do return "", false
	defer delete(exe_dir)

	joined, join_err := filepath.join({exe_dir, dir}, context.allocator)
	if join_err == nil {
		if found, found_ok := env_find_image(joined); found_ok {
			return found, true
		}
		delete(joined)
	}

	root, root_err := filepath.join({exe_dir, "..", ".."}, context.allocator)
	if root_err != nil do return "", false
	defer delete(root)

	joined, join_err = filepath.join({root, dir}, context.allocator)
	if join_err == nil {
		if found, found_ok := env_find_image(joined); found_ok {
			return found, true
		}
		delete(joined)
	}
	return "", false
}

// Picks the equirect HDR to bake from without decoding it, so a valid bake cache
// can be reused. Accepts Radiance (.hdr) and OpenEXR (.exr). "" = procedural sky.
@(private)
env_resolve_source_path :: proc() -> (path: string, ok: bool) {
	// 1. Explicit environment override.
	if p := os.get_env_alloc("BF_ENV_HDR", context.allocator); len(p) > 0 {
		if os.exists(p) {
			return p, true
		}
		if resolved, resolved_ok := env_resolve_relative(p); resolved_ok {
			return resolved, true
		}
		log.warnf("[BF_GPU] environment: BF_ENV_HDR=%q does not exist; falling back", p)
	}

	// 2. Project setting (stored absolute by the editor).
	if len(ENV_SOURCE_OVERRIDE) > 0 {
		if os.exists(ENV_SOURCE_OVERRIDE) {
			return ENV_SOURCE_OVERRIDE, true
		}
		if resolved, resolved_ok := env_resolve_relative(ENV_SOURCE_OVERRIDE); resolved_ok {
			return resolved, true
		}
		log.warnf(
			"[BF_GPU] environment: source %q does not exist; falling back",
			ENV_SOURCE_OVERRIDE,
		)
	}

	// 3. Scan a few conventional locations for the first *.hdr / *.exr.
	dirs := [?]string {
		"assets/env",
		"bin/Debug/assets/env",
		"import/env",
		"bin/Debug/import/env",
		"assets",
		"import",
	}
	for dir in dirs {
		if found, found_ok := env_scan_dir(dir); found_ok {
			return found, true
		}
	}

	log.info("[BF_GPU] environment: no HDR found; using procedural sky")
	return "", false
}

// env_bake_cache_path returns the cache file for a resolved source (next to the
// HDR). BF_ENV_CACHE overrides the location; "off"/"0"/"none" disable it.
@(private)
env_bake_cache_path :: proc(source_path: string) -> (path: string, ok: bool) {
	if override := os.get_env_alloc("BF_ENV_CACHE", context.allocator); len(override) > 0 {
		if override == "off" || override == "0" || override == "none" {
			return "", false
		}
		return override, true
	}
	if len(source_path) == 0 do return "", false
	joined, join_err := strings.concatenate({source_path, ".envcache"}, context.allocator)
	if join_err != nil do return "", false
	return joined, true
}

// env_source_identity fingerprints the HDR so an edited file invalidates the
// cache. The procedural sky has no file; its identity is the zero pair.
@(private)
env_source_identity :: proc(source_path: string) -> (size: i64, mtime_ns: i64, ok: bool) {
	if len(source_path) == 0 do return 0, 0, true
	info, stat_err := os.stat(source_path, context.allocator)
	if stat_err != nil do return 0, 0, false
	defer os.file_info_delete(info, context.allocator)
	return info.size, time.time_to_unix_nano(info.modification_time), true
}

// RGBA16F payload size for the fixed prefiltered cube configuration.
@(private)
env_chain_byte_size :: proc() -> int {
	texels := 0
	for m in 0 ..< ENV_CUBE_MIP_COUNT {
		s := max(ENV_CUBE_FACE_SIZE >> u32(m), 1)
		texels += s * s
	}
	return texels * 6 * 4 * size_of(f16)
}

@(private)
env_sky_byte_size :: proc(sky_size: int) -> int {
	return sky_size * sky_size * 6 * 4 * size_of(f16)
}

@(private)
env_irradiance_byte_size :: proc() -> int {
	return IRRADIANCE_CUBE_FACE_SIZE * IRRADIANCE_CUBE_FACE_SIZE * 6 * 4 * size_of(f16)
}

// Returns the baked chain when the file matches this build's parameters and the
// source fingerprint; a missing / stale / corrupt file is a cache miss.
@(private)
env_bake_cache_load :: proc(path, source_path: string, sky_size: int) -> (bake: Env_Bake, ok: bool) {
	data, read_err := os.read_entire_file(path, context.allocator)
	if read_err != nil do return {}, false
	defer delete(data)
	sky_bytes := env_sky_byte_size(sky_size)
	if len(data) != size_of(Env_Bake_Header) + sky_bytes + env_irradiance_byte_size() + env_chain_byte_size() do return {}, false

	header: Env_Bake_Header
	mem.copy(&header, raw_data(data), size_of(Env_Bake_Header))
	if header.magic != ENV_BAKE_CACHE_MAGIC ||
	   header.version != ENV_BAKE_CACHE_VERSION ||
	   header.face_size != u32(ENV_CUBE_FACE_SIZE) ||
	   header.mip_count != u32(ENV_CUBE_MIP_COUNT) ||
	   header.samples != u32(ENV_PREFILTER_SAMPLES) ||
	   header.sky_face_size != u32(sky_size) ||
	   header.irradiance_face_size != u32(IRRADIANCE_CUBE_FACE_SIZE) ||
	   header.sun_band_stride != u32(SUN_BAND_STRIDE) ||
	   header.source_path_hash != fnv1a_string(source_path) ||
	   header.radiance_max != ENV_RADIANCE_MAX ||
	   header.sun_band_fraction != SUN_BAND_FRACTION ||
	   header.sun_key_luminance != SUN_KEY_LUMINANCE {
		return {}, false
	}
	size, mtime_ns, identity_ok := env_source_identity(source_path)
	if !identity_ok || header.source_size != size || header.source_mtime_ns != mtime_ns {
		return {}, false
	}

	payload := data[size_of(Env_Bake_Header):]
	irradiance_bytes := env_irradiance_byte_size()
	sky_pixels := make([]f16, sky_bytes / size_of(f16))
	mem.copy(raw_data(sky_pixels), raw_data(payload), sky_bytes)
	irradiance_pixels := make([]f16, irradiance_bytes / size_of(f16))
	mem.copy(raw_data(irradiance_pixels), raw_data(payload[sky_bytes:]), irradiance_bytes)
	chain_bytes := env_chain_byte_size()
	pixels := make([]f16, chain_bytes / size_of(f16))
	mem.copy(raw_data(pixels), raw_data(payload[sky_bytes + irradiance_bytes:]), chain_bytes)
	return Env_Bake {
		pixels            = pixels,
		sky_pixels        = sky_pixels,
		irradiance_pixels = irradiance_pixels,
		sun_direction     = header.sun_direction,
		sun_radiance      = header.sun_radiance,
		from_cache        = true,
	}, true
}

// Writes the chain for the next start. Failure is non-fatal.
@(private)
env_bake_cache_store :: proc(path, source_path: string, bake: Env_Bake, sky_size: int) {
	size, mtime_ns, identity_ok := env_source_identity(source_path)
	if !identity_ok do return

	header := Env_Bake_Header {
		magic                = ENV_BAKE_CACHE_MAGIC,
		version              = ENV_BAKE_CACHE_VERSION,
		face_size            = u32(ENV_CUBE_FACE_SIZE),
		mip_count            = u32(ENV_CUBE_MIP_COUNT),
		samples              = u32(ENV_PREFILTER_SAMPLES),
		sky_face_size        = u32(sky_size),
		irradiance_face_size = u32(IRRADIANCE_CUBE_FACE_SIZE),
		sun_band_stride      = u32(SUN_BAND_STRIDE),
		source_size          = size,
		source_mtime_ns      = mtime_ns,
		source_path_hash     = fnv1a_string(source_path),
		sun_direction        = bake.sun_direction,
		sun_radiance         = bake.sun_radiance,
		radiance_max         = ENV_RADIANCE_MAX,
		sun_band_fraction    = SUN_BAND_FRACTION,
		sun_key_luminance    = SUN_KEY_LUMINANCE,
	}
	payload_bytes := len(bake.sky_pixels) * size_of(f16) + len(bake.irradiance_pixels) * size_of(f16) + len(bake.pixels) * size_of(f16)
	blob := make([]byte, size_of(Env_Bake_Header) + payload_bytes)
	defer delete(blob)
	mem.copy(raw_data(blob), &header, size_of(Env_Bake_Header))
	off := size_of(Env_Bake_Header)
	sky_bytes := len(bake.sky_pixels) * size_of(f16)
	mem.copy(raw_data(blob[off:]), raw_data(bake.sky_pixels), sky_bytes)
	off += sky_bytes
	irradiance_bytes := len(bake.irradiance_pixels) * size_of(f16)
	mem.copy(raw_data(blob[off:]), raw_data(bake.irradiance_pixels), irradiance_bytes)
	off += irradiance_bytes
	mem.copy(raw_data(blob[off:]), raw_data(bake.pixels), len(bake.pixels) * size_of(f16))
	if write_err := os.write_entire_file(path, blob); write_err != nil {
		log.warnf("[BF_GPU] environment: could not write bake cache %q: %v", path, write_err)
		return
	}
	log.infof("[BF_GPU] environment: wrote bake cache %q (%d bytes)", path, len(blob))
}

// env_load_image dispatches by extension to the Radiance or OpenEXR decoder.
@(private)
env_load_image :: proc(path: string) -> (Env_Equirect, bool) {
	if strings_has_suffix_ci(path, ".exr") {
		return env_load_exr(path)
	}
	return env_load_hdr(path)
}

@(private)
env_find_image :: proc(dir: string) -> (path: string, ok: bool) {
	if !os.exists(dir) do return "", false
	entries, err := os.read_all_directory_by_path(dir, context.allocator)
	if err != nil do return "", false
	defer {
		for e in entries do os.file_info_delete(e, context.allocator)
		delete(entries)
	}
	for e in entries {
		if e.type != .Regular do continue
		if !strings_has_suffix_ci(e.name, ".hdr") && !strings_has_suffix_ci(e.name, ".exr") do continue
		joined, join_err := filepath.join({dir, e.name})
		if join_err != nil do continue
		return joined, true
	}
	return "", false
}

// Case-insensitive suffix test (the filepath helpers do not provide one).
@(private)
strings_has_suffix_ci :: proc(s, suffix: string) -> bool {
	if len(s) < len(suffix) do return false
	offset := len(s) - len(suffix)
	for i in 0 ..< len(suffix) {
		a := s[offset + i]
		b := suffix[i]
		if a >= 'A' && a <= 'Z' do a += 'a' - 'A'
		if b >= 'A' && b <= 'Z' do b += 'a' - 'A'
		if a != b do return false
	}
	return true
}

// -------------------------------
// Radiance RGBE (.hdr) decoding.
// -------------------------------

// Decodes a Radiance RGBE file into linear RGB f32 (new-style RLE and legacy
// flat encoding; rows stored top-down regardless of file Y orientation).
env_load_hdr :: proc(path: string) -> (eq: Env_Equirect, ok: bool) {
	content, read_err := os.read_entire_file_from_path(path, context.allocator)
	if read_err != nil do return {}, false
	defer delete(content)

	pos := 0
	// Header: lines until a blank line.
	for pos < len(content) {
		line_end := index_byte(content, pos, '\n')
		if line_end < 0 do return {}, false
		line := string(content[pos:line_end])
		pos = line_end + 1
		if len(line) == 0 do break
	}

	// Resolution line: e.g. "-Y 1024 +X 2048".
	line_end := index_byte(content, pos, '\n')
	if line_end < 0 do return {}, false
	res_line := string(content[pos:line_end])
	pos = line_end + 1

	width, height, y_top_down, res_ok := env_parse_resolution(res_line)
	if !res_ok || width <= 0 || height <= 0 do return {}, false

	pixels := make([]f32, width * height * 3)
	row := make([]u8, width * 4)
	defer delete(row)

	for y in 0 ..< height {
		if pos >= len(content) do break
		if pos + 4 > len(content) do break
		b0 := content[pos+0]
		b1 := content[pos+1]
		b2 := content[pos+2]
		b3 := content[pos+3]

		dst_row := y
		if !y_top_down do dst_row = height - 1 - y

		if width >= 8 && width < 32768 && b0 == 2 && b1 == 2 && (b2 & 0x80) == 0 {
			scan_width := (int(b2) << 8) | int(b3)
			pos += 4
			if scan_width != width do return {}, false
			for channel in 0 ..< 4 {
				x := 0
				for x < width {
					if pos >= len(content) do return {}, false
					count := int(content[pos]); pos += 1
					if count > 128 {
						run := count - 128
						if pos >= len(content) do return {}, false
						val := content[pos]; pos += 1
						for k in 0 ..< run {
							if x >= width do break
							row[channel * width + x] = val
							x += 1
						}
					} else {
						for k in 0 ..< count {
							if pos >= len(content) do return {}, false
							if x >= width do break
							row[channel * width + x] = content[pos]
							pos += 1
							x += 1
						}
					}
				}
			}
		} else {
			// Flat: the four peeked bytes are pixel 0, then width-1 pixels.
			row[0] = b0; row[width + 0] = b1; row[width*2 + 0] = b2; row[width*3 + 0] = b3
			pos += 4
			for x in 1 ..< width {
				if pos + 4 > len(content) do break
				row[x] = content[pos+0]
				row[width + x] = content[pos+1]
				row[width*2 + x] = content[pos+2]
				row[width*3 + x] = content[pos+3]
				pos += 4
			}
		}

		base := dst_row * width * 3
		for x in 0 ..< width {
			e := math.pow(2.0, f32(row[width*3 + x]) - 136.0)
			pixels[base + x*3 + 0] = f32(row[x]) * e
			pixels[base + x*3 + 1] = f32(row[width + x]) * e
			pixels[base + x*3 + 2] = f32(row[width*2 + x]) * e
		}
	}

	return Env_Equirect{pixels = pixels, width = width, height = height}, true
}

@(private)
env_parse_resolution :: proc(line: string) -> (width, height: int, y_top_down: bool, ok: bool) {
	tokens: [4]string
	count := 0
	start := 0
	for i in 0 ..< len(line) {
		if line[i] == ' ' || line[i] == '\t' {
			if i > start {
				if count < 4 { tokens[count] = line[start:i] }
				count += 1
			}
			start = i + 1
		}
	}
	if start < len(line) {
		if count < 4 { tokens[count] = line[start:] }
		count += 1
	}
	if count < 4 do return 0, 0, true, false

	// Expect <Ysign><Ydigits> <height> <Xsign><Xdigits> <width>.
	y_axis := tokens[0]
	x_axis := tokens[2]
	if len(y_axis) == 0 || len(x_axis) == 0 do return 0, 0, true, false
	if y_axis[0] == '-' {
		y_top_down = true
	} else if y_axis[0] == '+' {
		y_top_down = false
	} else {
		return 0, 0, true, false
	}
	h := parse_int_positive(tokens[1])
	w := parse_int_positive(tokens[3])
	if h <= 0 || w <= 0 do return 0, 0, true, false
	return w, h, y_top_down, true
}

@(private)
parse_int_positive :: proc(s: string) -> int {
	value := 0
	for i in 0 ..< len(s) {
		c := s[i]
		if c < '0' || c > '9' do break
		value = value * 10 + int(c - '0')
	}
	return value
}

@(private)
index_byte :: proc(data: []u8, from: int, needle: u8) -> int {
	for i in from ..< len(data) {
		if data[i] == needle do return i
	}
	return -1
}

// -------------------------------
// OpenEXR (.exr) decoding via OpenEXRCore.
// -------------------------------

// Decodes a scanline RGBA/RGB (or luminance) OpenEXR image into linear RGB f32.
// R, G, B are requested as interleaved float; storage conversion is in the lib.
env_load_exr :: proc(path: string) -> (eq: Env_Equirect, ok: bool) {
	cpath := strings.clone_to_cstring(path, context.allocator)
	defer delete(cpath)

	ctxt: oexr.context_t
	if oexr.start_read(&ctxt, cpath, nil) != .SUCCESS {
		log.errorf("[BF_GPU] environment: OpenEXR start_read failed for %q", path)
		return {}, false
	}
	defer oexr.finish(&ctxt)

	part_count: c.int
	if oexr.get_count(ctxt, &part_count) != .SUCCESS || part_count < 1 {
		return {}, false
	}

	dw: oexr.attr_box2i_t
	if oexr.get_data_window(ctxt, 0, &dw) != .SUCCESS {
		return {}, false
	}
	x0 := int(dw.min[0]); y0 := int(dw.min[1])
	x1 := int(dw.max[0]); y1 := int(dw.max[1])
	w := x1 - x0 + 1
	h := y1 - y0 + 1
	if w <= 0 || h <= 0 do return {}, false

	chlist: ^oexr.attr_chlist_t
	if oexr.get_channels(ctxt, 0, &chlist) != .SUCCESS || chlist == nil {
		return {}, false
	}

	r_idx, g_idx, b_idx, y_idx := -1, -1, -1, -1
	for i in 0 ..< int(chlist.num_channels) {
		name := chlist.entries[i].name.str
		if name == nil do continue
		switch string(name) {
		case "R": r_idx = i
		case "G": g_idx = i
		case "B": b_idx = i
		case "Y": y_idx = i
		}
	}
	luma_only := r_idx < 0 && y_idx >= 0
	if !luma_only && (r_idx < 0 || g_idx < 0 || b_idx < 0) {
		log.error("[BF_GPU] environment: EXR has no R/G/B channels")
		return {}, false
	}

	pixels := make([]f32, w * h * 3)
	base_ptr := uintptr(raw_data(pixels))
	row_stride := i32(w * 3 * 4)

	spc: i32
	if oexr.get_scanlines_per_chunk(ctxt, 0, &spc) != .SUCCESS || spc <= 0 {
		spc = 1
	}

	y := c.int(y0)
	for y <= c.int(y1) {
		cinfo: oexr.chunk_info_t
		if oexr.read_scanline_chunk_info(ctxt, 0, y, &cinfo) != .SUCCESS {
			delete(pixels)
			return {}, false
		}

		pipe := oexr.DECODE_PIPELINE_INITIALIZER
		if oexr.decoding_initialize(ctxt, 0, &cinfo, &pipe) != .SUCCESS {
			delete(pixels)
			return {}, false
		}

		dst_row := int(cinfo.start_y) - y0
		if dst_row < 0 do dst_row = 0
		if dst_row >= h do dst_row = h - 1

		for i in 0 ..< int(pipe.channel_count) {
			ch := &pipe.channels[i]
			if ch.channel_name == nil do continue
			comp := -1
			switch string(ch.channel_name) {
			case "R": comp = 0
			case "G": comp = 1
			case "B": comp = 2
			case "Y": comp = 0
			}
			if comp < 0 do continue
			ch.user_data_type = u16(oexr.pixel_type_t.FLOAT)
			ch.user_bytes_per_element = 4
			ch.user_pixel_stride = 12
			ch.user_line_stride = row_stride
			byte_off := ((dst_row * w) * 3 + comp) * 4
			ch.decode_to_ptr = cast(^u8)rawptr(base_ptr + uintptr(byte_off))
		}

		if oexr.decoding_choose_default_routines(ctxt, 0, &pipe) != .SUCCESS {
			oexr.decoding_destroy(ctxt, &pipe)
			delete(pixels)
			return {}, false
		}
		if oexr.decoding_run(ctxt, 0, &pipe) != .SUCCESS {
			oexr.decoding_destroy(ctxt, &pipe)
			delete(pixels)
			return {}, false
		}
		oexr.decoding_destroy(ctxt, &pipe)

		y += c.int(spc)
	}

	if luma_only {
		for i in 0 ..< w * h {
			v := pixels[i * 3]
			pixels[i * 3 + 1] = v
			pixels[i * 3 + 2] = v
		}
	}

	return Env_Equirect{pixels = pixels, width = w, height = h}, true
}

// -------------------------------
// Cube baking.
// -------------------------------

// GGX prefilter sample count (baked once at load; wider mips are already blurred).
ENV_PREFILTER_SAMPLES :: 32

// Bump whenever the prefiltered output changes (kernel, sample pattern, face
// convention). The cache header also carries the bake parameters.
ENV_BAKE_CACHE_VERSION :: 8

// Arbitrary marker that rejects a truncated or foreign file sharing the name.
ENV_BAKE_CACHE_MAGIC :: u64(0x4246454E56453131)

// Env_Bake is the built (or loaded) cubemap set: prefiltered chain, sharp sky
// base and diffuse irradiance (all layer-major RGBA16F), plus key-light values.
Env_Bake :: struct {
	pixels:            []f16,
	sky_pixels:        []f16,
	irradiance_pixels: []f16,
	sun_direction:     [3]f32,
	sun_radiance:      [3]f32,
	from_cache:        bool,
}

// Env_Bake_Header prefixes the cached payload, recording every input that changes
// the baked texels. The payload follows uncompressed, layer-major RGBA16F.
Env_Bake_Header :: struct #packed {
	magic:                u64,
	version:              u32,
	face_size:            u32,
	mip_count:            u32,
	samples:              u32,
	sky_face_size:        u32,
	irradiance_face_size: u32,
	sun_band_stride:      u32,
	source_size:          i64,
	source_mtime_ns:      i64,
	source_path_hash:     u64,
	sun_direction:        [3]f32,
	sun_radiance:         [3]f32,
	radiance_max:         f32,
	sun_band_fraction:    f32,
	sun_key_luminance:    f32,
}

// Face-major RGB f32 base radiance cube at the requested face resolution.
@(private)
env_build_base_cube_sized :: proc(equirect: ^Env_Equirect, face_size: int) -> []f32 {
	base := make([]f32, 6 * face_size * face_size * 3)
	for face in 0 ..< 6 {
		if env_bake_cancelled() {
			delete(base)
			return nil
		}
		for y in 0 ..< face_size {
			if env_bake_cancelled() {
				delete(base)
				return nil
			}
			for x in 0 ..< face_size {
				u := (f32(x) + 0.5) / f32(face_size) * 2.0 - 1.0
				v := (f32(y) + 0.5) / f32(face_size) * 2.0 - 1.0
				dir := env_cube_direction(face, u, v)
				c := equirect != nil ? env_equirect_sample(equirect^, dir) : env_sky_radiance(dir)
				o := (face * face_size * face_size + y * face_size + x) * 3
				c = env_sanitize_radiance(c)
				base[o + 0] = c[0]
				base[o + 1] = c[1]
				base[o + 2] = c[2]
			}
		}
	}
	return base
}

@(private)
env_build_base_cube :: proc(equirect: ^Env_Equirect) -> []f32 {
	return env_build_base_cube_sized(equirect, ENV_CUBE_FACE_SIZE)
}

// Box-filtered face-major cube mip chain. Level 0 is the caller-owned base
// slice; levels 1.. mip_count-1 are allocated here.
@(private)
Env_Base_Mip :: struct {
	data: []f32,
	size: int,
}

@(private)
env_free_base_mips :: proc(mips: ^[ENV_CUBE_MIP_COUNT]Env_Base_Mip, mip_count: int) {
	for m in 1 ..< mip_count {
		if mips[m].data != nil do delete(mips[m].data)
	}
}

@(private)
env_build_base_mips_sized :: proc(
	base: []f32, face_size, mip_count: int,
) -> (mips: [ENV_CUBE_MIP_COUNT]Env_Base_Mip) {
	mips[0] = Env_Base_Mip{data = base, size = face_size}
	for level in 1 ..< mip_count {
		if env_bake_cancelled() do return mips
		prev := mips[level - 1]
		size := max(prev.size / 2, 1)
		data := make([]f32, 6 * size * size * 3)
		for face in 0 ..< 6 {
			if env_bake_cancelled() do return mips
			for y in 0 ..< size {
				for x in 0 ..< size {
					sum: [3]f32
					for dy in 0 ..< 2 {
						for dx in 0 ..< 2 {
							px := min(x * 2 + dx, prev.size - 1)
							py := min(y * 2 + dy, prev.size - 1)
							o := (face * prev.size * prev.size + py * prev.size + px) * 3
							sum[0] += prev.data[o + 0]
							sum[1] += prev.data[o + 1]
							sum[2] += prev.data[o + 2]
						}
					}
					o := (face * size * size + y * size + x) * 3
					data[o + 0] = sum[0] * 0.25
					data[o + 1] = sum[1] * 0.25
					data[o + 2] = sum[2] * 0.25
				}
			}
		}
		mips[level] = Env_Base_Mip{data = data, size = size}
	}
	return mips
}

@(private)
env_build_base_mips :: proc(base: []f32) -> (mips: [ENV_CUBE_MIP_COUNT]Env_Base_Mip) {
	return env_build_base_mips_sized(base, ENV_CUBE_FACE_SIZE, ENV_CUBE_MIP_COUNT)
}

// Returns a layer-major, tightly packed RGBA16F payload: every mip of face 0,
// then face 1, and so on. Mip 0 is sharp; coarser mips are GGX-prefiltered for
// split-sum roughness selection. tight packed
@(private)
env_build_mip_chain_sized :: proc(
	base_mips: []Env_Base_Mip, face_size, mip_count: int,
) -> []f16 {
	total_texels := 0
	for m in 0 ..< mip_count {
		s := max(face_size >> u32(m), 1)
		total_texels += s * s
	}
	total_texels *= 6

	out := make([]f16, total_texels * 4)

	cursor := 0
	for face in 0 ..< 6 {
		if env_bake_cancelled() {
			delete(out)
			return nil
		}
		for m in 0 ..< mip_count {
			msize := max(face_size >> u32(m), 1)
			roughness := f32(m) / f32(max(mip_count - 1, 1))
			// Feed the GGX prefilter a box-filtered source whose texel angular
			// size matches the GGX lobe (~2 * roughness^2). Point stars in an
			// HDR sky then integrate smoothly instead of producing firefly spikes.
			base_lod := clamp(2.0 + 2.0 * f32(math.log2(f64(max(m, 1)))), 0.0, f32(len(base_mips) - 1))
			for y in 0 ..< msize {
				if env_bake_cancelled() {
					delete(out)
					return nil
				}
				for x in 0 ..< msize {
					u := (f32(x) + 0.5) / f32(msize) * 2.0 - 1.0
					v := (f32(y) + 0.5) / f32(msize) * 2.0 - 1.0
					dir := env_cube_direction(face, u, v)
					c: [3]f32
					if m == 0 {
						bo := (face * face_size * face_size + y * face_size + x) * 3
						c = {base_mips[0].data[bo + 0], base_mips[0].data[bo + 1], base_mips[0].data[bo + 2]}
					} else {
						c = env_prefilter_dir(base_mips, dir, roughness, base_lod)
					}
					o := cursor + (y * msize + x) * 4
					h := env_f16_sanitize(c)
					out[o + 0] = h[0]
					out[o + 1] = h[1]
					out[o + 2] = h[2]
					out[o + 3] = f16(1.0)
				}
			}
			cursor += msize * msize * 4
		}
	}
	return out
}

@(private)
env_build_mip_chain :: proc(base_mips: []Env_Base_Mip) -> []f16 {
	return env_build_mip_chain_sized(base_mips, ENV_CUBE_FACE_SIZE, ENV_CUBE_MIP_COUNT)
}

// Split-sum environment BRDF LUT: A = integral of (1-F)*G_vis, B = integral
// of F*G_vis over a GGX distribution, sampled at (NoV, roughness).
@(private)
env_build_brdf_lut :: proc() -> []f16 {
	size := BRDF_LUT_SIZE
	out := make([]f16, size * size * 4)
	samples := 64
	for y in 0 ..< size {
		roughness := (f32(y) + 0.5) / f32(size)
		a := roughness * roughness
		a2 := a * a
		for x in 0 ..< size {
			NoV := max((f32(x) + 0.5) / f32(size), 1e-3)
			vx := math.sqrt(max(1.0 - NoV * NoV, 0.0))
			V := [3]f32{vx, 0.0, NoV}
			sum_a: f32
			sum_b: f32
			for i in 0 ..< samples {
				xi := [2]f32{(f32(i) + 0.5) / f32(samples), env_radical_inverse_vdc(u32(i))}
				H := env_importance_sample_ggx(xi, {0, 0, 1}, roughness)
				VoH := max(V[0] * H[0] + V[1] * H[1] + V[2] * H[2], 0.0)
				L := [3]f32{
					2.0 * VoH * H[0] - V[0],
					2.0 * VoH * H[1] - V[1],
					2.0 * VoH * H[2] - V[2],
				}
				if L[2] <= 0.0 do continue
				NoL := L[2]
				NoH := max(H[2], 1e-4)
				g1v := 2.0 * NoV / (NoV + math.sqrt(a2 + (1.0 - a2) * NoV * NoV))
				g1l := 2.0 * NoL / (NoL + math.sqrt(a2 + (1.0 - a2) * NoL * NoL))
				g_vis := (g1v * g1l) * VoH / max(NoH * NoV, 1e-4)
				fc := math.pow(1.0 - VoH, 5.0)
				sum_a += (1.0 - fc) * g_vis
				sum_b += fc * g_vis
			}
			inv := 1.0 / f32(samples)
			o := (y * size + x) * 4
			out[o + 0] = f16(clamp(sum_a * inv, 0.0, 1.0))
			out[o + 1] = f16(clamp(sum_b * inv, 0.0, 1.0))
			out[o + 2] = f16(0.0)
			out[o + 3] = f16(1.0)
		}
	}
	return out
}

// Returns the sharp base cubemap (mip 0 only) the sky background samples.
@(private)
env_build_sky_cube :: proc(equirect: ^Env_Equirect, size: int) -> []f16 {
	out := make([]f16, size * size * 6 * 4)
	for face in 0 ..< 6 {
		if env_bake_cancelled() {
			delete(out)
			return nil
		}
		for y in 0 ..< size {
			if env_bake_cancelled() {
				delete(out)
				return nil
			}
			for x in 0 ..< size {
				u := (f32(x) + 0.5) / f32(size) * 2.0 - 1.0
				v := (f32(y) + 0.5) / f32(size) * 2.0 - 1.0
				dir := env_cube_direction(face, u, v)
				c := equirect != nil ? env_equirect_sample(equirect^, dir) : env_sky_radiance(dir)
				h := env_f16_sanitize(c)
				o := ((face * size + y) * size + x) * 4
				out[o + 0] = h[0]
				out[o + 1] = h[1]
				out[o + 2] = h[2]
				out[o + 3] = f16(1.0)
			}
		}
	}
	return out
}

// Cosine-convolves the environment into a 32² cube. The integral runs over the
// box-filtered coarse cube instead of 128 cosine samples of the sharp sky, so
// point stars contribute their true flux without producing irradiance fireflies.
// Weights are normalised per output direction (cosine-weighted mean radiance,
// matching the Lambert 1/pi BRDF).
@(private)
env_build_irradiance_cube :: proc(base_mips: []Env_Base_Mip) -> []f16 {
	size := IRRADIANCE_CUBE_FACE_SIZE
	out := make([]f16, size * size * 6 * 4)
	// 8² faces (11.25° texels) are far coarser than the source's stars but still
	// finer than the smooth cosine kernel this pass integrates. Pick the coarsest
	// mip whose face is still at least 8 texels.
	coarse_level := 0
	for coarse_level + 1 < len(base_mips) && base_mips[coarse_level].size > 8 {
		coarse_level += 1
	}
	coarse := base_mips[coarse_level]
	csize := coarse.size
	texel_count := 6 * csize * csize
	dirs := make([]([3]f32), texel_count)
	weights := make([]f32, texel_count)
	defer delete(dirs)
	defer delete(weights)
	inv_csize := 1.0 / f32(csize)
	for cf in 0 ..< 6 {
		if env_bake_cancelled() {
			delete(out)
			return nil
		}
		for cy in 0 ..< csize {
			for cx in 0 ..< csize {
				u := (f32(cx) + 0.5) * inv_csize * 2.0 - 1.0
				v := (f32(cy) + 0.5) * inv_csize * 2.0 - 1.0
				d := env_cube_direction(cf, u, v)
				idx := (cf * csize + cy) * csize + cx
				dirs[idx] = d
				// Relative solid angle of this cube texel (constant face scale cancels
				// in the per-direction normalisation below).
				r2 := 1.0 + u * u + v * v
				weights[idx] = 1.0 / (r2 * math.sqrt(r2))
			}
		}
	}

	for face in 0 ..< 6 {
		if env_bake_cancelled() {
			delete(out)
			return nil
		}
		for y in 0 ..< size {
			if env_bake_cancelled() {
				delete(out)
				return nil
			}
			for x in 0 ..< size {
				u := (f32(x) + 0.5) / f32(size) * 2.0 - 1.0
				v := (f32(y) + 0.5) / f32(size) * 2.0 - 1.0
				n := env_cube_direction(face, u, v)
				acc: [3]f32
				weight_sum: f32
				for cf in 0 ..< 6 {
					for cy in 0 ..< csize {
						for cx in 0 ..< csize {
							idx := (cf * csize + cy) * csize + cx
							d := dirs[idx]
							ndotl := n[0] * d[0] + n[1] * d[1] + n[2] * d[2]
							if ndotl <= 0 do continue
							w := ndotl * weights[idx]
							to := (cf * csize * csize + cy * csize + cx) * 3
							acc[0] += coarse.data[to + 0] * w
							acc[1] += coarse.data[to + 1] * w
							acc[2] += coarse.data[to + 2] * w
							weight_sum += w
						}
					}
				}
				inv_w := 1.0 / max(weight_sum, 1.0e-8)
				o := ((face * size + y) * size + x) * 4
				h := env_f16_sanitize({acc[0] * inv_w, acc[1] * inv_w, acc[2] * inv_w})
				out[o + 0] = h[0]
				out[o + 1] = h[1]
				out[o + 2] = h[2]
				out[o + 3] = f16(1.0)
			}
		}
	}
	return out
}

@(private)
env_base_texel :: proc(base: []f32, face, size, x, y: int) -> [3]f32 {
	o := (face * size * size + y * size + x) * 3
	return {base[o + 0], base[o + 1], base[o + 2]}
}

// Bilinearly samples one level of the base radiance cube along `dir` (same
// face convention as env_cube_direction).
@(private)
env_cube_fetch_level :: proc(mip: Env_Base_Mip, dir: [3]f32) -> [3]f32 {
	size := mip.size
	ax := abs(dir[0])
	ay := abs(dir[1])
	az := abs(dir[2])
	face := 0
	sc, tc, ma: f32
	if ax >= ay && ax >= az {
		ma = ax
		if dir[0] >= 0 {
			face = 0
			sc = -dir[2]
			tc = -dir[1]
		} else {
			face = 1
			sc = dir[2]
			tc = -dir[1]
		}
	} else if ay >= az {
		ma = ay
		if dir[1] >= 0 {
			face = 2
			sc = dir[0]
			tc = dir[2]
		} else {
			face = 3
			sc = dir[0]
			tc = -dir[2]
		}
	} else {
		ma = az
		if dir[2] >= 0 {
			face = 4
			sc = dir[0]
			tc = -dir[1]
		} else {
			face = 5
			sc = -dir[0]
			tc = -dir[1]
		}
	}
	if ma < 1e-8 do ma = 1e-8

	fx := ((sc / ma + 1.0) * 0.5) * f32(size) - 0.5
	fy := ((tc / ma + 1.0) * 0.5) * f32(size) - 0.5
	x0 := int(math.floor(fx))
	y0 := int(math.floor(fy))
	tx := fx - f32(x0)
	ty := fy - f32(y0)
	x1 := clamp(x0 + 1, 0, size - 1)
	y1 := clamp(y0 + 1, 0, size - 1)
	x0c := clamp(x0, 0, size - 1)
	y0c := clamp(y0, 0, size - 1)

	c00 := env_base_texel(mip.data, face, size, x0c, y0c)
	c10 := env_base_texel(mip.data, face, size, x1, y0c)
	c01 := env_base_texel(mip.data, face, size, x0c, y1)
	c11 := env_base_texel(mip.data, face, size, x1, y1)
	result: [3]f32
	for i in 0 ..< 3 {
		a := c00[i] + (c10[i] - c00[i]) * tx
		b := c01[i] + (c11[i] - c01[i]) * tx
		result[i] = a + (b - a) * ty
	}
	return result
}

@(private)
env_cube_fetch_lod :: proc(mips: []Env_Base_Mip, dir: [3]f32, lod: f32) -> [3]f32 {
	max_lod := len(mips) - 1
	if lod <= 0.0 do return env_cube_fetch_level(mips[0], dir)
	if lod >= f32(max_lod) do return env_cube_fetch_level(mips[max_lod], dir)
	l0 := int(math.floor(lod))
	f := lod - f32(l0)
	c0 := env_cube_fetch_level(mips[l0], dir)
	if f < 0.01 do return c0
	c1 := env_cube_fetch_level(mips[l0 + 1], dir)
	return {
		c0[0] + (c1[0] - c0[0]) * f,
		c0[1] + (c1[1] - c0[1]) * f,
		c0[2] + (c1[2] - c0[2]) * f,
	}
}

@(private)
env_radical_inverse_vdc :: proc(bits_in: u32) -> f32 {
	bits := bits_in
	bits = (bits << 16) | (bits >> 16)
	bits = ((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)
	bits = ((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)
	bits = ((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)
	bits = ((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)
	return f32(bits) * 2.3283064365386963e-10
}

@(private)
env_normalize3 :: proc(v: [3]f32) -> [3]f32 {
	l := math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
	if l <= 1e-8 do return {0, 0, 1}
	return {v[0] / l, v[1] / l, v[2] / l}
}

@(private)
env_cross3 :: proc(a, b: [3]f32) -> [3]f32 {
	return {
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	}
}

// Returns a half-vector around `n` from the GGX normal distribution;
// `roughness` is squared to match the shading pass's D_GGX alpha.
@(private)
env_importance_sample_ggx :: proc(xi: [2]f32, n: [3]f32, roughness: f32) -> [3]f32 {
	a := roughness * roughness
	phi := 2.0 * f32(math.PI) * xi[0]
	cos_theta := math.sqrt((1.0 - xi[1]) / (1.0 + (a * a - 1.0) * xi[1]))
	sin_theta := math.sqrt(max(1.0 - cos_theta * cos_theta, 0.0))
	hx := math.cos(phi) * sin_theta
	hy := math.sin(phi) * sin_theta
	hz := cos_theta

	up := [3]f32{0, 0, 1}
	if abs(n[2]) >= 0.999 do up = {1, 0, 0}
	t := env_normalize3(env_cross3(up, n))
	b := env_cross3(n, t)
	return env_normalize3({
		t[0] * hx + b[0] * hy + n[0] * hz,
		t[1] * hx + b[1] * hy + n[1] * hz,
		t[2] * hx + b[2] * hy + n[2] * hz,
	})
}

// Integrates the base radiance over the GGX lobe around `n`; view == n (the
// split-sum approximation). Sampling uses the pre-filtered base mip selected by
// `base_lod` so sub-texel point lights (stars) cannot alias into fireflies.
@(private)
env_prefilter_dir :: proc(base_mips: []Env_Base_Mip, n: [3]f32, roughness: f32, base_lod: f32) -> [3]f32 {
	sum: [3]f32
	weight: f32
	for i in 0 ..< ENV_PREFILTER_SAMPLES {
		xi := [2]f32 {
			(f32(i) + 0.5) / f32(ENV_PREFILTER_SAMPLES),
			env_radical_inverse_vdc(u32(i)),
		}
		h := env_importance_sample_ggx(xi, n, roughness)
		ndoth := n[0] * h[0] + n[1] * h[1] + n[2] * h[2]
		l := [3]f32 {
			2.0 * ndoth * h[0] - n[0],
			2.0 * ndoth * h[1] - n[1],
			2.0 * ndoth * h[2] - n[2],
		}
		ndotl := n[0] * l[0] + n[1] * l[1] + n[2] * l[2]
		if ndotl <= 0 do continue
		c := env_cube_fetch_lod(base_mips, l, base_lod)
		sum[0] += c[0] * ndotl
		sum[1] += c[1] * ndotl
		sum[2] += c[2] * ndotl
		weight += ndotl
	}
	if weight <= 0 do return env_cube_fetch_lod(base_mips, n, base_lod)
	return {sum[0] / weight, sum[1] / weight, sum[2] / weight}
}

// Returns the sun's world-space direction (brightest equirect texel) and that
// texel's colour scaled to SUN_KEY_LUMINANCE. Zero direction when no radiance.
@(private)
env_find_sun :: proc(eq: Env_Equirect) -> (dir: [3]f32, radiance: [3]f32) {
	if eq.width <= 0 || eq.height <= 0 || len(eq.pixels) < eq.width * eq.height * 3 {
		return {}, {}
	}

	best: f32
	best_x, best_y := 0, 0
	for y in 0 ..< eq.height {
		if env_bake_cancelled() do return {}, {}
		row := y * eq.width * 3
		for x in 0 ..< eq.width {
			o := row + x * 3
			l := 0.2126 * eq.pixels[o] + 0.7152 * eq.pixels[o + 1] + 0.0722 * eq.pixels[o + 2]
			if l > best {
				best = l
				best_x = x
				best_y = y
			}
		}
	}
	if best <= 0 do return {}, {}

	// Luminance-weighted average of the brightest band instead of the single
	// peak texel: a lone hot pixel must not tint the whole key light.
	band := best * SUN_BAND_FRACTION
	sum: [3]f32
	weight: f32
	// Strided: the band is wide, so a quarter of the texels is ample and
	// keeps the debug-build startup scan cheap.
	for y := 0; y < eq.height; y += SUN_BAND_STRIDE {
		if env_bake_cancelled() do return {}, {}
		row := y * eq.width * 3
		for x := 0; x < eq.width; x += SUN_BAND_STRIDE {
			o := row + x * 3
			r := eq.pixels[o + 0]
			g := eq.pixels[o + 1]
			b := eq.pixels[o + 2]
			l := 0.2126 * r + 0.7152 * g + 0.0722 * b
			if l < band do continue
			sum[0] += max(r, 0) * l
			sum[1] += max(g, 0) * l
			sum[2] += max(b, 0) * l
			weight += l
		}
	}
	if weight <= 0 {
		peak := (best_y * eq.width + best_x) * 3
		sum = {eq.pixels[peak + 0], eq.pixels[peak + 1], eq.pixels[peak + 2]}
		weight = 1
	}
	avg := [3]f32{sum[0] / weight, sum[1] / weight, sum[2] / weight}
	luma := 0.2126 * avg[0] + 0.7152 * avg[1] + 0.0722 * avg[2]
	scale := SUN_KEY_LUMINANCE / max(luma, 1e-3)
	tinted := [3]f32{avg[0] * scale, avg[1] * scale, avg[2] * scale}

	// Keep the HDRI's actual sun colour and elevation. Clamping the elevation
	// or damping the hue made shadows and shading disagree with the visible sky.
	radiance = tinted

	// Inverse of env_equirect_sample's mapping.
	u := (f32(best_x) + 0.5) / f32(eq.width)
	v := (f32(best_y) + 0.5) / f32(eq.height)
	phi := (u - 0.5) * 2.0 * f32(math.PI)
	theta := (0.5 - v) * f32(math.PI)
	ct := math.cos(theta)
	d := [3]f32{ct * math.cos(phi), math.sin(theta), ct * math.sin(phi)}

	log.infof(
		"[BF_GPU] environment sun candidate: dir=%.3f,%.3f,%.3f elevation=%.1f° luminance=%.2f",
		d[0], d[1], d[2], math.asin(clamp(d[1], -1.0, 1.0)) * 180.0 / f32(math.PI), best,
	)
	return d, radiance
}

// Mean of the six 1×1 top mips (the value the shading pass uses for auto-exposure).
@(private)
env_average_radiance_sized :: proc(pixels: []f16, face_size, mip_count: int) -> [3]f32 {
	per_face := 0
	for m in 0 ..< mip_count {
		s := max(face_size >> u32(m), 1)
		per_face += s * s * 4
	}
	sum: [3]f32
	for face in 0 ..< 6 {
		base := face * per_face + per_face - 4
		for c in 0 ..< 3 {
			sum[c] += f32(pixels[base + c])
		}
	}
	return {sum[0] / 6.0, sum[1] / 6.0, sum[2] / 6.0}
}

@(private)
env_average_radiance :: proc(pixels: []f16) -> [3]f32 {
	return env_average_radiance_sized(pixels, ENV_CUBE_FACE_SIZE, ENV_CUBE_MIP_COUNT)
}

// env_equirect_sample bilinearly samples an equirectangular HDR for `dir`.
@(private)
env_equirect_sample :: proc(eq: Env_Equirect, dir: [3]f32) -> [3]f32 {
	inv_2pi := f32(1.0 / (2.0 * math.PI))
	inv_pi := f32(1.0 / math.PI)
	y := clamp(dir[1], -1.0, 1.0)
	u := 0.5 + math.atan2(dir[2], dir[0]) * inv_2pi
	v := 0.5 - math.asin(y) * inv_pi
	if u < 0.0 do u += 1.0
	if u >= 1.0 do u -= 1.0
	v = clamp(v, 0.0, 1.0)

	fx := u * f32(eq.width) - 0.5
	fy := v * f32(eq.height) - 0.5
	x0 := int(math.floor(fx))
	y0 := int(math.floor(fy))
	tx := fx - f32(x0)
	ty := fy - f32(y0)

	x1 := (x0 + 1) % eq.width
	x0 = ((x0 % eq.width) + eq.width) % eq.width
	y0c := clamp(y0, 0, eq.height - 1)
	y1c := clamp(y0 + 1, 0, eq.height - 1)

	c00 := eq_texel(eq, x0, y0c)
	c10 := eq_texel(eq, x1, y0c)
	c01 := eq_texel(eq, x0, y1c)
	c11 := eq_texel(eq, x1, y1c)

	out: [3]f32
	for c in 0 ..< 3 {
		a := c00[c] + (c10[c] - c00[c]) * tx
		b := c01[c] + (c11[c] - c01[c]) * tx
		out[c] = a + (b - a) * ty
	}
	return out
}

@(private)
eq_texel :: proc(eq: Env_Equirect, x, y: int) -> [3]f32 {
	o := (y * eq.width + x) * 3
	return {eq.pixels[o + 0], eq.pixels[o + 1], eq.pixels[o + 2]}
}

// Maps a face-local (u,v) in [-1,1] to a unit direction (Vulkan/OpenGL cube
// face convention).
@(private)
env_cube_direction :: proc(face: int, u, v: f32) -> [3]f32 {
	d: [3]f32
	switch face {
	case 0: d = { 1.0, -v,  -u } // +X
	case 1: d = {-1.0, -v,   u } // -X
	case 2: d = {   u, 1.0,  v } // +Y
	case 3: d = {   u, -1.0, -v } // -Y
	case 4: d = {   u, -v, 1.0 } // +Z
	case:   d = {  -u, -v, -1.0 } // -Z
	}
	l := math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
	if l > 0 {
		d[0] /= l; d[1] /= l; d[2] /= l
	}
	return d
}

// Procedural fallback sky: bright warm horizon, cooler zenith, ground
// hemisphere, and a broad-plus-tight sun so rough and smooth metals both
// pick up highlights.
@(private)
env_sky_radiance :: proc(dir: [3]f32) -> [3]f32 {
	zenith  := [3]f32{0.42, 0.55, 0.80}
	horizon := [3]f32{1.35, 1.28, 1.20}
	ground  := [3]f32{0.32, 0.30, 0.28}

	color: [3]f32
	y := dir[1]
	if y >= 0 {
		t := math.pow(y, f32(0.55))
		for c in 0 ..< 3 do color[c] = horizon[c] + (zenith[c] - horizon[c]) * t
	} else {
		t := math.pow(-y, f32(0.45))
		for c in 0 ..< 3 do color[c] = horizon[c] + (ground[c] - horizon[c]) * t
	}

	sun_dir := [3]f32{0.35, 0.85, 0.35}
	sl := math.sqrt(sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1] + sun_dir[2] * sun_dir[2])
	sun_dir[0] /= sl; sun_dir[1] /= sl; sun_dir[2] /= sl
	ndotl := dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2]
	if ndotl > 0 {
		glow := math.pow(ndotl, f32(128.0)) * 4.0
		disc := math.pow(ndotl, f32(2000.0)) * 60.0
		sun := glow + disc
		color[0] += sun * 1.00
		color[1] += sun * 0.94
		color[2] += sun * 0.82
	}
	return color
}
