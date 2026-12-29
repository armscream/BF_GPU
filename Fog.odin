// BF_GPU/Fog.odin
//
// CPU mirror of the analytic height-fog integral the composite evaluates.
// Pure functions so tests can pin the optical-depth and phase math without a
// device; the shader keeps the same formulation.

package BF_GPU

import "core:log"
import "core:math"
import "../../Core"
import ECS "../BF_ECS"
import mth "../../Core/BF_Math"
import vk "vendor:vulkan"

FOG_VOLUME_MAX :: 64
WEATHER_SHELTER_MAX :: 16

// Mirrors Shaders/Includes/Common/FrameGlobalContext.glsl::FogVolume.
Fog_Volume_GPU :: struct {
	box_min_radius:  [4]f32,
	box_max_density: [4]f32,
	color_falloff:   [4]f32,
	params:          [4]f32,
}

#assert(size_of(Fog_Volume_GPU) == 64)

// Mirrors Shaders/Includes/Common/FrameGlobalContext.glsl::WeatherShelter.
// Slot 0 holds the combined bounds of every shelter; entries 1..count are the
// individual boxes flagged block_weather.
Weather_Shelter_GPU :: struct {
	box_min: [4]f32,
	box_max: [4]f32,
}

#assert(size_of(Weather_Shelter_GPU) == 32)

// Cached fog-volume entity list keyed by the authored store revision so steady
// frames do not rescan every authored entity in the ECS world.
@(private)
Fog_Extract_Cache :: struct {
	world:             ^ECS.World,
	authored_revision: u64,
	valid:             bool,
	count:             int,
	entities:          [FOG_VOLUME_MAX]ECS.Entity,
}

@(private)
FOG_EXTRACT_CACHE: Fog_Extract_Cache

// Henyey-Greenstein phase normalisation. g = 0 reduces to the isotropic
// 1 / (4π) value.
FOG_PHASE_FOUR_PI :: f32(4.0 * math.PI)

fog_density_at_height :: proc(density, falloff, base_height, y: f32) -> f32 {
	return density * math.exp(-falloff * (y - base_height))
}

// Optical depth from the camera to `distance` along a ray with vertical
// direction `ray_dir_y`. Fog only accumulates beyond `fog_start`, and the
// integration stops at `max_distance` (0 means the full distance).
fog_optical_depth :: proc(
	camera_y, ray_dir_y, distance,
	density, falloff, base_height, fog_start, max_distance: f32,
) -> f32 {
	if !(density > 0.0) || !(distance > 0.0) do return 0.0
	t0 := max(fog_start, 0.0)
	t1 := distance
	if max_distance > 0.0 do t1 = min(t1, max_distance)
	if !(t1 > t0) do return 0.0

	span := t1 - t0
	density0 := fog_density_at_height(density, falloff, base_height, camera_y + ray_dir_y * t0)
	k := falloff * ray_dir_y
	if abs(k) < 1e-6 do return density0 * span
	return density0 * (1.0 - math.exp(-k * span)) / k
}

fog_transmittance :: proc(optical_depth: f32) -> f32 {
	return math.exp(-max(optical_depth, 0.0))
}

fog_phase_henyey_greenstein :: proc(cos_theta, anisotropy: f32) -> f32 {
	g := clamp(anisotropy, -0.95, 0.95)
	denom := max(1.0 + g * g - 2.0 * g * cos_theta, 1.0e-4)
	return (1.0 - g * g) / (FOG_PHASE_FOUR_PI * math.pow(denom, 1.5))
}

// Mirrors Atmosphere.glsl::bf_atmo_two_lobe_phase: broad low-g lobe plus a
// strong forward lobe so shafts/tyndall halos separate from overall in-scatter.
fog_phase_two_lobe :: proc(cos_theta, anisotropy: f32) -> f32 {
	g_broad := clamp(anisotropy * 0.45, -0.45, 0.45)
	g_forward := clamp(0.50 + 0.45 * max(anisotropy, 0.0), 0.35, 0.95)
	return 0.65 * fog_phase_henyey_greenstein(cos_theta, g_broad) +
		0.35 * fog_phase_henyey_greenstein(cos_theta, g_forward)
}

@(private)
fog_field_f32 :: proc(fields: []Core.Component_Field_Value, name: string, def: f32) -> f32 {
	if v, ok := Core.component_field_values_find(fields, name); ok {
		if v.value.type == .F32 do return v.value.f32_value
		if v.value.type == .I32 do return f32(v.value.i32_value)
	}
	return def
}

@(private)
fog_field_bool :: proc(fields: []Core.Component_Field_Value, name: string, def: bool) -> bool {
	if v, ok := Core.component_field_values_find(fields, name); ok {
		if v.value.type == .Bool do return v.value.bool_value
	}
	return def
}

@(private)
fog_field_vec3 :: proc(
	fields: []Core.Component_Field_Value,
	name: string,
	def: mth.Vec3,
) -> mth.Vec3 {
	if v, ok := Core.component_field_values_find(fields, name); ok {
		if v.value.type == .Vec3 do return v.value.vec3
	}
	return def
}

// fog_volume_pack_params packs authored fog volume fields into FogVolume.params:
// x = enabled, y = scattering anisotropy, z = wind-advected noise flag, w
// reserved. Mirrors the FogVolume.params layout in FrameGlobalContext.glsl.
fog_volume_pack_params :: proc(anisotropy: f32, wind_noise: bool) -> [4]f32 {
	return {1.0, clamp(anisotropy, -0.95, 0.95), wind_noise ? 1.0 : 0.0, 0.0}
}

// renderer_extract_fog_volumes reads authored `fog_volume` components from the
// ECS world and stages their world AABBs into the GPU buffer read by Froxel.comp.
// Volumes flagged `block_weather` also fill the compact weather-shelter list so
// indoor/covered regions skip precipitation, ground media and surface cover.
// Per-volume anisotropy and wind noise let placed volumes join the weather
// medium instead of sitting static. The editor volume defaults to a 2 x 1 x 2 box
// (matching the hierarchy-add physics shape); entity scale and rotation are
// honoured through the world matrix.
renderer_extract_fog_volumes :: proc(s: ^Module_State) {
	if s == nil do return
	s.fog_volume_count = 0
	s.weather_shelter_count = 0
	if s.world == nil do return

	rev := ECS.world_authored_revision(s.world)
	if !FOG_EXTRACT_CACHE.valid || FOG_EXTRACT_CACHE.world != s.world ||
	   FOG_EXTRACT_CACHE.authored_revision != rev {
		total := ECS.world_authored_collect_component_entities(
			s.world, "fog_volume", FOG_EXTRACT_CACHE.entities[:])
		FOG_EXTRACT_CACHE.count = min(total, FOG_VOLUME_MAX)
		FOG_EXTRACT_CACHE.world = s.world
		FOG_EXTRACT_CACHE.authored_revision = rev
		FOG_EXTRACT_CACHE.valid = true
	}
	entities := FOG_EXTRACT_CACHE.entities
	n := FOG_EXTRACT_CACHE.count
	count: u32 = 0
	shelter_total := 0
	shelter_lo := [3]f32{1e30, 1e30, 1e30}
	shelter_hi := [3]f32{-1e30, -1e30, -1e30}
	for i in 0 ..< n {
		entity := entities[i]
		fields, has := ECS.world_authored_component_get(s.world, entity, "fog_volume", "")
		if !has do continue
		if !fog_field_bool(fields, "enabled", true) do continue

		density := fog_field_f32(fields, "density", 0.1)
		block_weather := fog_field_bool(fields, "block_weather", false)
		if !(density > 0.0) && !block_weather do continue
		if !(density > 0.0) do density = 0.0
		height_falloff := max(fog_field_f32(fields, "height_falloff", 1.0), 0.0)
		anisotropy := fog_field_f32(fields, "anisotropy", Core.FOG_ANISOTROPY_DEFAULT)
		wind_noise := fog_field_bool(fields, "wind_noise", false)
		color := fog_field_vec3(fields, "color", {0.5, 0.5, 0.5})

		m := ECS.transform_world_from_chain(s.world, entity)
		// Volume default extents (2 x 1 x 2) expressed as local half extents.
		half := [3]f32{1.0, 0.5, 1.0}
		lo := [3]f32{1e30, 1e30, 1e30}
		hi := [3]f32{-1e30, -1e30, -1e30}
		for corner in 0 ..< 8 {
			local := mth.Vec3{
				half[0] * (corner & 1 != 0 ? 1.0 : -1.0),
				half[1] * (corner & 2 != 0 ? 1.0 : -1.0),
				half[2] * (corner & 4 != 0 ? 1.0 : -1.0),
			}
			wp := mth.mat4_transform_point(m, local)
			lo[0] = min(lo[0], wp.x); lo[1] = min(lo[1], wp.y); lo[2] = min(lo[2], wp.z)
			hi[0] = max(hi[0], wp.x); hi[1] = max(hi[1], wp.y); hi[2] = max(hi[2], wp.z)
		}
		if density > 0.0 && count < FOG_VOLUME_MAX {
			ext := mth.Vec3{hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}
			radius := 0.5 * mth.vec3_len(ext)
			s.fog_volume_cache[count] = Fog_Volume_GPU {
				box_min_radius  = {lo[0], lo[1], lo[2], radius},
				box_max_density = {hi[0], hi[1], hi[2], density},
				color_falloff   = {color.x, color.y, color.z, height_falloff},
				params          = fog_volume_pack_params(anisotropy, wind_noise),
			}
			count += 1
		}
		if block_weather && shelter_total < WEATHER_SHELTER_MAX {
			s.weather_shelter_cache[shelter_total + 1] = Weather_Shelter_GPU {
				box_min = {lo[0], lo[1], lo[2], 0.0},
				box_max = {hi[0], hi[1], hi[2], 0.0},
			}
			shelter_lo[0] = min(shelter_lo[0], lo[0])
			shelter_lo[1] = min(shelter_lo[1], lo[1])
			shelter_lo[2] = min(shelter_lo[2], lo[2])
			shelter_hi[0] = max(shelter_hi[0], hi[0])
			shelter_hi[1] = max(shelter_hi[1], hi[1])
			shelter_hi[2] = max(shelter_hi[2], hi[2])
			shelter_total += 1
		}
	}
	s.fog_volume_count = count
	s.weather_shelter_count = u32(shelter_total)
	if shelter_total > 0 {
		s.weather_shelter_cache[0] = Weather_Shelter_GPU {
			box_min = {shelter_lo[0], shelter_lo[1], shelter_lo[2], 0.0},
			box_max = {shelter_hi[0], shelter_hi[1], shelter_hi[2], 0.0},
		}
	}

	if count > 0 {
		if s.fog_volume_handle == 0 {
			if BF_GPU_STATE.vulkan.device == nil do return
			size := vk.DeviceSize(FOG_VOLUME_MAX) * vk.DeviceSize(size_of(Fog_Volume_GPU))
			vbuf, ok := vulkan_create_buffer(size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY)
			if !ok {
				log.warn("[BF_GPU] fog volumes: buffer allocation failed")
				s.fog_volume_count = 0
			} else {
				vulkan_diag_set_object_name(u64(vbuf.buffer), .BUFFER, "Fog.Volumes")
				entry := new(Vulkan_Buffer)
				entry^ = vbuf
				s.fog_volume_handle = vulkan_register_buffer_entry(entry)
				s.fog_volume_buffer = vbuf
				s.fog_volume_addr = u64(vbuf.device_address)
				s.fog_volume_uploaded = false
			}
		}
		if s.fog_volume_handle != 0 {
			changed := !s.fog_volume_uploaded || s.fog_volume_cached_n != count
			if !changed {
				changed = !fog_volume_cache_equal(&s.fog_volume_cache, &s.fog_volume_last_uploaded, count)
			}
			if changed && s.backend != nil && s.backend.upload_buffer_immediate != nil {
				bytes := u64(count) * u64(size_of(Fog_Volume_GPU))
				if s.backend.upload_buffer_immediate(s.fog_volume_handle, raw_data(s.fog_volume_cache[:]), bytes) {
					s.fog_volume_last_uploaded = s.fog_volume_cache
					s.fog_volume_cached_n = count
					s.fog_volume_uploaded = true
				}
			}
		}
	}

	if shelter_total > 0 {
		if s.weather_shelter_handle == 0 {
			if BF_GPU_STATE.vulkan.device == nil {
				s.weather_shelter_count = 0
				return
			}
			size := vk.DeviceSize(WEATHER_SHELTER_MAX + 1) * vk.DeviceSize(size_of(Weather_Shelter_GPU))
			vbuf, ok := vulkan_create_buffer(size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY)
			if !ok {
				log.warn("[BF_GPU] weather shelters: buffer allocation failed")
				s.weather_shelter_count = 0
				return
			}
			entry := new(Vulkan_Buffer)
			entry^ = vbuf
			vulkan_diag_set_object_name(u64(vbuf.buffer), .BUFFER, "Fog.WeatherShelters")
			s.weather_shelter_handle = vulkan_register_buffer_entry(entry)
			s.weather_shelter_buffer = vbuf
			s.weather_shelter_addr = u64(vbuf.device_address)
			s.weather_shelter_uploaded = false
		}
		total_entries := u32(shelter_total + 1)
		changed := !s.weather_shelter_uploaded || s.weather_shelter_cached_n != total_entries
		if !changed {
			changed = !weather_shelter_cache_equal(
				&s.weather_shelter_cache, &s.weather_shelter_last_uploaded, total_entries)
		}
		if changed && s.backend != nil && s.backend.upload_buffer_immediate != nil {
			bytes := u64(total_entries) * u64(size_of(Weather_Shelter_GPU))
			if s.backend.upload_buffer_immediate(
				s.weather_shelter_handle, raw_data(s.weather_shelter_cache[:]), bytes) {
				s.weather_shelter_last_uploaded = s.weather_shelter_cache
				s.weather_shelter_cached_n = total_entries
				s.weather_shelter_uploaded = true
			}
		}
	}
}

@(private)
fog_volume_cache_equal :: proc(a, b: ^[FOG_VOLUME_MAX]Fog_Volume_GPU, count: u32) -> bool {
	for i in 0 ..< int(count) {
		if a[i] != b[i] do return false
	}
	return true
}

@(private)
weather_shelter_cache_equal :: proc(
	a, b: ^[WEATHER_SHELTER_MAX + 1]Weather_Shelter_GPU,
	count: u32,
) -> bool {
	for i in 0 ..< int(count) {
		if a[i] != b[i] do return false
	}
	return true
}
