// BF_GPU/Particles.odin
//
// CPU mirror of the particle scheduling the simulation shader performs. The
// shader is analytic (no per-frame state buffer), so these helpers define the
// shared interpretation of rate/lifetime/quality/buckets and give the tests a
// device-free target.

package BF_GPU

import "core:math"

// particle_pcg is the integer hash the simulation uses for per-slot/per-cycle
// random numbers. Kept identical so a CPU-side determinism check predicts the
// shader's sequence.
particle_pcg :: proc(value: u32) -> u32 {
	state := value * 747796405 + 2891336453
	word := ((state >> ((state >> 28) + 4)) ~ state) * 277803737
	return (word >> 22) ~ word
}

particle_rand :: proc(seed, slot, cycle, stream: u32) -> f32 {
	mixed := particle_pcg(seed ~ particle_pcg(slot * 0x9E3779B9 + cycle * 0x85EBCA6B + stream))
	return f32(mixed) * (1.0 / 4294967296.0)
}

// particle_active_count is the steady-state number of live slots for one
// emitter: rate × lifetime, capped by the authored and quality limits. Quality
// 0/1/2 scales the cap to 50/75/100%.
particle_active_count :: proc(
	rate, lifetime: f32,
	max_particles: u32,
	quality: u32,
) -> u32 {
	if !(rate > 0) || !(lifetime > 0) || max_particles == 0 do return 0
	steady := u32(math.ceil(rate * lifetime))
	if steady == 0 do return 0
	cap := min(max_particles, steady)
	scale := f32(1.0)
	switch quality {
	case 0: scale = 0.5
	case 1: scale = 0.75
	case:  scale = 1.0
	}
	count := u32(f32(cap) * scale)
	return min(max(count, 1), cap)
}

// particle_bucket_size splits the total budget into the additive / alpha
// regions. The indirect command's firstInstance uses the same value.
particle_bucket_size :: proc(budget: u32) -> u32 {
	return max(budget / 2, 1)
}

// particle_spawn_accumulate models a host-side spawn accumulator: the fractional
// remainder carries into the next frame. The GPU path derives births from
// absolute time instead, but the deterministic rate semantics match.
particle_spawn_accumulate :: proc(rate, dt: f32, carry: ^f32) -> u32 {
	if carry == nil do return 0
	if !(rate > 0) || !(dt > 0) do return 0
	total := carry^ + rate * dt
	spawned := u32(total)
	carry^ = total - f32(spawned)
	return spawned
}
