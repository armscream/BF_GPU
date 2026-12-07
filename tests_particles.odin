// BF_GPU/tests_particles.odin
//
// CPU-only particle scheduling tests: the simulation shader shares the same
// RNG, active-count and bucket semantics.

package BF_GPU

import "core:math"
import "core:testing"

@(test)
particle_hash_is_deterministic :: proc(t: ^testing.T) {
	a := particle_rand(42, 3, 7, 2)
	b := particle_rand(42, 3, 7, 2)
	testing.expect_value(t, a, b)
	testing.expect(t, a >= 0.0 && a < 1.0)
	testing.expect(t, particle_rand(42, 4, 7, 2) != a)
	testing.expect(t, particle_rand(43, 3, 7, 2) != a)
	testing.expect(t, particle_rand(42, 3, 8, 2) != a)
}

@(test)
particle_active_count_respects_rate_lifetime_and_quality :: proc(t: ^testing.T) {
	// Steady state = rate * lifetime, capped by the authored max.
	testing.expect_value(t, particle_active_count(10.0, 2.0, 100, 2), u32(20))
	testing.expect_value(t, particle_active_count(10.0, 2.0, 16, 2), u32(16))
	testing.expect_value(t, particle_active_count(10.0, 2.0, 100, 0), u32(10))
	testing.expect_value(t, particle_active_count(10.0, 2.0, 100, 1), u32(15))
	testing.expect_value(t, particle_active_count(0.0, 2.0, 100, 2), u32(0))
	testing.expect_value(t, particle_active_count(10.0, 0.0, 100, 2), u32(0))
	testing.expect_value(t, particle_active_count(10.0, 2.0, 0, 2), u32(0))
	// Fractional steady state rounds up so a slow emitter still has one slot.
	testing.expect_value(t, particle_active_count(0.1, 1.0, 100, 2), u32(1))
}

@(test)
particle_spawn_accumulator_carries_fractions :: proc(t: ^testing.T) {
	carry: f32
	first := particle_spawn_accumulate(10.0, 0.05, &carry)
	testing.expect_value(t, first, u32(0))
	testing.expectf(t, math.abs(carry - 0.5) < 1e-6, "carry = %v", carry)
	second := particle_spawn_accumulate(10.0, 0.05, &carry)
	testing.expect_value(t, second, u32(1))
	testing.expectf(t, math.abs(carry) < 1e-6, "carry = %v", carry)
}

@(test)
particle_bucket_size_splits_the_budget :: proc(t: ^testing.T) {
	testing.expect_value(t, particle_bucket_size(4096), u32(2048))
	testing.expect_value(t, particle_bucket_size(3), u32(1))
	testing.expect_value(t, particle_bucket_size(0), u32(1))
}
