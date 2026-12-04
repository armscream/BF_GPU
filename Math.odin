// BF_GPU/Math.odin
//
// Renderer-local matrix helpers. Mat4 / Mat3 are column-major; projections are
// right-handed, looking down -Z, clip depth [0, 1] (Vulkan convention).

package BF_GPU

import mth "../../Core/BF_Math"
import "core:math"
import "core:simd"

MAT4_IDENTITY :: mth.MAT4_IDENTITY
MAT3_IDENTITY :: [9]f32{1, 0, 0, 0, 1, 0, 0, 0, 1}

// Shared implementations live in Core/BF_Math; aliases keep call sites unchanged.
mat4_mul :: mth.mat4_mul
mat4_transform_point :: mth.mat4_transform_point
mat4_from_trs :: mth.mat4_from_trs
mat4_inverse :: mth.mat4_inverse

mat3_from_mat4 :: proc(m: mth.Mat4) -> [9]f32 {
	return [9]f32{m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]}
}

mat4_from_mat3 :: proc(n: [9]f32) -> mth.Mat4 {
	return mth.Mat4 {
		n[0], n[1], n[2], 0,
		n[3], n[4], n[5], 0,
		n[6], n[7], n[8], 0,
		0, 0, 0, 1,
	}
}

// Returns ok=false (and the identity) for singular (zero-scaled) bases.
mat3_inverse :: proc(n: [9]f32) -> (out: [9]f32, ok: bool) {
	a, b, c := n[0], n[3], n[6] // row 0
	d, e, f := n[1], n[4], n[7] // row 1
	g, h, i := n[2], n[5], n[8] // row 2

	det := a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
	if abs(det) < 1e-12 {
		return MAT3_IDENTITY, false
	}
	inv_det := 1.0 / det

	// Row-major adjugate / det.
	iv: [3][3]f32
	iv[0][0] = (e * i - f * h) * inv_det
	iv[0][1] = (c * h - b * i) * inv_det
	iv[0][2] = (b * f - c * e) * inv_det
	iv[1][0] = (f * g - d * i) * inv_det
	iv[1][1] = (a * i - c * g) * inv_det
	iv[1][2] = (c * d - a * f) * inv_det
	iv[2][0] = (d * h - e * g) * inv_det
	iv[2][1] = (b * g - a * h) * inv_det
	iv[2][2] = (a * e - b * d) * inv_det

	for col in 0 ..< 3 {
		for row in 0 ..< 3 {
			out[col * 3 + row] = iv[row][col]
		}
	}
	return out, true
}

// Inverse-transpose of the upper-left 3x3 (correct normal transform under
// non-uniform scale); falls back to the plain block when singular.
mat3_normal_from_mat4 :: proc(m: mth.Mat4) -> [9]f32 {
	basis := mat3_from_mat4(m)
	inv, ok := mat3_inverse(basis)
	if !ok {
		return basis
	}
	out: [9]f32
	for col in 0 ..< 3 {
		for row in 0 ..< 3 {
			out[col * 3 + row] = inv[row * 3 + col]
		}
	}
	return out
}

// Inverts a transform whose last row is (0,0,0,1) (rotation, scale, shear).
mat4_affine_inverse :: proc(m: mth.Mat4) -> (out: mth.Mat4, ok: bool) {
	basis := mat3_from_mat4(m)
	inv3, inv_ok := mat3_inverse(basis)
	if !inv_ok {
		return MAT4_IDENTITY, false
	}

	out[0], out[1], out[2] = inv3[0], inv3[1], inv3[2]
	out[4], out[5], out[6] = inv3[3], inv3[4], inv3[5]
	out[8], out[9], out[10] = inv3[6], inv3[7], inv3[8]
	out[3], out[7], out[11] = 0, 0, 0

	tx, ty, tz := m[12], m[13], m[14]
	out[12] = -(inv3[0] * tx + inv3[3] * ty + inv3[6] * tz)
	out[13] = -(inv3[1] * tx + inv3[4] * ty + inv3[7] * tz)
	out[14] = -(inv3[2] * tx + inv3[5] * ty + inv3[8] * tz)
	out[15] = 1
	return out, true
}

// fov_y is in radians.
mat4_perspective :: proc(fov_y, aspect, near, far: f32) -> mth.Mat4 {
	out: mth.Mat4
	if fov_y <= 0 || aspect <= 0 || near <= 0 || far <= near {
		return MAT4_IDENTITY
	}
	f := 1.0 / math.tan(fov_y * 0.5)
	out[0] = f / aspect
	out[5] = f
	out[10] = far / (near - far)
	out[11] = -1
	out[14] = (far * near) / (near - far)
	return out
}

// `height` is the full vertical extent in world units.
mat4_orthographic :: proc(height, aspect, near, far: f32) -> mth.Mat4 {
	out: mth.Mat4
	if height <= 0 || aspect <= 0 || far <= near {
		return MAT4_IDENTITY
	}
	out[0] = 2.0 / (height * aspect)
	out[5] = 2.0 / height
	out[10] = 1.0 / (near - far)
	out[14] = near / (near - far)
	out[15] = 1
	return out
}

// Negates the Y row, converting a Y-up projection into Vulkan orientation.
mat4_y_flip :: proc(m: mth.Mat4) -> mth.Mat4 {
	out := m
	out[1] = -out[1]
	out[5] = -out[5]
	out[9] = -out[9]
	out[13] = -out[13]
	return out
}

// Extracts the six world-space clip planes (left, right, bottom, top, near,
// far) as normalised (nx, ny, nz, w) with dot(n, p) - w > 0 meaning "inside",
// matching sphere_outside_frustum and CullingMath.glsl::TestSphereFrustum.
frustum_planes_from_view_proj :: proc(vp: mth.Mat4) -> [6]mth.Vec4 {
	row :: #force_inline proc(m: mth.Mat4, r: int) -> mth.Vec4 {
		return mth.Vec4{m[r], m[4 + r], m[8 + r], m[12 + r]}
	}
	r0 := row(vp, 0)
	r1 := row(vp, 1)
	r2 := row(vp, 2)
	r3 := row(vp, 3)

	planes: [6]mth.Vec4
	planes[0] = r3 + r0 // left
	planes[1] = r3 - r0 // right
	planes[2] = r3 + r1 // bottom
	planes[3] = r3 - r1 // top
	planes[4] = r2 // near (clip depth 0..1)
	planes[5] = r3 - r2 // far

	for &p in planes {
		len := math.sqrt(p.x * p.x + p.y * p.y + p.z * p.z)
		if len > 1e-12 {
			p /= len
		}
		// Gribb-Hartmann stores dot(n, p) + d >= 0; consumers evaluate
		// dot(n, p) - w, so negate d into w.
		p.w = -p.w
	}
	return planes
}

// Converts a world-space AABB into the sphere + box pair culling consumes.
aabb_to_culling_bounds :: proc(box: mth.AABB) -> Culling_Bounds {
	centre := mth.Vec3 {
		(box.min.x + box.max.x) * 0.5,
		(box.min.y + box.max.y) * 0.5,
		(box.min.z + box.max.z) * 0.5,
	}
	ex := box.max.x - centre.x
	ey := box.max.y - centre.y
	ez := box.max.z - centre.z
	return Culling_Bounds {
		centre = centre,
		radius = math.sqrt(ex * ex + ey * ey + ez * ez),
		min = box.min,
		max = box.max,
	}
}

// World-space AABB of `box` after `m` (transform-the-8-corners expansion).
// The eight corners are transformed four at a time per axis; only the min/max
// survive, so the corner order is irrelevant.
aabb_transform :: proc(box: mth.AABB, m: mth.Mat4) -> mth.AABB {
	xs := simd.f32x8{box.min.x, box.max.x, box.min.x, box.max.x, box.min.x, box.max.x, box.min.x, box.max.x}
	ys := simd.f32x8{box.min.y, box.min.y, box.max.y, box.max.y, box.min.y, box.min.y, box.max.y, box.max.y}
	zs := simd.f32x8{box.min.z, box.min.z, box.min.z, box.min.z, box.max.z, box.max.z, box.max.z, box.max.z}

	tx := m[0] * xs + m[4] * ys + m[8] * zs + m[12]
	ty := m[1] * xs + m[5] * ys + m[9] * zs + m[13]
	tz := m[2] * xs + m[6] * ys + m[10] * zs + m[14]

	return mth.AABB {
		min = {simd.reduce_min(tx), simd.reduce_min(ty), simd.reduce_min(tz)},
		max = {simd.reduce_max(tx), simd.reduce_max(ty), simd.reduce_max(tz)},
	}
}
