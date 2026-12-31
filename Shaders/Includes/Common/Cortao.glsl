// CORTAO Reference Implementation v1.0.3
//
// MIT License
//
// Copyright (c) 2026 Daniel Isheden
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef BF_GPU_COMMON_CORTAO_GLSL
#define BF_GPU_COMMON_CORTAO_GLSL

// CORTAO (Circular Occluder Ray-Traced Ambient Occlusion) shared helpers.
// Adapted to BF_GPU's full-res depth/normal buffers and spatial filter. No
// temporal history is used.

#define CORTAO_PACKED_NORMAL_BITS 10
#define CORTAO_RAY_COUNT 16
#define CORTAO_SAMPLE_COUNT 16
#define CORTAO_PACKED_MIPS 6

const float CORTAO_PI  = 3.1415926535897932384626433832795;
const float CORTAO_PI2 = 6.283185307179586476925286766559;
const float CORTAO_GOLDEN_ANGLE = 2.3999632297286533222315555066336;

uint cortao_seed(uvec2 coords) {
    uvec2 q = coords * uvec2(1719413u * 929u, 140473u * 2467u * 11u);
    return q.x ^ q.y;
}

uint cortao_hash(uint n) {
    return n * (n ^ (n >> 15u));
}

uvec2 cortao_hash(uvec2 n) {
    return n * (n ^ (n >> 15u));
}

uvec2 cortao_unpack16(uint x) {
    return uvec2(x & 0xFFFFu, x >> 16u);
}

// Spheremap-style packed normal used inside the 10-bit payload.
uint cortao_encode_normal(vec3 normal, vec2 dither) {
    const uint bits_per_component = uint(CORTAO_PACKED_NORMAL_BITS / 2);
    const uint component_mask = (1u << bits_per_component) - 1u;
    const uint component_max = component_mask >> 1u;
    vec2 encoded = normal.xy * inversesqrt(normal.z * 2.0 + 2.0);
    ivec2 values = ivec2(floor(encoded * float(component_max) + dither));
    return (uint(values.x) & component_mask) |
           ((uint(values.y) & component_mask) << bits_per_component);
}

ivec2 cortao_unpack_normal5(uint packed_data) {
    int x = int(packed_data & 31u);
    int y = int((packed_data >> 5u) & 31u);
    if (x >= 16) x -= 32;
    if (y >= 16) y -= 32;
    return ivec2(x, y);
}

vec3 cortao_decode_normal(uint packed_data) {
    ivec2 values = cortao_unpack_normal5(packed_data);
    vec2 e = vec2(values) * (1.0 / 15.0);
    float z = 1.0 - e.x * e.x - e.y * e.y;
    return vec3(e * (2.0 * sqrt(max(z, 0.0))), z * 2.0 - 1.0);
}

// Octahedral encoding for the compact view-space normal target (RG16_UNORM).
vec2 cortao_oct_encode(vec3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-5);
    vec2 e = n.xy;
    if (n.z < 0.0) {
        e = (1.0 - abs(e.yx)) * vec2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);
    }
    return e * 0.5 + 0.5;
}

vec3 cortao_oct_decode(vec2 e) {
    e = e * 2.0 - 1.0;
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return normalize(n);
}

vec3 cortao_ray_direction(uint rayIndex) {
    float angle = float(rayIndex) * CORTAO_GOLDEN_ANGLE;
    float radius = sqrt((float(rayIndex) + 0.5) / float(CORTAO_RAY_COUNT));
    return vec3(cos(angle) * radius, sin(angle) * radius, sqrt(1.0 - radius * radius));
}

void cortao_construct_tangent_basis(vec3 normal, out vec3 tangent, out vec3 bitangent) {
    float a = 1.0 / (1.0 + normal.z);
    float b = normal.x * normal.y * a;
    tangent = vec3(normal.x * normal.x * a - 1.0, b, normal.x);
    bitangent = vec3(b, normal.y * normal.y * a - 1.0, normal.y);
}

#endif
