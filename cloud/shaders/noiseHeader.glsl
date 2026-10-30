// Shared by the GPU noise generators. Replaces the CPU generation of the old cloud renderer
// (float32 data uploaded as RGBA32F), so textures can be R16F and regenerate in milliseconds.
// Include after `#version 450` and `#extension GL_GOOGLE_include_directive : require`.
//
// Bindings: 0 NoiseParams   1 raw values   2 stats   3 output texture
// stats = [ orderedMin, orderedMax, resX, resY, resZ ]; the host initialises it before each
// generation (min = 0xFFFFFFFF, max = 0).
//
// Signed `%` on vectors does not survive SPIR-V -> WGSL (Naga), hence posMod.

layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout(std140, set = 0, binding = 0) uniform NoiseParams {
    float c1, c2, c3; // Worley octave weights
    int octaveCount;
    float persistence;
    int lacunarity;
    float amplitude;
    float scale;
    int seed;
};

layout(std430, set = 0, binding = 1) buffer RawBuffer { float raw[]; };
layout(std430, set = 0, binding = 2) buffer StatsBuffer { uint stats[]; };
layout(set = 0, binding = 3, rgba16f) uniform writeonly image3D outTex; // core WebGPU has no r16float storage


ivec3 resolution() { return ivec3(int(stats[2]), int(stats[3]), int(stats[4])); }

int linearIndex(ivec3 id, ivec3 res) { return id.z * res.x * res.y + id.y * res.x + id.x; }

// Maps floats to uints that sort like the floats, so atomicMin/Max work on them.
uint orderedBits(float f) {
    uint b = floatBitsToUint(f);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}
float fromOrderedBits(uint u) {
    return uintBitsToFloat((u & 0x80000000u) != 0u ? (u & 0x7fffffffu) : ~u);
}

void storeRaw(ivec3 id, ivec3 res, float value) {
    raw[linearIndex(id, res)] = value;
    atomicMin(stats[0], orderedBits(value));
    atomicMax(stats[1], orderedBits(value));
}

uint hashUint(uint key, uint seed) {
    uint k = key;
    k *= 0x27d4eb2du;
    k ^= (k >> 15u);
    k *= 0x85ebca6bu;
    uint h = seed;
    h ^= k;
    h *= 0x9e3779b1u;
    h ^= h >> 16u;
    return h;
}

uint hashUvec3(uvec3 key, uint seed) {
    uvec3 k = key;
    k *= 0x27d4eb2du;
    k ^= (k >> 15u);
    k *= 0x85ebca6bu;
    uint h = seed;
    h ^= k.x;
    h *= 0x9e3779b1u;
    h ^= k.y;
    h *= 0x9e3779b1u;
    h ^= k.z;
    h *= 0x9e3779b1u;
    h ^= h >> 16u;
    return h;
}

int posMod(int a, int n) {
    int r = a - (a / n) * n;
    return r < 0 ? r + n : r;
}
ivec3 posMod(ivec3 a, ivec3 n) { return ivec3(posMod(a.x, n.x), posMod(a.y, n.y), posMod(a.z, n.z)); }
