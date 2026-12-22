// Bindings of the compute generators. The fragment shaders for WebGL 2, which has no compute, are in
// webgl/ and share noiseCommon.glsl, worley.glsl and fbm.glsl.
#include "noiseCommon.glsl"

layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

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
