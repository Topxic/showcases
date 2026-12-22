#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#include "slice.glsl"

layout(set = 0, binding = 2) uniform texture3D rawNoise;

// Smallest and largest raw value of each column along z.
layout(location = 0) out vec4 range;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    vec2 r = texelFetch(rawNoise, ivec3(id, 0), 0).rr;
    for (int z = 1; z < resolution; ++z) {
        float v = texelFetch(rawNoise, ivec3(id, z), 0).r;
        r = vec2(min(r.x, v), max(r.y, v));
    }
    range = vec4(r, 0.0, 0.0);
}
