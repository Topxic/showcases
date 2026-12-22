#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#include "slice.glsl"

layout(set = 0, binding = 3) uniform texture2D ranges;

// Combines the ranges along y (slice = 0) into one row, then that row along x (slice = 1).
layout(location = 0) out vec4 range;

void main() {
    int x = int(gl_FragCoord.x);
    vec2 r = texelFetch(ranges, ivec2(slice == 0 ? x : 0, 0), 0).rg;
    for (int i = 1; i < resolution; ++i) {
        vec2 v = texelFetch(ranges, slice == 0 ? ivec2(x, i) : ivec2(i, 0), 0).rg;
        r = vec2(min(r.x, v.x), max(r.y, v.y));
    }
    range = vec4(r, 0.0, 0.0);
}
