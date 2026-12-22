#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#include "slice.glsl"

layout(set = 0, binding = 2) uniform texture3D rawNoise;
layout(set = 0, binding = 3) uniform texture2D totalRange; // one texel

// One z slice of the final volume: the raw values rescaled to [0, 1].
layout(location = 0) out vec4 value;

void main() {
    vec2 range = texelFetch(totalRange, ivec2(0), 0).rg;
    float raw = texelFetch(rawNoise, ivec3(ivec2(gl_FragCoord.xy), slice), 0).r;
    value = vec4((raw - range.x) / max(range.y - range.x, 1e-20));
}
