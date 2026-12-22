#version 450
#extension GL_GOOGLE_include_directive : require
#include "../noiseCommon.glsl"
#include "../worley.glsl"
#include "slice.glsl"

// One z slice of the raw noise volume.
layout(location = 0) out vec4 raw;

void main() {
    raw = vec4(noiseValue(ivec3(ivec2(gl_FragCoord.xy), slice), ivec3(resolution)));
}
