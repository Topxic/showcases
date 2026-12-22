#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#define SMOKE_TEXTURES
#include "smokeHeader.glsl"
#include "scene.glsl"

// Smoke part of applyGravity.comp: reset and the smoke source.
layout(location = 0) out vec4 smoke;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    float intensity;
    smoke = vec4(reset != 0u ? 1.0 : loadField(id.x, id.y, M_FIELD));
    if (smokeSource(id, intensity)) smoke = vec4(intensity);
}
