#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#define SMOKE_TEXTURES
#include "smokeHeader.glsl"
#include "scene.glsl"

// Flow part of applyGravity.comp: reset, obstacles and gravity.
layout(location = 0) out vec4 flow;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    vec2 velocity = reset != 0u ? vec2(0.0) : texelFetch(flowTexture, id, 0).xy;
    bool inGrid = all(lessThan(id, gridResolution.xy));
    float s = inGrid ? permeability(id) : 0.0;
    if (s != 0.0) velocity = accelerated(velocity);
    flow = vec4(velocity, 0.0, s);
}
