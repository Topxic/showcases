#version 450
#extension GL_GOOGLE_include_directive : require
#define PT_READ_ONLY
#include "common.glsl"

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

void main() {
    ivec2 id = clamp(ivec2(tc * imageResolution), ivec2(0), ivec2(imageResolution) - 1);
    fragColor = image[id.y * int(imageResolution.x) + id.x];
}
