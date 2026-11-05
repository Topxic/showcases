#version 450
#extension GL_GOOGLE_include_directive : require
#define PT_READ_ONLY
#include "common.glsl"

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

#define EXPOSURE 1.0

void main() {
    ivec2 id = clamp(ivec2(tc * imageResolution), ivec2(0), ivec2(imageResolution) - 1);
    vec3 hdr = image[id.y * int(imageResolution.x) + id.x].rgb;

    vec3 ldr = pow(EXPOSURE * hdr, vec3(1.0 / 2.2));
    fragColor = vec4(ldr, 1.0);
}
