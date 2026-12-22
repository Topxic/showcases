#version 450
#extension GL_GOOGLE_include_directive : require
#define SMOKE_READ_ONLY
#include "smokeHeader.glsl"

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

void main() {
    // The grid is wide. On an image that is taller than wide (a phone) it stands upright, with the
    // smoke rising from the bottom, instead of being squeezed. tc grows faster along the short side.
    vec2 at = abs(dFdx(tc.x)) > abs(dFdy(tc.y)) ? vec2(1.0 - tc.y, tc.x) : tc;
    vec2 id = gridSpacing * at * vec2(gridResolution.xy);
    ivec2 iid = min(ivec2(at * vec2(gridResolution.xy)), gridResolution.xy - 1);
    vec3 color = vec3(0.11);

    float u, v, p, m;
    if (interpolate != 0u) {
        u = sampleField(id.x, id.y, U_FIELD);
        v = sampleField(id.x, id.y, V_FIELD);
        p = sampleField(id.x, id.y, P_FIELD);
        m = sampleField(id.x, id.y, M_FIELD);
    } else {
        u = loadField(iid.x, iid.y, U_FIELD);
        v = loadField(iid.x, iid.y, V_FIELD);
        p = loadField(iid.x, iid.y, P_FIELD);
        m = loadField(iid.x, iid.y, M_FIELD);
    }

    if (showVelocityField != 0u) {
        color = abs(vec3(u, v, 0.0)) / maxVelocity;
    } else if (showPressureField != 0u) {
        color = vec3(p);
    } else if (m < 0.9) {
        color = vec3(1.0 - m);
    }

    // Obstacle
    if (loadField(iid.x, iid.y, S_FIELD) < 1.0) color = vec3(0.0);

    fragColor = vec4(color, 1.0);
}
