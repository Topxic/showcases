#version 450
#extension GL_GOOGLE_include_directive : require
#include "../cloud.glsl"

// ImGui preview of the cloud noise. Samples through the exact same functions (and wind) as the
// ray marcher, so the 2D slice shows how the volume texture scrolls through the cloud.
// Repeat-tiled `tiles` times across the image to make seams visible.

layout(std140, set = 0, binding = 6) uniform PreviewBlock {
    int mode; // 0 worley, 1 fbm, 2 worley + fbm (as used by the cloud)
    float tiles;
    float slice; // z position of the slice inside the cloud cube
    float pad;
};

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

void main() {
    vec3 pos = vec3(tc * tiles - 0.5, slice);
    float worley = sampleWorley(pos, frameCounter);
    float fbm = sampleFBM(pos, frameCounter);

    if (mode == 0)
        fragColor = vec4(vec3(worley), 1.0);
    else if (mode == 1)
        fragColor = vec4(vec3(fbm), 1.0);
    else
        fragColor = vec4(vec3(0.5 * (worley + fbm)), 1.0);
}
