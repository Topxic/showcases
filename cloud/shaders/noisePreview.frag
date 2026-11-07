#version 450
#extension GL_GOOGLE_include_directive : require
#include "cloud.glsl"

// ImGui preview of the cloud noise. Samples through the exact same functions (and wind) as the
// ray marcher, so the 2D slice shows how the volume texture scrolls through the cloud.
// Repeat-tiled `tiles` times across the image to make seams visible.

layout(std140, set = 0, binding = 5) uniform PreviewBlock {
    int mode; // 0 worley, 1 fbm, 2 combined (as used by the cloud)
    float tiles;
    float slice; // z position of the slice inside the cloud cube
    float pad;
};

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

void main() {
    vec3 pos = vec3(tc * tiles - 0.5, slice);
    float v;
    if (mode == 0) v = sampleWorley(pos, totalTime);
    else if (mode == 1) v = sampleFBM(pos, totalTime);
    else v = 0.5 * sampleDensity(pos, totalTime); // sum of two [0,1] textures -> [0,1]
    fragColor = vec4(vec3(v), 1.0);
}
