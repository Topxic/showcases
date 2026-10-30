// Shared by the path tracer compute and display passes.
// Include after `#version 450` and `#extension GL_GOOGLE_include_directive : require`.
//
// Bindings: 0 PathTracerParams (PropertySystem)   1 FrameBlock   2 accumulation image
// The image is row-major: index = y * width + x.

#ifdef PT_READ_ONLY
#define PT_BUFFER readonly buffer // fragment stage: WebGPU only allows read-only storage there
#else
#define PT_BUFFER buffer
#endif

layout(std140, set = 0, binding = 0) uniform PathTracerParams {
    int maximalRayMarchingSteps;
    float maximalRayMarchingDistance;
    float epsilon;
    int numberOfBounces;
    uint calculate; // progressive accumulation (depth of field, anti-aliasing) instead of preview
    uint automaticFocalLength;
    float focalLength;
    float aperture;
};

layout(std140, set = 0, binding = 1) uniform FrameBlock {
    vec2 imageResolution;
    float time;
    vec3 cameraPosition;
    int currentFrame;
    vec3 cameraDirection;
    uint update; // camera changed or reset: redraw the preview
};

layout(std430, set = 0, binding = 2) PT_BUFFER ImageBuffer {
    vec4 image[];
};
