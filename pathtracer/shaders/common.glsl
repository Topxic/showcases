// Shared by the path tracer compute and display passes.
// Include after `#version 450` and `#extension GL_GOOGLE_include_directive : require`.
//
// Bindings: 0 PathTracerParams (PropertySystem)   1 FrameBlock   2 accumulation image
//           3 scene objects (compute only, declared in pathtracer.comp)
// The image is row-major: index = y * width + x.

#ifdef PT_READ_ONLY
#define PT_BUFFER readonly buffer // fragment stage: WebGPU only allows read-only storage there
#else
#define PT_BUFFER buffer
#endif

layout(std140, set = 0, binding = 0) uniform PathTracerParams {
    int maximalRayMarchingSteps;
    float maximalRayMarchingDistance;
    int maxBounces;
    float ambientIntensity; // uniform environment radiance seen by escaping rays
    float fireflyClamp;     // upper bound on one sample's radiance; 0 = off

    uint withAntiAliasing;
    int tileSizeExponent;

    uint withFocalDepth;
    uint automatic;
    float focalDepth;
    float aperture;
};

layout(std140, set = 0, binding = 1) uniform FrameBlock {
    vec2 imageResolution;
    float time;
    uint frameCounter;
    vec3 cameraPosition;
    vec3 cameraDirection;
    int objectCount; // entries used in the compute pass's SceneObjects buffer (binding 3)
    // Autofocus distance: where the camera's centre ray hits, marched once per frame on the CPU
    // because it is the same scalar in every invocation. 0 = the centre ray left the scene.
    float autoFocalDepth;
};

layout(std430, set = 0, binding = 2) PT_BUFFER ImageBuffer {
    vec4 image[];
};
