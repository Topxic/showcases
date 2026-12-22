// Shared by the path tracer compute and display passes.
// Include after `#version 450` and `#extension GL_GOOGLE_include_directive : require`.
//
// Bindings: 0 PathTracerParams (PropertySystem)   1 FrameBlock   2 accumulation image
//           3 scene objects (path tracer only, declared in tracer.glsl)
//           4 preview image (display only, declared in display.glsl)
// The image is row-major: index = y * width + x. With PT_TEXTURES defined (WebGL 2, which has no
// storage buffers) it is a texture, and the objects are in a uniform buffer.

#define MAX_OBJECTS 128 // with PT_TEXTURES: 16 KB, the largest uniform buffer WebGL 2 guarantees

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
    // The coarse image of the whole frame that is shown until the tiles have replaced it. While
    // tracePreview is set, the path tracer writes that image instead of a tile.
    vec2 previewResolution;
    uint previewSeed; // differs per preview, so that its noise does not stick to the screen
    uint tracePreview;
};

#ifdef PT_TEXTURES
layout(set = 0, binding = 2) uniform texture2D imageTexture;
vec4 loadPixel(ivec2 id) { return texelFetch(imageTexture, id, 0); }
#else
layout(std430, set = 0, binding = 2) PT_BUFFER ImageBuffer {
    vec4 image[];
};
vec4 loadPixel(ivec2 id) { return image[id.y * int(imageResolution.x) + id.x]; }
#endif
