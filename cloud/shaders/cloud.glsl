#ifndef CLOUD_GLSL
#define CLOUD_GLSL

#include "math.glsl"

// Bindings:
//   0: CloudParams (PropertySystem)
//   1: FrameBlock (camera, time)
//   2: worley
//   3: fbm

layout(std140, set = 0, binding = 0) uniform CloudParams {
    float absorption;
    float border;
    float henyeyGreen_G;
    float henyeyGreen_K;
    uint showFBM;
    uint showWorley;
    uint animateLight;
    float exposure;
    float gamma;
    float lightIntensity;
    vec3 lightPosition;
    vec3 lightColor;
};

layout(std140, set = 0, binding = 1) uniform FrameBlock {
    vec3 cameraEye;
    float cameraFovDeg;
    vec3 cameraCenter;
    float aspect;
    vec3 cameraUp;
    uint frameCounter;
};

layout(set = 0, binding = 2) uniform texture3D worleyTex;
layout(set = 0, binding = 3) uniform texture3D fbmTex;
layout(set = 0, binding = 4) uniform sampler noiseSampler;

const vec3 wind1 = vec3(0.06, 0.0, 0.02);
const vec3 wind2 = vec3(0.12, 0.0, -0.08);
const float speed = 0.02;

// textureLod, not texture: WGSL requires implicit-derivative sampling to be in uniform control
// flow, which the per-pixel ray march loop is not. The noise has a single mip level anyway.
float sampleFBM(vec3 pos, uint offset) {
    vec3 uvw = pos + 0.5;
    float scaledOffset = speed * offset;
    uvw += wind1 * scaledOffset;
    uvw += wind2 * (scaledOffset + cos(pos.y * 2.0) * 0.5);
    return textureLod(sampler3D(fbmTex, noiseSampler), uvw, 0.0).r;
}

float sampleWorley(vec3 pos, uint offset) {
    vec3 uvw = pos + 0.5;
    float scaledOffset = speed * offset;
    uvw += wind1 * scaledOffset;
    uvw += wind2 * (scaledOffset + sin(pos.y * 2.0) * 0.5);
    return textureLod(sampler3D(worleyTex, noiseSampler), uvw, 0.0).r;
}

float henyeyGreenstein(float theta, float g) {
    float denom = 1.0 + g * g - 2.0 * g * cos(theta);
    return (1.0 - g * g) / (sqrt(denom * denom * denom) * (4.0 * PI));
}

float beersLaw(float dist) {
    return exp(-dist * absorption);
}

float powderEffect(float dist) {
    return 1.0 - beersLaw(dist);
}

// https://www.desmos.com/calculator/qtkg1q1q3w?lang=de
float beersPowder(float dist) {
    return beersLaw(dist) * powderEffect(dist);
}

#endif // CLOUD_GLSL
