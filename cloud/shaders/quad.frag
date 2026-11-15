#version 450
#extension GL_GOOGLE_include_directive : require

#include "cloud.glsl"
#include "camera.glsl"
#include "random.glsl"

#define RAYMARCHING_MIN_DIST 1e-3
// Point light
#define LIGHT_SPHERE_RADIUS 0.1
#define LIGHT_ANIMATION_SPEED 0.01
#define LIGHT_RIBBON_SIZE vec3(3.0, 3.0, 1.0)
// Directional light
#define DIRECTIONAL_SHADOW_DIST 1e+1

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

float map(vec3 p) {
    float d = sdEllipsoid(p, vec3(5, 5, 1));
    return d;
}

vec3 currentLightPosition() {
    if (pointLightAnimate == 0u) {
        return pointLightPosition;
    }
    float s = LIGHT_ANIMATION_SPEED * float(frameCounter);
    return LIGHT_RIBBON_SIZE * vec3(sin(s), sin(2.0 * s), cos(s));
}

float remap(float v, float lo0, float hi0, float lo1, float hi1) {
    return lo1 + (v - lo0) * (hi1 - lo1) / (hi0 - lo0);
}

float sampleDensity(vec3 p, float sdfDist) {
    // Offset border by noise
    float edgeNoise = sampleWorley(p * 2.0, frameCounter);
    float d = -sdfDist + sdfDist * (edgeNoise - 0.5);
    float fadeout = smoothstep(0.0, border, d);
    // Outside or exactly on the border
    if (fadeout <= 0.0) {
        return 0.0;
    }

    float noise;
    if (showWorley != 0u) {
        noise = sampleWorley(p, frameCounter);
    } else if (showFBM != 0u) {
        noise = sampleFBM(p, frameCounter);
    } else {
        noise = 0.5 * (sampleWorley(p, frameCounter) + sampleFBM(p, frameCounter));
    }
    return max(remap(noise, 1.0 - fadeout, 1.0, 0.0, 1.0), 0.0);
}

float marchStep(vec3 ro, vec3 rd, inout float t, float volStep, out float segLen) {
    vec3 p = ro + rd * t;
    float dist = map(p);

    if (dist < RAYMARCHING_MIN_DIST) {
        segLen = volStep;
        t += volStep;
        return sampleDensity(p, dist);
    }

    segLen = dist;
    t += dist;
    return 0.0;
}

float lightTransmittance(vec3 p, vec3 L, float maxDist, float jitter) {
    float t = 0.0;
    // Jitter the whole step sequence to prevent banding
    float stepSize = lightStepSize * (0.75 + 0.5 * jitter);
    float opticalDepth = 0.0;

    for (int j = 0; j < lightMaxSteps && t < maxDist; ++j) {
        float segLen;
        // Don't integrate past the light source
        float density = marchStep(p, L, t, min(stepSize, maxDist - t), segLen);
        opticalDepth += density * segLen;

        if (beersLaw(opticalDepth) < lightEarlyExitAlpha) {
            break;
        }
        stepSize *= lightStepGrowth;
    }

    return beersLaw(opticalDepth);
}

// Include backwards scattering component
float phaseFunction(vec3 rayDir, vec3 L) {
    float theta = acos(clamp(dot(rayDir, L), -1.0, 1.0));
    return mix(
        henyeyGreenstein(theta, henyeyGreen_G),
        henyeyGreenstein(theta, -henyeyGreen_G),
        henyeyGreen_K);
}

vec3 inScatteredLight(vec3 p, vec3 rayDir, vec3 lightPos, uint seed) {
    vec3 toLight = lightPos - p;
    float lightDist = max(length(toLight), 1e-4);
    vec3 L = toLight / lightDist;

    float shadow = lightTransmittance(p, L, lightDist, toFloat(hash(seed, 1u)));
    float phase = phaseFunction(rayDir, L);

    // Falloff clamped at the light sphere: samples right next to the light would blow up otherwise
    float falloffDist = max(lightDist, LIGHT_SPHERE_RADIUS);
    return pointLightIntensity * pointLightColor * shadow * phase / (falloffDist * falloffDist);
}

// Unit vector pointing towards the directional light
vec3 directionalLightDir() {
    float azimuth = radians(directionalLightAzimuth);
    float pitch = radians(directionalLightPitch);
    return vec3(cos(pitch) * cos(azimuth), cos(pitch) * sin(azimuth), sin(pitch));
}

vec3 inScatteredDirectionalLight(vec3 p, vec3 rayDir, uint seed) {
    if (directionalLightIntensity <= 0.0) {
        return vec3(0.0);
    }
    vec3 L = directionalLightDir();
    float shadow = lightTransmittance(p, L, DIRECTIONAL_SHADOW_DIST, toFloat(hash(seed, 2u)));
    float phase = phaseFunction(rayDir, L);
    return directionalLightIntensity * directionalLightColor * shadow * phase;
}

vec3 background(vec3 dir) {
    const vec3 c1 = vec3(7, 42, 200) / 255.0;
    const vec3 c2 = vec3(30, 150, 252) / 255.0;
    const float horizon = 0.2;

    float pitch = atan(dir.z, length(dir.xy));
    return mix(c1, c2, smoothstep(horizon, 0.0, pitch));
}

// Distance along the ray to the first hit with the sphere, or -1 if missed/behind the origin.
float intersectSphere(vec3 ro, vec3 rd, vec3 center, float radius) {
    vec3 oc = ro - center;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float h = b * b - c;
    if (h < 0.0) {
        return -1.0;
    }
    h = sqrt(h);
    float t = -b - h;
    // Camera inside the sphere -> use the exit point
    if (t < 0.0) {
        t = -b + h;
    }
    return t;
}

vec3 toneMapper(vec3 color) {
    // exposure tone mapping
    vec3 mapped = vec3(1.0) - exp(-color * exposure);
    // gamma correction
    mapped = pow(mapped, vec3(1.0 / gamma));

    return mapped;
}

void main() {
    uint seed = hash(uint(gl_FragCoord.x), uint(gl_FragCoord.y), uint(frameCounter));
    vec3 rayDir = spawnRay(tc);
    float t = 0.0;
    float transmittance = 1.0;
    // Premultiplied by the cloud's opacity
    vec3 cloudColor = vec3(0.0);
    vec3 ambient = ambientIntensity * ambientColor;

    vec3 lightPos = currentLightPosition();

    // The light sphere is an opaque surface: march only up to it
    float tLight = intersectSphere(cameraEye, rayDir, lightPos, LIGHT_SPHERE_RADIUS);
    bool lightHit = tLight >= 0.0;
    float tMax = lightHit ? min(tLight, raymarchMaxDist) : raymarchMaxDist;

    // Grows with every sample inside the cloud: fine detail up front, cheaper steps deeper in
    float volumeStep = volumeStepSize;

    for (int i = 0; i < raymarchMaxSteps; ++i) {
        if (t > tMax || transmittance < volumeEarlyExitAlpha) {
            break;
        }

        uint stepSeed = hash(seed, uint(i));
        // Randomly jitter stepsize to prevent banding
        float stepSize = volumeStep * (0.75 + 0.5 * toFloat(stepSeed));
        vec3 rayPos = cameraEye + rayDir * t;

        float segLen;
        float density = marchStep(cameraEye, rayDir, t, stepSize, segLen);
        // Empty space: nothing to light
        if (density <= 0.0) {
            continue;
        }
        volumeStep *= volumeStepGrowth;

        float stepTransmittance = beersLaw(density * segLen);
        vec3 light = inScatteredLight(rayPos, rayDir, lightPos, stepSeed)
                   + inScatteredDirectionalLight(rayPos, rayDir, stepSeed)
                   + ambient;
        cloudColor += transmittance * (1.0 - stepTransmittance) * light;
        transmittance *= stepTransmittance;
    }

    float alpha = 1.0 - transmittance;
    // Whatever is behind the clouds: the light sphere or the sky
    vec3 behind = lightHit ? pointLightColor : background(rayDir);
    vec3 color = transmittance * behind;
    if (alpha > 0.0) {
        color += alpha * toneMapper(cloudColor / alpha);
    }

    fragColor = vec4(color, 1);
}
