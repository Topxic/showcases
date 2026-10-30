#version 450
#extension GL_GOOGLE_include_directive : require
#include "cloud.glsl"
#include "camera.glsl"

#define RAYMARCHING_MIN_DIST 5e-4
#define RAYMARCHING_MAX_DIST 1e+4
#define RAYMARCHING_MAX_STEPS 64

#define VOLUME_EARLY_EXIT_ALPHA 1e-3
#define VOLUME_MAX_STEPS 16
#define VOLUME_STEP_SIZE 1e-2
#define VOLUME_MAX_LIGHT_STEPS 16
#define VOLUME_LIGHT_STEP_SIZE 1e-2

#define RR_MIN_SAMPLES 16
#define RR_PROBABILITY 0.05

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

vec3 toneMapper(vec3 color) {
    // exposure tone mapping
    vec3 mapped = vec3(1.0) - exp(-color * exposure);
    // gamma correction 
    mapped = pow(mapped, vec3(1.0 / gamma));
  
    return mapped;
}

bool russianRoulette(int idx, vec2 seed) {
    return !(idx < RR_MIN_SAMPLES || rnd(seed) < RR_PROBABILITY);
}

float map(vec3 p) {
    float box = sdBox(p, vec3(1.0));
    float sphere = sdSphere(p, 1.0);
    return mix(sphere, box, 0.5 + 0.5 * sin(totalTime));
}

float getOpacity(vec3 p, int i) {
    float density;
    if (showWorley != 0u) {
        density = sampleWorley(p, totalTime);
    } else if (showFBM != 0u) {
        density = sampleFBM(p, totalTime);
    } else {
        density = sampleDensity(p, totalTime);
    }
    return 1.0 - beersPowder((i + 1) * VOLUME_STEP_SIZE * density);
}

void main() {
    vec3 rayDir = spawnRay(tc);
    float t = 0.0;
    bool hit = false;
    for (int i = 0; i < RAYMARCHING_MAX_STEPS && t < RAYMARCHING_MAX_DIST; ++i) {
        
        vec3 rayPos = cameraEye + rayDir * t;
        float dist = map(rayPos);

        if (dist < RAYMARCHING_MIN_DIST) {
            hit = true;
            break;
        }
        t += dist;
    }

    // Check for intersection with point light
    vec3 pointLightPlane = intersectLinePlane(cameraEye, rayDir, lightPosition, -rayDir);
    bool lightSourceHit = distance(lightPosition, pointLightPlane) < 0.1 &&
                          dot(normalize(lightPosition - cameraEye), rayDir) > 0.0;

    // No volume hit => discard
    if (!hit) {
        if (lightSourceHit) {
            fragColor = vec4(lightColor, 1.0);
            return;
        } else {
            discard;
        }
    }

    // Sample cloud volume
    vec3 volumeStart = cameraEye + rayDir * t;
    t = 0.0;
    vec3 color = vec3(0.0);
    float volumeTransparency = 1.0;

    // Sample through volume with constant step size 
    // until max iteration exceeded or end of volume reached
    for (int i = 0; i < VOLUME_MAX_STEPS && volumeTransparency > VOLUME_EARLY_EXIT_ALPHA; ++i) {
        // Random jitter inside step range to prevent banding
        float random = rnd(vec2(rnd(gl_FragCoord.xy), float(i)));
        float stepT = abs(float(i) + (random - 0.5) * 0.5) * VOLUME_STEP_SIZE;
        vec3 volumeSample = volumeStart + rayDir * stepT;

        // Sample is outside of volume
        float dist = map(volumeSample);
        if (dist > RAYMARCHING_MIN_DIST) {
            break;
        }

        // Reduce transparency based on density
        volumeTransparency *= getOpacity(volumeSample, i);

        // Sample along light ray
        float lightTransparency = 1.0;
        vec3 lightRayDir = normalize(lightPosition - volumeSample);
        for (int j = 0; j < VOLUME_MAX_LIGHT_STEPS && lightTransparency > VOLUME_EARLY_EXIT_ALPHA; ++j) {

            // Random jitter inside step range to prevent banding
            random = rnd(vec2(rnd(gl_FragCoord.xy), float(j)));
            float lightT = abs(float(j) + (random - 0.5) * 0.5) * VOLUME_STEP_SIZE;
            vec3 lightSample = volumeSample + lightRayDir * lightT;

            // Sample is outside of volume
            dist = map(lightSample);
            if (dist > RAYMARCHING_MIN_DIST) {
                break;
            }

            // Reduce transparency based on density
            lightTransparency *= getOpacity(lightSample, j);
        }

        float cosTheta = acos(abs(dot(lightRayDir, -rayDir)));
        // Include backwards scattering component
        float phase = mix(
            henyeyGreenstein(cosTheta, henyeyGreen_G), 
            henyeyGreenstein(cosTheta, -henyeyGreen_G),
            henyeyGreen_K);
        // Weight by distance
        float lightRayDist = distance(lightPosition, volumeSample);

        color += lightIntensity 
               * lightTransparency 
               * phase 
               * 1.0 / (lightRayDist * lightRayDist)
               * lightColor 
               * volumeTransparency;

        // Heuristic early ray stop optimization
        if(russianRoulette(i, vec2(random, random))) {
            break;
        }
    }

    float opacity = 1.0 - volumeTransparency;

    if (lightSourceHit) {
        color = mix(color, lightColor, volumeTransparency);
    }
    color = toneMapper(color);
    fragColor = vec4(color, opacity);
}
