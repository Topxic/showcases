#version 450
#extension GL_GOOGLE_include_directive : require

#include "cloud.glsl"
#include "camera.glsl"
#include "random.glsl"

#define RAYMARCHING_MIN_DIST 1e-3
#define RAYMARCHING_MAX_DIST 5e+1
#define RAYMARCHING_MAX_STEPS 2048

#define VOLUME_EARLY_EXIT_ALPHA 1e-3
#define VOLUME_STEP_SIZE 0.03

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

bool russianRoulette(uint idx, uint seed) {
    return !(idx < RR_MIN_SAMPLES || toFloat(seed) < RR_PROBABILITY);
}

float map(vec3 p) {
    const vec3 spacing = vec3(5.0, 5.0, 0.0);
    vec3 q = p - spacing * round(p / spacing);

    float box = sdBox(q, vec3(1.0));
    float sphere = sdSphere(q, 1.0);
    return mix(sphere, box, 0.5 + 0.5 * sin(0.02 * frameCounter));
}

float remap(float v, float lo0, float hi0, float lo1, float hi1) {
    return lo1 + (v - lo0) * (hi1 - lo1) / (hi0 - lo0);
}

float getOpacity(vec3 p, float dist, float fadeout, bool isLightSample) {
    float density;
    if (showWorley != 0u) {
        density = sampleWorley(p, frameCounter);
    } else if (showFBM != 0u) {
        density = sampleFBM(p, frameCounter);
    } else {
        float worley = sampleWorley(p, frameCounter);
        float fbm = sampleFBM(p, frameCounter);
        float acc = 0.5 * (worley + fbm);
        density = acc;
    }
    density = max(remap(density, 1.0 - fadeout, 1.0, 0.0, 1.0), 0.0);

    if (isLightSample) {
        return 1.0 - beersPowder(dist * density);
    } else {
        return beersLaw(dist * density);
    }
}

vec3 background(vec3 dir) {
    const vec3 c1 = vec3(7, 42, 200) / 255.0;
    const vec3 c2 = vec3(30, 150, 252) / 255.0;
    const vec3 c3 = vec3(162, 214, 249) / 255.0;
    const float horizon = 0.1;

    float pitch = atan(dir.z, length(dir.xy));
    if (pitch > horizon) {
        return mix(c1, c2, smoothstep(1.0, horizon, pitch));
    } else {
        return mix(c3, c2, smoothstep(0.0, horizon, pitch));
    }
}

void main() {
    uint seed = hash(uint(gl_FragCoord.x), uint(gl_FragCoord.y), uint(frameCounter));
    vec3 rayDir = spawnRay(tc);
    float t = 0.0;
    float transmittance = 1.0;
    vec3 color = vec3(0.0);
    bool isInsideCloud = false;

    for (uint i = 0; i < RAYMARCHING_MAX_STEPS; ++i) {

        vec3 rayPos = cameraEye + rayDir * t;
        float dist = map(rayPos);

        if (dist > 0.0) {
            isInsideCloud = false;
        }

        // Ray is leaving scene -> add background contribution
        if (t > RAYMARCHING_MAX_DIST || transmittance < VOLUME_EARLY_EXIT_ALPHA) {
            color += transmittance * background(rayDir);
            break;
        }

        // Ray is right in front of cloud volume
        if (!isInsideCloud && dist < RAYMARCHING_MIN_DIST) {
            // Step into the cloud volume
            rayPos += 0.5 * VOLUME_STEP_SIZE * rayDir;
            t += 0.5 * VOLUME_STEP_SIZE;
            isInsideCloud = true;
        }

        if (isInsideCloud) {
            // Offset border by noise
            float edgeNoise = sampleWorley(rayPos * 2.0, frameCounter);
            float d = -dist + dist * (edgeNoise - 0.5);
            float fadeout = smoothstep(0.0, border, d);

            // Randomly jitter stepsize to prevent banding
            float stepSize = VOLUME_STEP_SIZE * (0.75 + 0.5 * toFloat(hash(seed, i)));
            transmittance *= getOpacity(rayPos, stepSize, fadeout, false);
            t += stepSize;
        } else {
            t += dist;
        }
    }

    fragColor = vec4(color, 1);
}

/*
void main() {
    uint seed = hash(uint(gl_FragCoord.x), uint(gl_FragCoord.y), uint(frameCounter));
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
    for (uint i = 0; i < VOLUME_MAX_STEPS && volumeTransparency > VOLUME_EARLY_EXIT_ALPHA; ++i) {
        // Random jitter inside step range to prevent banding
        uint seed2 = hash(seed, i);
        float random = toFloat(seed2);
        float stepT = abs(float(i) + (random - 0.5) * 0.5) * VOLUME_STEP_SIZE;
        vec3 volumeSample = volumeStart + rayDir * stepT;

        // Sample is outside of volume
        float dist = map(volumeSample);
        if (dist > RAYMARCHING_MIN_DIST) {
            fragColor = vec4(1, 0, 0, 1);
            return;
            break;
        }

        // Reduce transparency based on density
        volumeTransparency *= getOpacity(volumeSample, i, dist);

        // Sample along light ray
        float lightTransparency = 1.0;
        vec3 lightRayDir = normalize(lightPosition - volumeSample);
        for (uint j = 0; j < VOLUME_MAX_LIGHT_STEPS && lightTransparency > VOLUME_EARLY_EXIT_ALPHA; ++j) {

            // Random jitter inside step range to prevent banding
            uint seed3 = hash(seed2, j);
            float random2 = toFloat(seed3);
            float lightT = abs(float(j) + (random - 0.5) * 0.5) * VOLUME_STEP_SIZE;
            vec3 lightSample = volumeSample + lightRayDir * lightT;

            // Sample is outside of volume
            dist = map(lightSample);
            if (dist > RAYMARCHING_MIN_DIST) {
                break;
            }

            // Reduce transparency based on density
            lightTransparency *= getOpacity(lightSample, j, dist);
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
        if(russianRoulette(i, seed2)) {
            break;
        }
    }

    float opacity = 1.0 - volumeTransparency;

    if (lightSourceHit) {
        color = mix(color, lightColor, 1.0);
    }
    color = toneMapper(color);

    color = mix(color, background(rayDir), opacity);

    fragColor = vec4(color, 1.0);
}
*/