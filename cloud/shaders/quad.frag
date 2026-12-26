#version 450
#extension GL_GOOGLE_include_directive : require

#include "cloud.glsl"
#include "camera.glsl"
#include "random.glsl"

#define RAYMARCHING_MIN_DIST 1e-3
// Point light
#define LIGHT_SPHERE_RADIUS 0.1
#define LAMP_REACH 12.0 // its light fades out until there
#define LIGHT_ANIMATION_SPEED 0.01
#define LIGHT_RIBBON_SIZE vec3(3.0, 3.0, 1.0)
// Directional light
#define DIRECTIONAL_SHADOW_DIST 1e+1

layout(location = 0) in vec2 tc;
layout(location = 0) out vec4 fragColor;

// Distance to the nearest cloud, and how thick that cloud is (Sky.h)
layout(set = 0, binding = 7) uniform texture3D skyTex;

// How far the noise pushes the surface of a cloud in or out
#define BILLOW 0.22
// Up to here the clouds are drawn with the full detail
#define FULL_DETAIL_DIST 6.0
// Clouds fade into the sky around this distance
#define HAZE_DIST 26.0

vec2 map(vec3 p) {
    float z = clamp(p.z, skyBottom, skyTop);
    float halfTexel = 0.5 / float(textureSize(sampler3D(skyTex, noiseSampler), 0).z);
    vec3 uvw = vec3(p.xy / skyPeriod, clamp((z - skyBottom) / (skyTop - skyBottom), halfTexel, 1.0 - halfTexel));
    vec2 cloud = textureLod(sampler3D(skyTex, noiseSampler), uvw, 0.0).rg;
    // Above and below the clouds, the way to them is at least as long as the way to their layer
    float toLayer = abs(p.z - z);
    return vec2(toLayer > 0.0 ? max(cloud.x, toLayer) + BILLOW : cloud.x, cloud.y);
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
    // Offset border by noise: large billows
    float d = -sdfDist + 2.0 * BILLOW * (sampleWorley(p * 0.6, frameCounter) - 0.5);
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
    vec2 cloud = map(p);
    float dist = cloud.x - BILLOW;

    if (dist < RAYMARCHING_MIN_DIST) {
        segLen = volStep;
        t += volStep;
        return cloud.y * sampleDensity(p, cloud.x);
    }

    // A ray along the surface would use up all its steps on tiny ones and leave a hole in the cloud
    segLen = max(dist, 0.5 * volStep);
    t += segLen;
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

    // Light that was scattered more than once gets deeper into the cloud than the direct light
    return max(beersLaw(opticalDepth), 0.4 * beersLaw(0.25 * opticalDepth));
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
    if (lightDist > LAMP_REACH) {
        return vec3(0.0);
    }
    vec3 L = toLight / lightDist;

    float shadow = lightTransmittance(p, L, lightDist, toFloat(hash(seed, 1u)));
    float phase = phaseFunction(rayDir, L);

    // Falloff clamped at the light sphere: samples right next to the light would blow up otherwise
    float falloffDist = max(lightDist, LIGHT_SPHERE_RADIUS);
    float fade = 1.0 - smoothstep(0.5 * LAMP_REACH, LAMP_REACH, lightDist);
    return pointLightIntensity * fade * pointLightColor * shadow * phase / (falloffDist * falloffDist);
}

// The lamp itself: brighter than the screen can show, so its middle turns white
vec3 lampSurface() {
    return mix(pointLightColor, vec3(1.0), 0.75 * (1.0 - exp(-pointLightIntensity / 60.0)));
}

// Glow around the lamp, by how close the ray passes it
vec3 lampGlow(vec3 rayDir, vec3 lightPos) {
    vec3 toLamp = lightPos - cameraEye;
    float along = dot(toLamp, rayDir);
    if (along <= 0.0) {
        return vec3(0.0);
    }
    float miss = max(length(toLamp - along * rayDir) / LIGHT_SPHERE_RADIUS, 1.0);
    return pointLightColor * (1.0 - exp(-pointLightIntensity / 150.0)) / pow(miss, 1.5);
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
    const vec3 zenith = vec3(28, 84, 168) / 255.0;
    const vec3 horizon = vec3(176, 208, 236) / 255.0;

    float height = max(dir.z, 0.0);
    vec3 sky = mix(horizon, zenith, 1.0 - exp(-4.0 * height));
    // Hazy depth below the horizon
    const vec3 depth = vec3(96, 142, 196) / 255.0;
    sky = mix(sky, depth, 1.0 - exp(-2.5 * max(-dir.z, 0.0)));
    // Glow around the sun
    float toSun = max(dot(dir, directionalLightDir()), 0.0);
    float glow = 0.25 * pow(toSun, 8.0) + 0.5 * pow(toSun, 256.0);
    return mix(sky, directionalLightColor, glow * min(directionalLightIntensity / 10.0, 1.0));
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
    // Mean distance of what is seen of the clouds, for the haze
    float cloudDistance = 0.0;
    // How much of the lamp's glow the clouds in front of it let through
    float lampDist = length(lightPos - cameraEye);
    float lampVisibility = 1.0;

    for (int i = 0; i < raymarchMaxSteps; ++i) {
        if (t > tMax || transmittance < volumeEarlyExitAlpha) {
            break;
        }

        uint stepSeed = hash(seed, uint(i));
        // Randomly jitter stepsize to prevent banding
        // and take longer steps through clouds that are far away
        float stepSize = volumeStep * max(1.0, t / FULL_DETAIL_DIST) * (0.75 + 0.5 * toFloat(stepSeed));
        vec3 rayPos = cameraEye + rayDir * t;

        float segLen;
        float density = marchStep(cameraEye, rayDir, t, stepSize, segLen);
        // Empty space: nothing to light
        if (density <= 0.0) {
            // Between two clouds: start the next one with fine steps again
            if (segLen > 2.0 * stepSize) volumeStep = volumeStepSize;
            continue;
        }
        volumeStep *= volumeStepGrowth;

        float stepTransmittance = beersLaw(density * segLen);
        vec3 light = inScatteredLight(rayPos, rayDir, lightPos, stepSeed)
                   + inScatteredDirectionalLight(rayPos, rayDir, stepSeed)
                   // The sky lights the clouds from above, so their bases are darker
                   + ambient * mix(0.45, 1.0, smoothstep(skyBottom, 1.5, rayPos.z));
        cloudColor += transmittance * (1.0 - stepTransmittance) * light;
        cloudDistance += transmittance * (1.0 - stepTransmittance) * t;
        transmittance *= stepTransmittance;
        if (t < lampDist) lampVisibility = transmittance;
    }

    float alpha = 1.0 - transmittance;
    // Whatever is behind the clouds: the light sphere or the sky
    vec3 behind = lightHit ? lampSurface() : background(rayDir);
    vec3 color = transmittance * behind;
    if (alpha > 0.0) {
        float haze = 1.0 - exp(-pow(cloudDistance / alpha / HAZE_DIST, 2.0));
        color += alpha * mix(toneMapper(cloudColor / alpha), background(rayDir), haze);
    }

    if (!lightHit) {
        // Screen blending: the glow never makes a bright cloud or sky clip
        color += lampVisibility * lampGlow(rayDir, lightPos) * (1.0 - color);
    }

    fragColor = vec4(color, 1);
}
