#version 450
#extension GL_GOOGLE_include_directive : require
#define SMOKE_READ_ONLY
#include "smokeHeader.glsl"

layout(location = 0) in vec3 pos;
layout(location = 0) out vec4 fragColor;

const vec3 lightDir = normalize(vec3(-1.0));

vec3 getCuboidExitPos(vec3 origin, vec3 dir, vec3 cuboidSize) {
    vec3 t1 = (-cuboidSize - origin) / dir;
    vec3 t2 = (cuboidSize - origin) / dir;
    vec3 tMax = max(t1, t2);
    float tExit = min(tMax.x, min(tMax.y, tMax.z));
    return origin + tExit * dir;
}

void main() {
    const vec3 eye = cameraEye.xyz;
    const vec3 res = vec3(gridResolution);
    vec3 rayDir = normalize(pos - eye);
    float cellSize = 1.0 / max(res.x, max(res.y, res.z));
    vec3 cuboidSize = res * cellSize;
    // Per cell of a grid that is 32 wide; a coarser grid has fewer, larger cells along the ray.
    float cellThickness = thickness * 32.0 / res.x;

    // World space ray entry and exit positions
    vec3 start = pos;
    vec3 stop = getCuboidExitPos(eye, rayDir, 0.5 * cuboidSize);

    // Voxel indices of entry and exit
    ivec3 startID = ivec3(clamp((start + 0.5 * cuboidSize) / cellSize, vec3(0), res - 1.0));
    ivec3 stopID = ivec3(clamp((stop + 0.5 * cuboidSize) / cellSize, vec3(0), res - 1.0));

    // Step direction and the distance along the ray to cross one voxel per axis
    vec3 raySign = sign(rayDir);
    vec3 tDelta = abs(cellSize / rayDir);

    // Next voxel boundary and the ray parameter at which it is hit
    vec3 nextVoxelBoundary = (vec3(startID) + step(0.0, rayDir)) * cellSize - 0.5 * cuboidSize;
    vec3 tMax = (nextVoxelBoundary - pos) / rayDir;

    // 3D DDA traversal
    ivec3 voxelID = startID;
    bvec3 move = bvec3(false);

    vec3 background = vec3(0.088, 0.084, 0.084);
    vec3 smokeColor = vec3(0.0);
    vec3 velocityColor = vec3(0.0);
    vec3 pressureColor = vec3(0.0);
    float transmittance = 1.0;

    for (int i = 0; i < ddaDepth; i++) {
        float alpha, m, u, v, w, p;
        if (interpolate != 0u) {
            vec3 voxelCenter = vec3(voxelID) * gridSpacing;
            m = sampleField(voxelCenter.x, voxelCenter.y, voxelCenter.z, M_FIELD);
            u = sampleField(voxelCenter.x, voxelCenter.y, voxelCenter.z, U_FIELD);
            v = sampleField(voxelCenter.x, voxelCenter.y, voxelCenter.z, V_FIELD);
            w = sampleField(voxelCenter.x, voxelCenter.y, voxelCenter.z, W_FIELD);
            p = sampleField(voxelCenter.x, voxelCenter.y, voxelCenter.z, P_FIELD);
        } else {
            m = loadField(voxelID.x, voxelID.y, voxelID.z, M_FIELD);
            u = loadField(voxelID.x, voxelID.y, voxelID.z, U_FIELD);
            v = loadField(voxelID.x, voxelID.y, voxelID.z, V_FIELD);
            w = loadField(voxelID.x, voxelID.y, voxelID.z, W_FIELD);
            p = loadField(voxelID.x, voxelID.y, voxelID.z, P_FIELD);
        }
        alpha = cellThickness * (1.0 - m);

        smokeColor += alpha;
        velocityColor += alpha * vec3(u, v, w);
        pressureColor += (1.0 - m) * p;

        // Obstacle: Blinn-Phong shaded
        float s = loadField(voxelID.x, voxelID.y, voxelID.z, S_FIELD);
        if (s < 1.0) {
            vec3 normal = normalize(-sign(tMax) * vec3(move));
            vec3 ambientColor = vec3(0.24725, 0.2245, 0.0645);
            vec3 diffuseColor = vec3(0.34615, 0.3143, 0.0903);
            vec3 specularColor = vec3(0.797357, 0.723991, 0.208006);
            float shininess = 83.2;

            vec3 viewDir = rayDir;
            vec3 halfVector = normalize(lightDir + viewDir);

            vec3 ambient = ambientColor;
            vec3 diffuse = max(dot(lightDir, normal), 0.0) * diffuseColor;
            vec3 specular = pow(max(dot(normal, halfVector), 0.0), shininess) * specularColor;

            vec3 obstacleColor = ambient + diffuse + specular;
            smokeColor += transmittance * obstacleColor;
            velocityColor += transmittance * obstacleColor;
            pressureColor += transmittance * obstacleColor;
            break;
        }

        // Reached the exit voxel
        if (voxelID == stopID) {
            smokeColor += transmittance * background;
            velocityColor += transmittance * background;
            pressureColor += transmittance * background;
            break;
        }

        transmittance *= (1.0 - alpha);

        // DDA step
        bvec3 mask = lessThan(tMax.xyz, tMax.yzx);
        move.x = mask.x && !mask.z;
        move.y = mask.y && !mask.x;
        move.z = !(move.x || move.y);
        voxelID += ivec3(vec3(move) * raySign);
        tMax += vec3(move) * tDelta;
    }

    vec3 color = smokeColor;
    if (showVelocityField != 0u) color = abs(velocityColor);
    if (showPressureField != 0u) color = pressureColor;
    fragColor = vec4(color, 1.0);
}
