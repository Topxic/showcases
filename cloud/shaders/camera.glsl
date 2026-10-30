#ifndef CAMERA_GLSL
#define CAMERA_GLSL

// Needs cameraEye/Center/Up, cameraFovDeg and aspect (FrameBlock in cloud.glsl).
vec3 spawnRay(vec2 tc) {
    vec2 uv = tc * 2.0 - 1.0; // [0, 1] -> [-1, 1]
    uv.x *= aspect;
    vec3 forward = normalize(cameraCenter - cameraEye);
    vec3 left = normalize(cross(forward, cameraUp));
    vec3 up = -cross(left, forward); // the scene uses a left-handed camera basis
    float halfTan = tan(radians(cameraFovDeg) * 0.5);
    return normalize(forward + uv.x * halfTan * left + uv.y * halfTan * up);
}

#endif // CAMERA_GLSL
