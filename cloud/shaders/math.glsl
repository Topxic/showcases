#ifndef MATH_GLSL
#define MATH_GLSL

#define PI 3.14159

float rnd(vec2 st) {
    return fract(sin(dot(st.xy, vec2(12.9898, 78.233))) * 43758.5453123);
}

// Returns a far-away point when the ray is parallel to the plane. The old code returned NaN and
// relied on every comparison with it being false.
vec3 intersectLinePlane(vec3 origin, vec3 dir, vec3 planePoint, vec3 planeNormal) {
    float denom = dot(dir, planeNormal);
    if (abs(denom) < 1e-6) return vec3(1e9);

    float t = dot(planePoint - origin, planeNormal) / denom;
    return origin + t * dir;
}

float sdSphere(vec3 p, float r) {
    return length(p) - r;
}

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

#endif // MATH_GLSL
