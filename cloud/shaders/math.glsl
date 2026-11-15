#ifndef MATH_GLSL
#define MATH_GLSL

#define PI 3.14159

vec3 intersectLinePlane(vec3 origin, vec3 dir, vec3 planePoint, vec3 planeNormal) {
    float denom = dot(dir, planeNormal);
    if (abs(denom) < 1e-6) return vec3(1e9);

    float t = dot(planePoint - origin, planeNormal) / denom;
    return origin + t * dir;
}

mat2 rotate2D(float theta) {
    float c = cos(theta);
    float s = sin(theta);
    return mat2(vec2(c, -s),
                vec2(s, c));
}

// SDF functions
// https://iquilezles.org/articles/distfunctions/

float sdSphere(vec3 p, float r) {
    return length(p) - r;
}

float sdBox(vec3 p, vec3 b) {
    vec3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdEllipsoid(vec3 p, vec3 r)
{
    float k0 = length(p/r);
    float k1 = length(p/(r*r));
    return k0*(k0-1.0)/k1;
}

float smin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

#endif // MATH_GLSL
