// A Gaussian seen by the camera: an ellipse in the picture (Kerbl et al. 2023, section 4).

mat3 rotationMatrix(vec4 q) {
    vec3 a = 2.0 * q.xyz * q.xyz;
    vec3 b = 2.0 * vec3(q.x * q.y, q.x * q.z, q.y * q.z);
    vec3 c = 2.0 * q.w * q.xyz;
    return mat3(1.0 - a.y - a.z, b.x + c.z, b.y - c.y,
                b.x - c.z, 1.0 - a.x - a.z, b.z + c.x,
                b.y + c.y, b.z - c.x, 1.0 - a.x - a.y);
}

vec3 toCamera(vec3 p) {
    return vec3(dot(step_.right.xyz, p) + step_.right.w, dot(step_.down.xyz, p) + step_.down.w,
                dot(step_.forward.xyz, p) + step_.forward.w);
}

/// How far the picture moves to the right (0) and down (1), in pixels, for a small step in the world.
vec3 slopeOf(vec3 q, int axis) {
    vec3 row = axis == 0 ? step_.right.xyz : step_.down.xyz;
    return step_.lens[axis] / q.z * (row - q[axis] / q.z * step_.forward.xyz);
}

/// The lower triangle of the root of the covariance (a b; b c), inverted.
vec3 whitening(float a, float b, float c) {
    float l = sqrt(a), k = b / l, m = sqrt(max(c - k * k, 1e-6));
    return vec3(1.0 / l, -k / (l * m), 1.0 / m);
}
const float kLowPass = 0.3; // in square pixels, as in ../project.glsl

/// The spherical harmonics of a direction, without the constant one.
void harmonics(vec3 d, out float b[15]) {
    b[0] = -0.48860251 * d.y;
    b[1] = 0.48860251 * d.z;
    b[2] = -0.48860251 * d.x;
    b[3] = 1.09254843 * d.x * d.y;
    b[4] = -1.09254843 * d.y * d.z;
    b[5] = 0.31539157 * (3.0 * d.z * d.z - 1.0);
    b[6] = -1.09254843 * d.x * d.z;
    b[7] = 0.54627422 * (d.x * d.x - d.y * d.y);
    b[8] = -0.59004359 * d.y * (3.0 * d.x * d.x - d.y * d.y);
    b[9] = 2.89061144 * d.x * d.y * d.z;
    b[10] = -0.45704580 * d.y * (5.0 * d.z * d.z - 1.0);
    b[11] = 0.37317633 * d.z * (5.0 * d.z * d.z - 3.0);
    b[12] = -0.45704580 * d.x * (5.0 * d.z * d.z - 1.0);
    b[13] = 1.44530572 * d.z * (d.x * d.x - d.y * d.y);
    b[14] = -0.59004359 * d.x * (d.x * d.x - 3.0 * d.y * d.y);
}
const float kConstant = 0.28209479;

vec3 eye() {
    return -(step_.right.w * step_.right.xyz + step_.down.w * step_.down.xyz + step_.forward.w * step_.forward.xyz);
}
