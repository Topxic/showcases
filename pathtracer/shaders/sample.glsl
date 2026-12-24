#include "random.glsl"

#define PI 3.14159

// Uniform point in the unit disk. The radius has to be the square root of a uniform number:
// a ring's area grows with its radius, so using the uniform number directly piles the samples
// up in the centre of the disk and the aperture stops behaving like an aperture.
vec2 sampleDisk(uint seed) {
    float r = sqrt(toFloat(seed));
    float phi = 2.0 * PI * toFloat(hash(seed, 0x85ebca6bu));
    return r * vec2(cos(phi), sin(phi));
}

// Uniform point inside cell idx of an n x n grid over [0,1)^2. The offset within the cell has to
// stay inside it: scaling the random number by n first lets a sample land up to n cells away, so
// the strata overlap, the jitter spreads about n times too wide and it is no longer centred on
// the cell. Drawing x and y with the same salt would also pin them to the diagonal.
vec2 sampleStratified(vec2 idx, int n, uint seed) {
    float x = toFloat(hash(seed, 0x68bc21ebu));
    float y = toFloat(hash(seed, 0x02e5be93u));
    return (idx + vec2(x, y)) / float(n);
}

// Orthonormal basis around n (Duff et al., "Building an Orthonormal Basis, Revisited"). The
// branch on the sign of n.z is what keeps it from degenerating; picking a fixed up vector and
// crossing with it instead leaves a basis whose first axis is *not* perpendicular to n, so a
// direction built in it can tilt below the surface.
void orthonormalBasis(vec3 n, out vec3 t, out vec3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = vec3(c, s + n.y * n.y * a, -n.y);
}

// Cosine-weighted direction over the hemisphere around n: p(w) = cos(theta) / PI, which is
// exactly the density the Lambertian brdf wants. Sampling uniformly in the angle theta instead
// gives p(w) = 1 / (PI^2 sin(theta)): that piles samples up around the pole and does not match
// the cosine pdf the weight divides by, so the diffuse estimator converges to the wrong image.
vec3 sampleCosineHemisphere(vec3 n, uint seed) {
    float r1 = toFloat(seed);
    float r2 = toFloat(hash(seed, 0x9e3779b9u));
    float r = sqrt(r1);
    float phi = 2.0 * PI * r2;
    vec3 t, b;
    orthonormalBasis(n, t, b);
    // sqrt(1 - r1) = cos(theta); the basis is orthonormal, so this direction is always in the
    // hemisphere and dot(result, n) is never clamped to zero.
    return normalize(r * cos(phi) * t + sqrt(max(0.0, 1.0 - r1)) * n + r * sin(phi) * b);
}

// roughness 1 is Lambertian and exactly cosine-weighted. Below that the lobe is pulled towards
// the normal, which keeps the weight bounded but is still centred on the normal rather than on
// the mirror direction: glossy and mirror materials stay an approximation until the lobe is
// rebuilt around reflect(inDir, n).
vec3 sampleHemisphere(vec3 dir, float roughness, uint seed) {
    vec3 d = sampleCosineHemisphere(dir, seed);
    if (roughness >= 1.0) {
        return d;
    }
    return normalize(mix(dir, d, roughness));
}

// Below this the lobe of sampleHemisphere() is so narrow that it counts as a mirror: a direction
// chosen any other way never falls into it.
#define MIN_LOBE_ROUGHNESS 1.0e-3

// Density of sampleHemisphere() per solid angle, for a roughness of at least MIN_LOBE_ROUGHNESS.
// Before the normalize() its samples lie on the upper half of a sphere with radius r = roughness
// around (1 - r) * n. t is where the ray along dir leaves that sphere; the cosine density there is
// converted to the solid angle seen from the origin. For r = 1 this is cos(theta) / PI.
float hemispherePdf(vec3 n, float roughness, vec3 dir) {
    float r = min(roughness, 1.0);
    float c = dot(n, dir);
    vec3 s = (1.0 - r) * cross(n, dir);
    float root2 = r * r - dot(s, s);
    if (c <= 0.0 || root2 <= 0.0) {
        return 0.0;
    }
    float root = sqrt(root2);
    float t = (1.0 - r) * c + root;
    float cosine = (t * c - (1.0 - r)) / r;
    return max(cosine, 0.0) * t * t / (PI * r * root);
}
