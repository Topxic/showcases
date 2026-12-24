// The path tracer: scene, materials, ray march and camera. Shared by pathtracer.comp and, where
// there are no compute shaders, webgl/pathtracer.frag. Include common.glsl first.
#include "sample.glsl"

struct RayHit {
    bool valid; // true if ray hit an object
    float d; // distance to nearest object
    vec3 p; // world position of hit
    vec3 n; // Hit normal
    int objIdx; // Index of the hit object in SceneObjects
    float t; // distance the ray travelled to the hit, for the offset of the next ray
};

struct Material {
    vec3 color;
    float roughness;
    float ior; // index of refraction
    vec3 emission;
};

// Radiance of the surrounding environment: a ray that leaves the scene without hitting
// anything ends on it, which lights every surface a little from all directions.
#define ENV_EMITTANCE vec3(ambientIntensity)
#define EPS 1.0e-4
#define INVALID_RAYHIT RayHit(false, maximalRayMarchingDistance, vec3(0), vec3(0), -1, maximalRayMarchingDistance)

#define DIRECTIONAL_LIGHT_DIR vec3(0, -1, 0)
#define DIRECTIONAL_LIGHT_COLOR vec3(1, 1, 1)

// Bounces that always run before Russian roulette may end a path. The early bounces carry most
// of the image, so killing them to save time trades away more than it buys.
#define RR_MIN_BOUNCES 3

float fresnelSchlick(float cosTheta, float ior) {
    float r0 = (1 - ior) / (1 + ior);
    r0 = r0 * r0;
    return r0 + (1 - r0) * pow(1 - cosTheta, 5);
}

float sphereSDF(vec3 p, float radius) {
    return length(p) - radius;
}

float cubeSDF(vec3 p, vec3 size) {
    vec3 d = abs(p) - size;
    return length(max(d, 0.0)) + min(max(d.x, max(d.y, d.z)), 0.0);
}

float roundedCubeSDF(vec3 p, vec3 size, float r) {
    return cubeSDF(p, size - r) - r;
}

float planeSDF(vec3 p, vec3 n) {
    return abs(dot(p, n));
}

// Scene objects with their materials, uploaded by the application each frame (edited in the
// scene list, moved/rotated/scaled by the gizmo). Each primitive is evaluated in its local frame
// at invModel * p. Under non-uniform scale the local distance is not a world distance;
// multiplying by the smallest axis scale (distScale) keeps it a lower bound, so ray marching
// stays safe.
#define SDF_PLANE 0   // local XZ plane through the origin
#define SDF_CUBE 1    // half extents params.xyz, corner radius params.w
#define SDF_SPHERE 2  // radius params.x

struct SdfObject {
    mat4 invModel;
    vec4 params;
    vec4 colorRoughness; // rgb color, a roughness (0 = mirror)
    vec4 emissionIor;    // rgb emitted radiance, a index of refraction (0 = opaque)
    int type;
    uint checker;        // darken every other unit square
    float distScale;
    float pad;
};

#ifdef PT_TEXTURES
layout(std140, set = 0, binding = 3) uniform SceneObjects {
    SdfObject objects[MAX_OBJECTS];
};
#else
layout(std430, set = 0, binding = 3) readonly buffer SceneObjects {
    SdfObject objects[];
};
#endif

float objectSDF(SdfObject o, vec3 p) {
    vec3 q = (o.invModel * vec4(p, 1.0)).xyz;
    float d;
    if (o.type == SDF_PLANE) {
        d = planeSDF(q, vec3(0, 1, 0));
    } else if (o.type == SDF_CUBE) {
        d = roundedCubeSDF(q, o.params.xyz, o.params.w);
    } else {
        d = sphereSDF(q, o.params.x);
    }
    return d * o.distScale;
}

RayHit map(vec3 p) {
    RayHit hit = INVALID_RAYHIT;
    for (int i = 0; i < objectCount; i++) {
        float dist = objectSDF(objects[i], p);
        if (dist < hit.d) {
            hit.d = dist;
            hit.objIdx = i;
        }
    }
    return hit;
}

Material getMaterial(int objIdx) {
    SdfObject o = objects[objIdx];
    return Material(o.colorRoughness.rgb, o.colorRoughness.a, o.emissionIor.a, o.emissionIor.rgb);
}

// How close to a surface counts as a hit. A ray that grazes a surface - looking along the
// ground plane towards the horizon - closes the remaining gap by only a tiny fraction per step
// and runs out of steps while still above it, which reports a miss and leaves a dark band at
// the camera's height. Accepting the hit once the surface is within the ray's pixel cone ends
// those rays at the right place instead: the error stays below what the pixel can show. The ndc
// span of -1..1 covers imageResolution.y pixels, so half a pixel is 1 / imageResolution.y.
float hitEpsilon(float travelledDistance) {
    return max(EPS, travelledDistance / imageResolution.y);
}

// Gradient of the hit object's own distance field. Differencing map() instead evaluates every
// object in the scene for each tap, six scene walks for one normal, when the object the ray hit
// is the only one whose field matters there. The four taps of a tetrahedron carry as much
// information as six axis-aligned ones, and the step scales with the distance travelled: a fixed
// 1e-4 offset far from the camera is lost in the float precision of the distances being
// subtracted, which turns distant normals - and everything shaded from them - into noise.
vec3 getNormal(vec3 p, int objIdx, float travelledDistance) {
    SdfObject o = objects[objIdx];
    float h = hitEpsilon(travelledDistance);
    const vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * objectSDF(o, p + k.xyy * h) +
                     k.yyx * objectSDF(o, p + k.yyx * h) +
                     k.yxy * objectSDF(o, p + k.yxy * h) +
                     k.xxx * objectSDF(o, p + k.xxx * h));
}

RayHit rayMarching(vec3 rayOrigin, vec3 rayDirection, bool isInside) {
    float travelledDistance = 0;
    for (int i = 0; i < maximalRayMarchingSteps; i++) {
        vec3 currentPos = rayOrigin + rayDirection * travelledDistance;
        RayHit hit = map(currentPos);

        if (isInside) {
            hit.d *= -1.0;
        }
        if (hit.d < hitEpsilon(travelledDistance)) {
            hit.valid = true;
            hit.p = currentPos;
            hit.n = getNormal(currentPos, hit.objIdx, travelledDistance);
            hit.t = travelledDistance;
            return hit;
        }
        travelledDistance += abs(hit.d);

        if (travelledDistance > maximalRayMarchingDistance) {
          // No intersection within the maximum distance
          break;
        }
    }
    // No intersection, return invalid hit
    return INVALID_RAYHIT;
}

// Surface albedo at the hit, including the checkerboard of the ground plane.
vec3 albedo(RayHit hit, Material mat) {
    vec3 color = mat.color;
    if (objects[hit.objIdx].checker != 0u) {
        bool even = (int(floor(hit.p.x)) + int(floor(hit.p.z))) % 2 == 0;
        if (even) {
            color *= 0.2;
        }
    }
    return color;
}

struct BRDFSample {
    vec3 outDir;
    vec3 color; // brdf * cos(theta) / pdf: the factor this bounce puts on the path throughput
};

BRDFSample sampleBRDF(RayHit hit, vec3 inDir, uint seed, inout bool isInside) {
    Material mat = getMaterial(hit.objIdx);
    vec3 normal = isInside ? -hit.n : hit.n;

    if (mat.ior > 0.0) {
        float eta  = isInside ? mat.ior : 1.0 / mat.ior;
        float cosI = dot(-inDir, normal);
        vec3 refrDir = refract(inDir, normal, eta);
        bool tir = dot(refrDir, refrDir) == 0.0;

        float cosF = (eta > 1.0) ? -dot(refrDir, normal) : cosI;
        float F = tir ? 1.0 : fresnelSchlick(cosF, mat.ior);

        vec3 outDir;
        if (toFloat(hash(1u, seed)) < F) {
            outDir = reflect(inDir, normal);
        } else {
            outDir = refrDir;
            isInside = !isInside;
        }
        return BRDFSample(outDir, mat.color);
    }

    // Cosine-weighted sampling of the Lambertian lobe: the brdf color/PI, the cosine and the pdf
    // cos(theta)/PI cancel to the albedo exactly. Computing the three separately and dividing
    // only invites a 0/0 for a sample that lands at a grazing angle, and a NaN that reaches the
    // accumulation buffer stays in that pixel for the rest of the render.
    vec3 outDir = sampleHemisphere(normal, mat.roughness, seed);
    return BRDFSample(outDir, albedo(hit, mat));
}

// Lights that surfaces can aim at. A plane is infinite, its light is only found by chance.
bool isLight(SdfObject o) {
    return o.type != SDF_PLANE && max(o.emissionIor.r, max(o.emissionIor.g, o.emissionIor.b)) > 0.0;
}

int countLights() {
    int lights = 0;
    for (int i = 0; i < objectCount; i++) {
        if (isLight(objects[i])) lights++;
    }
    return lights;
}

// Area of the cube's faces that are visible from a point, both in its local frame: per axis one of
// the two opposite faces, or none if the point lies between them. The far faces must not be drawn:
// a direction to one of them enters through a near one, which would then come up more often than
// lightPdf() says.
vec3 visibleFaces(SdfObject o, vec3 from) {
    return 4.0 * o.params.yzx * o.params.zxy * vec3(greaterThan(abs(from), o.params.xyz));
}

// Direction from origin to a random point on the visible part of the light. A cube is sampled without
// its rounding, so a few of the directions pass by its corners.
vec3 sampleLight(SdfObject o, vec3 origin, uint seed) {
    vec3 from = (o.invModel * vec4(origin, 1.0)).xyz;
    vec3 u = vec3(toFloat(hash(seed, 1u)), toFloat(hash(seed, 2u)), toFloat(hash(seed, 3u)));
    vec3 point;
    if (o.type == SDF_CUBE) {
        vec3 h = o.params.xyz;
        vec3 faces = visibleFaces(o, from);
        float pick = u.z * (faces.x + faces.y + faces.z);
        vec3 axis = pick < faces.x ? vec3(1, 0, 0) : pick < faces.x + faces.y ? vec3(0, 1, 0) : vec3(0, 0, 1);
        float side = dot(axis, from) < 0.0 ? -1.0 : 1.0;
        vec2 uv = u.xy * 2.0 - 1.0;
        point = h * (axis.x > 0.0 ? vec3(side, uv) : axis.y > 0.0 ? vec3(uv.x, side, uv.y) : vec3(uv, side));
    } else {
        // The visible part is a cap, on which the height above its base is uniform.
        float z = mix(min(o.params.x / length(from), 1.0), 1.0, u.x);
        float phi = 2.0 * PI * u.y;
        vec3 up = normalize(from);
        vec3 a, b;
        orthonormalBasis(up, a, b);
        point = o.params.x * (sqrt(1.0 - z * z) * (cos(phi) * a + sin(phi) * b) + z * up);
    }
    // To world space: the rows of the inverse model matrix give the model matrix, up to the
    // determinant, of which only the sign matters for a direction.
    mat3 rows = transpose(mat3(o.invModel));
    mat3 model = mat3(cross(rows[1], rows[2]), cross(rows[2], rows[0]), cross(rows[0], rows[1]));
    return normalize(model * (point - from)) * sign(dot(rows[0], model[0]));
}

// Density of sampleLight() per solid angle in the direction dir, 0 if it cannot return dir. It
// follows the ray to the surface that is sampled and converts the density per area found there:
// distance^2 / (cosine * area). In the light's local frame the distance along the ray stays the
// same, and the scale of the area and of the normal leave only the determinant.
float lightPdf(SdfObject o, vec3 origin, vec3 dir) {
    vec3 from = (o.invModel * vec4(origin, 1.0)).xyz;
    vec3 d = mat3(o.invModel) * dir;
    float t, cosine, area;
    if (o.type == SDF_CUBE) {
        // The ray enters through the last of the near faces that it crosses.
        vec3 h = o.params.xyz;
        vec3 gap = abs(from) - h;
        vec3 speed = vec3(from.x < 0.0 ? d.x : -d.x, from.y < 0.0 ? d.y : -d.y, from.z < 0.0 ? d.z : -d.z);
        vec3 ts = vec3(gap.x > 0.0 && speed.x > 0.0 ? gap.x / speed.x : 0.0,
                       gap.y > 0.0 && speed.y > 0.0 ? gap.y / speed.y : 0.0,
                       gap.z > 0.0 && speed.z > 0.0 ? gap.z / speed.z : 0.0);
        t = max(ts.x, max(ts.y, ts.z));
        vec3 axis = t == ts.x ? vec3(1, 0, 0) : t == ts.y ? vec3(0, 1, 0) : vec3(0, 0, 1);
        vec3 onFace = abs(from + t * d) * (1.0 - axis);
        if (t <= 0.0 || any(greaterThan(onFace, h))) {
            return 0.0;
        }
        cosine = dot(axis, speed);
        vec3 faces = visibleFaces(o, from);
        area = faces.x + faces.y + faces.z;
    } else {
        float r = o.params.x;
        float a = dot(d, d);
        float b = dot(from, d);
        float c = dot(from, from) - r * r;
        float root2 = b * b - a * c;
        if (c <= 0.0 || b >= 0.0 || root2 <= 0.0) {
            return 0.0;
        }
        t = (-b - sqrt(root2)) / a;
        cosine = sqrt(root2) / r;
        area = 2.0 * PI * r * r * (1.0 - r / length(from));
    }
    return t * t * abs(determinant(mat3(o.invModel))) / max(cosine * area, 1.0e-12);
}

// Multiple importance sampling. Light reaches an opaque surface in two ways: a shadow ray aimed at
// a light, and the bounce, which may hit one by chance. Aiming is far better for a small light, the
// bounce for a glossy surface or a light close by. Both are used, each weighted with the power
// heuristic p^2 / (p^2 + q^2), where p is its own density for the direction and q the other one's.
// The two weights add up to 1, so no light counts twice.

// Shadow rays that would bring less than this much light are drawn by lot: a ray that brings a tenth
// of it is sent once in ten times and counts ten times. Rays that graze a light or a surface take
// the most steps and bring the least, so this saves most of the cost for hardly any noise.
#define FULL_SHADOW_RAY 0.1

// The shadow ray's part, for a path with the given throughput. The lobe's value is its density (see
// sampleBRDF), so value / p * weight shortens to ratio / (1 + ratio^2): at most 1/2, it cannot
// cause fireflies. A refractive object in between casts a shadow; only the bounces carry light
// through it.
vec3 directLight(vec3 throughput, vec3 origin, vec3 normal, float roughness, int lights, uint seed) {
    int skip = min(int(toFloat(hash(seed, 0u)) * float(lights)), lights - 1);
    int light = 0;
    for (int i = 0; i < objectCount; i++) {
        if (isLight(objects[i]) && skip-- == 0) {
            light = i;
            break;
        }
    }
    vec3 direction = sampleLight(objects[light], origin, seed);
    float bouncePdf = hemispherePdf(normal, roughness, direction);
    if (bouncePdf <= 0.0) {
        return vec3(0.0);
    }
    float pdf = lightPdf(objects[light], origin, direction) / float(lights);
    if (pdf <= 0.0) {
        return vec3(0.0);
    }
    float ratio = bouncePdf / pdf;
    vec3 radiance = throughput * objects[light].emissionIor.rgb * (ratio / (1.0 + ratio * ratio));
    float keep = min(max(radiance.r, max(radiance.g, radiance.b)) / FULL_SHADOW_RAY, 1.0);
    if (toFloat(hash(seed, 4u)) >= keep) {
        return vec3(0.0);
    }
    RayHit hit = rayMarching(origin, direction, false);
    if (!hit.valid || hit.objIdx != light) {
        return vec3(0.0);
    }
    return radiance / keep;
}

// The bounce's part: the weight of the light that a bounce with the density bouncePdf has hit.
float bounceWeight(int objIdx, vec3 origin, vec3 dir, float bouncePdf, int lights) {
    if (!isLight(objects[objIdx])) {
        return 1.0;
    }
    float ratio = lightPdf(objects[objIdx], origin, dir) / (float(lights) * bouncePdf);
    return 1.0 / (1.0 + ratio * ratio);
}

// Bounces of a preview path.
#define PREVIEW_BOUNCES 5

vec3 getColor(vec3 rayOrigin, vec3 rayDirection, uint seed)
{
    uint numHits = 0;
    bool isInside = false;
    vec3 radiance = vec3(0.0);
    vec3 throughput = vec3(1.0);
    BRDFSample brdf;
    int bounces = tracePreview != 0u ? min(maxBounces, PREVIEW_BOUNCES) : maxBounces;
    int lights = countLights();
    float bouncePdf = 0.0; // of rayDirection, if the last surface has also sent a shadow ray; else 0

    while (numHits < bounces && length(throughput) > EPS) {

        RayHit hit = rayMarching(rayOrigin, rayDirection, isInside);
        if (!hit.valid) {
            radiance += throughput * ENV_EMITTANCE;
            break;
        }

        Material mat = getMaterial(hit.objIdx);
        float weight = bouncePdf > 0.0 ? bounceWeight(hit.objIdx, rayOrigin, rayDirection, bouncePdf, lights) : 1.0;
        radiance += throughput * mat.emission * weight;

        brdf = sampleBRDF(hit, rayDirection, hash(numHits, seed), isInside);
        throughput *= brdf.color;
        rayDirection = brdf.outDir;
        // The hit is accepted up to hitEpsilon() in front of the surface, so the next ray has to
        // start at least that far on the other side of it: with a fixed offset a ray that enters
        // glass at a grazing angle - where the march stops furthest from the surface - restarts
        // in front of the interface it just crossed, immediately "leaves" the glass again and is
        // refracted straight back out. Those rays never reach what is behind the glass, which
        // shows up as dark rings on the refractive walls.
        rayOrigin = hit.p + 2.0 * hitEpsilon(hit.t) * (isInside ? -hit.n : hit.n);
        numHits += 1;

        // Glass and mirrors have only one direction to go, so there is nothing to aim. After the
        // last bounce no ray could hit a light, and a shadow ray would add light that maxBounces
        // leaves out.
        bouncePdf = 0.0;
        if (lights > 0 && numHits < bounces && !isInside && mat.ior <= 0.0 && mat.roughness >= MIN_LOBE_ROUGHNESS) {
            radiance += directLight(throughput, rayOrigin, hit.n, mat.roughness, lights, hash(numHits, seed, 0x6c69u));
            bouncePdf = hemispherePdf(hit.n, mat.roughness, rayDirection);
        }

        // Russian roulette: end the path with probability 1 - p and scale the survivors by 1 / p,
        // which leaves the expected radiance unchanged while spending the march steps on the
        // paths that can still contribute. p is the throughput itself, so a path that has dimmed
        // is a path that ends. A dark scene gains most; surfaces at albedo 1 hold the throughput
        // at 1, p stays 1 and there is nothing here to cut.
        if (numHits >= RR_MIN_BOUNCES) {
            float p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 1.0);
            if (toFloat(hash(numHits, seed, 0x52524fu)) > p) {
                break;
            }
            throughput /= p;
        }
    }

    return radiance;
}

// The dispatch covers one tile of the image, so the frame picks which tile it samples. It
// steps through them in scanline order: every pixel then gets exactly one sample per full
// cycle, and the 16x16 invocations of a workgroup stay on a contiguous block of pixels, so
// their rays start out coherent. Drawing the tile per invocation instead scatters a single
// workgroup over the whole image and makes the per pixel sample count binomial rather than
// equal - neighbouring pixels end up hundreds of samples apart, which reads as blotchy noise
// that never evens out however long the render runs.
// Returns the tile's first pixel; cycle counts the full passes over the image so far.
ivec2 currentTile(out uint cycle) {
    int tileSize = 1 << tileSizeExponent;
    ivec2 numTiles = max((ivec2(imageResolution) + (tileSize - 1)) / tileSize, ivec2(1));
    uint tileCount = uint(numTiles.x * numTiles.y);
    uint tile = frameCounter % tileCount;
    cycle = frameCounter / tileCount;
    return ivec2(int(tile) % numTiles.x, int(tile) / numTiles.x) * tileSize;
}

// Radiance of one path through a pixel, given by its position in the image.
vec3 tracePixel(vec2 position, uint cycle, uint seed) {
    uint seedFocal = hash(seed, 1u);
    uint seedAA = hash(seed, 2u);
    uint seedPath = hash(seed, 3u);

    vec2 tc = position / imageResolution;
    vec2 ndc = tc * 2 - 1;
    ndc.x *= imageResolution.x / imageResolution.y;
    vec3 worldUp = vec3(0, -1, 0);
    vec3 cameraRight = normalize(cross(worldUp, cameraDirection));
    vec3 cameraUp = normalize(cross(cameraDirection, cameraRight));

    vec3 rayOrigin = cameraPosition;
    vec3 rayDirection = cameraDirection;

    if (withFocalDepth != 0u) { // Activate focal depth effect
        // Where the camera's centre ray hits, from the application: that march does not depend
        // on the invocation, so doing it here repeated the very same work in every one of them.
        float depth = (automatic != 0u && autoFocalDepth > 0.0) ? autoFocalDepth : focalDepth;
        vec3 focalPoint = cameraPosition + cameraDirection * depth;

        // Shift the camera position over the aperture disk. The radius is in pixels, so it scales
        // with imageResolution.y the way the ndc span below does; dividing by the resolution
        // vector stretches the disk into an ellipse and squashes the bokeh with it.
        vec2 rnd = sampleDisk(seedFocal) * (aperture / imageResolution.y);
        rayOrigin = cameraPosition + rnd.x * cameraRight + rnd.y * cameraUp;
        rayDirection = normalize(focalPoint - rayOrigin);
    } 

    if (withAntiAliasing != 0u) // Activate anti aliasing
    {
        // One stratum of a 3x3 grid over the pixel per sample, stepped by the cycle rather than
        // by the frame: a pixel is only sampled once per cycle, and frameCounter % 9 walks all
        // nine strata only when the tile count happens to be coprime with 9 - at 12 tiles it
        // would visit three of them and never the other six.
        uint idx = cycle % 9u;
        vec2 antiAliasingIdx = vec2(idx % 3u, idx / 3u);
        vec2 rand = sampleStratified(antiAliasingIdx, 3, seedAA) * 2 - 1;
        // Both axes in pixels: one pixel spans 2 / imageResolution.y of the ndc box in x as well
        // as y, because ndc.x was widened by the aspect ratio. Dividing x by imageResolution.x
        // jitters it by only half that at 16:9 and leaves vertical edges the more aliased ones.
        ndc += rand / imageResolution.y;
    }

    // accumulate color and average with previous frames
    rayDirection = normalize(rayDirection + ndc.x * cameraRight + ndc.y * cameraUp);
    vec3 color = getColor(rayOrigin, rayDirection, seedPath);

    // One path that reaches the light through an improbable chain of bounces comes back orders of
    // magnitude above the pixel's mean and stays visible as a white dot for thousands of samples,
    // because the mean falls as 1/n while that one outlier does not. Bounding a single sample
    // costs a little energy in the brightest highlights and takes the dots out. 0 turns it off.
    if (fireflyClamp > 0.0) {
        color = min(color, vec3(fireflyClamp));
    }
    return color;
}

// Radiance of one path through pixel id.
vec3 samplePixel(ivec2 id, uint cycle) {
    // Seeded from the pixel the invocation actually samples, so its uses stay decorrelated from
    // each other and from the neighbouring pixels.
    return tracePixel(vec2(id), cycle, hash(frameCounter, uint(id.x), uint(id.y)));
}

// Radiance of one path through a random point of preview pixel id.
vec3 samplePreview(ivec2 id) {
    uint seed = hash(previewSeed, uint(id.x), uint(id.y));
    vec2 offset = vec2(toFloat(hash(seed, 4u)), toFloat(hash(seed, 5u)));
    return tracePixel((vec2(id) + offset) / previewResolution * imageResolution, 0u, seed);
}

// Running mean: the new sample's weight is 1 / (n + 1) for the n already accumulated, so on
// an empty pixel (w = 0, rgb = 0) this assigns the sample itself. Dividing by pixel.w instead
// weights it 1 / n, which drops the first sample out of the average entirely.
vec4 accumulate(vec4 pixel, vec3 color) {
    return vec4(pixel.rgb + (color - pixel.rgb) / (pixel.w + 1.0), pixel.w + 1.0);
}
