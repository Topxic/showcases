// The sky of the cloud demo without a window: the clouds it consists of and the volume they are baked into.
#include "Sky.h"

#include <cstdio>
#include <set>

using namespace sky;

namespace {
int failures = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

float distanceTo(const std::vector<Cloud>& clouds, glm::vec3 p) {
    float d = kPeriod;
    for (const Cloud& c : clouds) d = std::min(d, distanceTo(c, p));
    return d;
}

void mix() {
    const auto clouds = makeClouds({});
    CHECK(int(clouds.size()) == Settings{}.count);
    std::set<Kind> kinds;
    float thinnest = 1e9f, thickest = 0;
    for (const Cloud& c : clouds) {
        kinds.insert(c.kind);
        thinnest = std::min(thinnest, c.thickness);
        thickest = std::max(thickest, c.thickness);
    }
    CHECK(kinds.size() == 4);
    CHECK(thickest > 4 * thinnest);

    Settings even;
    even.variation = 0;
    for (const Cloud& c : makeClouds(even)) CHECK(c.thickness == 1);
}

void arrangement() {
    const auto a = makeClouds({5}), b = makeClouds({5}), other = makeClouds({6});
    CHECK(a[3].position == b[3].position);
    CHECK(a[3].position != other[3].position);
    // The same on every compiler, so the first view on the web is the one chosen here.
    CHECK(std::abs(a[33].position.x - 21.3168f) < 1e-3f && std::abs(a[33].thickness - 0.7842f) < 1e-3f);
    // One more cloud leaves the others where they are.
    const auto more = makeClouds({5, Settings{}.count + 1});
    for (size_t i = 0; i < a.size(); ++i) CHECK(a[i].position == more[i].position);
}

void staysInItsLayer() {
    for (const float size : {0.5f, 1.f, 1.4f})
        for (int seed = 1; seed <= 20; ++seed)
            for (const Cloud& c : makeClouds({seed, 40, size})) {
                CHECK(c.position.z + c.low.z >= kBottom - 1e-4f);
                CHECK(c.position.z + c.high.z <= kTop + 1e-4f);
            }
}

// The ray march goes as far as the distance says, minus the 0.22 by which noise moves the surface (BILLOW in
// quad.frag). It must not end up inside a cloud.
void distanceIsSafeToStep() {
    const auto clouds = makeClouds({5});
    detail::Random random(1);
    float deepest = 0;
    for (int i = 0; i < 200000; ++i) {
        const glm::vec3 p{random(1, kPeriod - 1), random(1, kPeriod - 1), random(kBottom, kTop)};
        const glm::vec3 direction{random(-1, 1), random(-1, 1), random(-1, 1)};
        const float d = distanceTo(clouds, p) - 0.22f;
        if (d <= 0 || d > 1 || glm::length(direction) < 0.1f) continue;
        deepest = std::min(deepest, distanceTo(clouds, p + glm::normalize(direction) * d));
    }
    std::printf("deepest step into a cloud: %.3f\n", -deepest);
    CHECK(deepest > -0.05f);
}

void volume() {
    const auto clouds = makeClouds({5});
    const auto texels = bake(clouds);
    CHECK(texels.size() == size_t(kResolution.x) * kResolution.y * kResolution.z);
    const auto at = [&](int x, int y, int z) {
        return glm::unpackHalf1x16(texels[(size_t(z) * kResolution.y + y) * kResolution.x + x].x);
    };
    int inside = 0;
    float seam = 0;
    for (int z = 0; z < kResolution.z; ++z)
        for (int y = 0; y < kResolution.y; ++y) {
            for (int x = 0; x < kResolution.x; ++x) inside += at(x, y, z) < 0;
            // Both sides of the seam belong to the same clouds: no jump at the surface of one.
            const float a = at(0, y, z), b = at(kResolution.x - 1, y, z);
            if (a < 0 || b < 0) seam = std::max(seam, std::abs(a - b));
        }
    const float share = float(inside) / float(texels.size());
    std::printf("clouds fill %.1f %% of their layer, step at the seam: %.3f\n", 100 * share, seam);
    CHECK(share > 0.02f && share < 0.3f);
    CHECK(seam < 0.25f); // a texel is 0.15 wide
}
} // namespace

int main() {
    mix();
    arrangement();
    staysInItsLayer();
    distanceIsSafeToStep();
    volume();
    if (failures == 0) std::puts("all passed");
    return failures == 0 ? 0 : 1;
}
