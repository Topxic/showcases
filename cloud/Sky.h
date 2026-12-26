#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

/// The clouds of the sky: where they are, their shapes and how thick they are. A cloud is a few
/// ellipsoids ("puffs") that melt into each other above a flat base. All of them are baked into one
/// volume of distances, so a step of the ray march costs one texture read, however many clouds there are.
/// The sky repeats horizontally, which makes it endless.
namespace sky {

constexpr float kPeriod = 24.f;                 // the sky repeats after this distance in x and y
constexpr float kBottom = -1.8f, kTop = 3.4f;   // no cloud reaches outside of these heights
constexpr glm::ivec3 kResolution{160, 160, 40}; // of the baked volume

struct Settings {
    int seed = 1;
    int count = 34;
    float size = 1.f;      // of the clouds, relative to the usual size
    float variation = 1.f; // of the thickness: 0 makes all clouds equally thick
};

enum class Kind { Heap, Puff, Bank, Veil };

struct Puff {
    glm::vec3 center, radii; // relative to the cloud
};

struct Cloud {
    Kind kind = Kind::Heap;
    glm::vec3 position{0}; // of the middle of its base
    float cosYaw = 1, sinYaw = 0;
    float thickness = 1; // multiplies the density
    float blend = 0.42f;  // width of the seam between puffs
    std::vector<Puff> puffs;
    glm::vec3 low{0}, high{0}; // bounds, relative to the cloud
};

namespace detail {

/// The same numbers on every platform, unlike the distributions of the standard library. Draw at most one
/// number per function call: compilers evaluate arguments in different orders.
class Random {
public:
    explicit Random(uint32_t seed) : engine_(seed) {}
    float operator()(float low, float high) { return low + (high - low) * float(engine_() >> 8) / 16777216.f; }

private:
    std::mt19937 engine_;
};

/// The shortest way between two places in the repeating sky; `d` is between -kPeriod and kPeriod.
inline float wrap(float d) {
    return d > 0.5f * kPeriod ? d - kPeriod : d < -0.5f * kPeriod ? d + kPeriod : d;
}

inline float smoothMin(float a, float b, float k) {
    const float h = std::max(k - std::abs(a - b), 0.f) / k;
    return std::min(a, b) - h * h * k * 0.25f;
}

inline float ellipsoid(glm::vec3 p, glm::vec3 r) {
    const float k0 = glm::length(p / r), k1 = glm::length(p / (r * r));
    return k1 < 1e-6f ? -std::min({r.x, r.y, r.z}) : k0 * (k0 - 1.f) / k1;
}

inline float box(glm::vec3 p, glm::vec3 low, glm::vec3 high) {
    return glm::length(glm::max(glm::max(low - p, p - high), glm::vec3(0)));
}

/// Puffs along the cloud's x axis: big in the middle, smaller towards the ends.
inline void addRow(Cloud& c, Random& random, int count, float length, float width, float height) {
    for (int i = 0; i < count; ++i) {
        const float along = count > 1 ? 2.f * float(i) / float(count - 1) - 1.f : 0.f;
        const float r = (1.f - 0.5f * along * along) * random(0.75f, 1.15f);
        const float radius = length / float(count) * 1.25f * r;
        c.puffs.push_back({{along * (length - radius) + random(-0.1f, 0.1f) * length,
                            random(-0.35f, 0.35f) * width, random(0.1f, 0.35f) * height * r},
                           {radius, width * r * random(0.7f, 1.f), height * r}});
    }
}

inline Cloud makeCloud(Kind kind, float size, Random& random) {
    Cloud c;
    c.kind = kind;
    float length = 0, width = 0, height = 0;
    switch (kind) {
    case Kind::Heap: { // a broad foot with towers of different heights on it
        length = random(2.1f, 3.2f), width = random(1.25f, 1.95f), height = random(0.6f, 0.9f);
        addRow(c, random, 4, length, width, height);
        const int towers = 2 + int(random(0.f, 2.99f));
        for (int i = 0; i < towers; ++i) {
            const float r = random(0.55f, 1.05f);
            c.puffs.push_back({{random(-0.55f, 0.55f) * length, random(-0.4f, 0.4f) * width, random(0.55f, 1.3f)},
                               {r, r * random(0.8f, 1.1f), r * random(0.75f, 1.05f)}});
        }
        c.thickness = random(0.9f, 1.4f);
        break;
    }
    case Kind::Puff: // small and round to oval
        height = random(0.4f, 0.7f), width = random(0.55f, 1.f), length = random(0.85f, 1.55f);
        addRow(c, random, 2 + int(random(0.f, 1.99f)), length, width, height);
        c.thickness = random(0.35f, 0.9f);
        break;
    case Kind::Bank: // long and low
        height = random(0.4f, 0.6f), width = random(1.f, 1.7f), length = random(3.9f, 5.9f);
        addRow(c, random, 6, length, width, height);
        c.thickness = random(0.45f, 0.8f);
        break;
    case Kind::Veil: // high, flat and almost transparent
        height = random(0.22f, 0.34f), width = random(0.85f, 1.55f), length = random(3.1f, 5.f);
        addRow(c, random, 4, length, width, height);
        c.thickness = random(0.12f, 0.25f);
        break;
    }
    c.blend = 0.42f * size;
    c.low = glm::vec3(1e9f), c.high = glm::vec3(-1e9f);
    for (Puff& p : c.puffs) {
        p.center *= size;
        p.radii *= size;
        c.low = glm::min(c.low, p.center - p.radii);
        c.high = glm::max(c.high, p.center + p.radii);
    }
    if (kind != Kind::Veil) c.low.z = 0.f; // the flat base
    c.low -= c.blend * 0.25f; // the seams bulge a little
    c.high += c.blend * 0.25f;
    return c;
}

} // namespace detail

/// The clouds for these settings. Every count has a mix of all kinds.
inline std::vector<Cloud> makeClouds(const Settings& settings) {
    using detail::Random;
    constexpr Kind kMix[] = {Kind::Heap, Kind::Puff, Kind::Bank, Kind::Heap, Kind::Veil, Kind::Puff, Kind::Puff};
    std::vector<Cloud> clouds;
    for (int i = 0; i < settings.count; ++i) {
        // Its own numbers for every cloud: one more cloud leaves the others as they are.
        Random random(uint32_t(settings.seed) * 7919u + uint32_t(i));
        Cloud c = detail::makeCloud(kMix[i % std::size(kMix)], settings.size, random);
        c.thickness = std::pow(c.thickness, settings.variation);

        // The wind stretches the clouds in roughly one direction.
        const float yaw = random(-0.6f, 0.6f);
        c.cosYaw = std::cos(yaw), c.sinYaw = std::sin(yaw);

        // Of a few places take the one with the most room around it.
        const auto reach = [](const Cloud& cloud) { return 0.5f * (cloud.high.x - cloud.low.x); };
        float best = -1e9f;
        for (int attempt = 0; attempt < 12; ++attempt) {
            const glm::vec2 at{random(0.f, kPeriod), random(0.f, kPeriod)};
            float room = 1e9f;
            for (const Cloud& other : clouds)
                room = std::min(room, glm::length(glm::vec2(detail::wrap(at.x - other.position.x),
                                                            detail::wrap(at.y - other.position.y))) -
                                          reach(other) - reach(c));
            if (room > best) best = room, c.position = {at, 0.f};
        }
        const float height = c.kind == Kind::Veil ? random(2.2f, 2.8f) : random(-1.1f, -0.3f);
        c.position.z = std::clamp(height, kBottom - c.low.z, std::max(kBottom - c.low.z, kTop - c.high.z));
        clouds.push_back(std::move(c));
    }
    return clouds;
}

/// Distance from `p` to the surface of the cloud, negative inside. `limit`: when the cloud is certainly
/// farther away than that, any distance above it may be returned.
inline float distanceTo(const Cloud& c, glm::vec3 p, float limit = 1e9f) {
    const glm::vec2 d{detail::wrap(p.x - c.position.x), detail::wrap(p.y - c.position.y)};
    const glm::vec3 q{c.cosYaw * d.x + c.sinYaw * d.y, c.cosYaw * d.y - c.sinYaw * d.x, p.z - c.position.z};
    const float bound = detail::box(q, c.low, c.high);
    if (bound > limit || bound > 0.6f) return bound;
    float distance = 1e9f;
    for (const Puff& puff : c.puffs)
        distance = detail::smoothMin(distance, detail::ellipsoid(q - puff.center, puff.radii), c.blend);
    if (c.kind != Kind::Veil) distance = -detail::smoothMin(-distance, q.z, 0.5f * c.blend);
    return bound > 0.f ? std::max(distance, bound) : distance;
}

/// The volume for the shader, RGBA16F: distance to the nearest cloud and the thickness of that cloud.
inline std::vector<glm::u16vec4> bake(const std::vector<Cloud>& clouds) {
    std::vector<glm::u16vec4> texels;
    texels.reserve(size_t(kResolution.x) * kResolution.y * kResolution.z);
    const glm::vec3 size(kPeriod, kPeriod, kTop - kBottom);
    for (int z = 0; z < kResolution.z; ++z)
        for (int y = 0; y < kResolution.y; ++y)
            for (int x = 0; x < kResolution.x; ++x) {
                const glm::vec3 p =
                    glm::vec3(0, 0, kBottom) + size * (glm::vec3(x, y, z) + 0.5f) / glm::vec3(kResolution);
                float nearest = kPeriod, thickness = 0.f;
                for (const Cloud& c : clouds) {
                    const float d = distanceTo(c, p, nearest);
                    if (d < nearest) nearest = d, thickness = c.thickness;
                }
                texels.push_back({glm::packHalf1x16(nearest), glm::packHalf1x16(thickness), 0, 0});
            }
    return texels;
}

} // namespace sky
