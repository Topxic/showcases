#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace wordspace {

/// Part of a volume that belongs to some words only: a cone from `from` to the word at `to`, wide at first,
/// with dents that leave out all other words.
struct Arm {
    static constexpr int kRings = 14, kSides = 12; // along it and around it
    std::array<std::array<glm::vec3, kSides>, kRings + 1> rings;

    static float widest(float length) { return std::clamp(0.35f * length, 0.12f, 0.8f); }

    /// Whether a word there can make a dent.
    static bool isNear(glm::vec3 from, glm::vec3 to, glm::vec3 other) {
        const float length = std::max(glm::distance(from, to), 1e-4f);
        const glm::vec3 axis = (to - from) / length, offset = other - from;
        const float along = glm::dot(offset, axis), slack = 1e-4f;
        return along > -slack && along < length + slack && glm::distance(offset, along * axis) < widest(length) + slack;
    }

    static Arm make(glm::vec3 from, glm::vec3 to, const std::vector<glm::vec3>& others) {
        const float length = std::max(glm::distance(from, to), 1e-4f);
        const glm::vec3 axis = (to - from) / length;
        const glm::vec3 x = glm::normalize(glm::cross(axis, std::abs(axis.z) < 0.9f ? glm::vec3(0, 0, 1) : glm::vec3(1, 0, 0)));
        const glm::vec3 y = glm::cross(axis, x);
        const float step = length / kRings, widest = Arm::widest(length);

        std::array<glm::vec2, kSides> directions;
        for (int s = 0; s < kSides; ++s) {
            const float angle = glm::two_pi<float>() * float(s) / kSides;
            directions[s] = {std::cos(angle), std::sin(angle)};
        }
        std::array<std::array<float, kSides>, kRings + 1> radius;
        for (int r = 0; r <= kRings; ++r) radius[r].fill(glm::mix(widest, 0.04f, float(r) / kRings));

        for (const glm::vec3& other : others) {
            const glm::vec3 offset = other - from;
            const float along = glm::dot(offset, axis);
            if (along < 0 || along > length) continue;
            const glm::vec2 out(glm::dot(offset, x), glm::dot(offset, y));
            const float distance = glm::length(out);
            if (distance > widest || distance < 1e-6f) continue;
            // A flat cut in front of it. The rings on both sides of the word are cut alike, so that the
            // surface between them is in front of it too. From there on the dent runs out.
            for (int r = 0; r <= kRings; ++r) {
                const float cut = 0.85f * distance + 0.6f * std::max(std::abs(along - float(r) * step) - step, 0.f);
                if (cut >= widest) continue;
                for (int s = 0; s < kSides; ++s)
                    if (const float towards = glm::dot(directions[s], out) / distance; radius[r][s] * towards > cut)
                        radius[r][s] = cut / towards;
            }
        }

        Arm arm;
        for (int r = 0; r <= kRings; ++r)
            for (int s = 0; s < kSides; ++s)
                arm.rings[r][s] = from + float(r) * step * axis +
                                  radius[r][s] * (directions[s].x * x + directions[s].y * y);
        return arm;
    }
};

} // namespace wordspace
