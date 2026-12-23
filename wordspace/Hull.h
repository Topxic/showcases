#pragma once

#include <glm/glm.hpp>

#include <array>
#include <vector>

namespace wordspace {

/// The triangles of the convex hull of `points`, as indices, seen anticlockwise from outside. Tries all
/// triples, which is fast enough for a few dozen points. Empty if all points are on one plane.
inline std::vector<std::array<int, 3>> convexHull(const std::vector<glm::vec3>& points) {
    std::vector<std::array<int, 3>> faces;
    const int n = int(points.size());
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            for (int c = b + 1; c < n; ++c) {
                const glm::vec3 normal = glm::cross(points[b] - points[a], points[c] - points[a]);
                const float size = glm::length(normal);
                if (size < 1e-9f) continue;
                bool above = false, below = false;
                for (int i = 0; i < n && !(above && below); ++i) {
                    if (i == a || i == b || i == c) continue;
                    const float height = glm::dot(points[i] - points[a], normal) / size;
                    above |= height > 1e-6f;
                    below |= height < -1e-6f;
                }
                if (below && !above) faces.push_back({a, b, c});
                else if (above && !below) faces.push_back({a, c, b});
            }
    return faces;
}

} // namespace wordspace
