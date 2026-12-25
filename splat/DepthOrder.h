#pragma once

#include "Splats.h"

#include <glm/glm.hpp>

#include <cmath>
#include <vector>

namespace splat {

/// Depths as 16 bits, evenly spaced in their logarithm, the farthest first. The compute path uses the same keys
/// (shaders/project.comp).
constexpr uint32_t kKeys = 1u << 16, kCulled = kKeys - 1;
struct DepthKeys {
    float nearest, scale;
    DepthKeys(float n, float f) : nearest(n), scale(float(kCulled - 1) / std::log(f / n)) {}
    uint32_t operator()(float depth) const {
        if (!(depth > nearest)) return kCulled;
        return kCulled - 1 - std::min(uint32_t(std::log(depth / nearest) * scale), kCulled - 1);
    }
};

/// Sorts Gaussians from back to front on the CPU, for where there are no compute shaders.
class DepthOrder {
public:
    explicit DepthOrder(const Packed& splats) {
        for (size_t i = 0; i < splats.size(); ++i) positions_.push_back(splats.position(i));
        keys_.resize(positions_.size());
        order_.resize(positions_.size());
    }

    /// `back`: the direction the camera looks away from. Numbers as float, the only kind of vertex attribute the
    /// engine has; it holds them exactly up to 16 million.
    const std::vector<float>& update(glm::vec3 eye, glm::vec3 back, const DepthKeys& key) {
        starts_.assign(kKeys + 1, 0);
        for (size_t i = 0; i < positions_.size(); ++i) {
            keys_[i] = uint16_t(key(glm::dot(eye - positions_[i], back)));
            ++starts_[keys_[i] + 1];
        }
        for (uint32_t k = 0; k < kKeys; ++k) starts_[k + 1] += starts_[k];
        for (size_t i = 0; i < positions_.size(); ++i) order_[starts_[keys_[i]]++] = float(i);
        return order_;
    }

private:
    std::vector<glm::vec3> positions_;
    std::vector<uint16_t> keys_;
    std::vector<uint32_t> starts_;
    std::vector<float> order_;
};

} // namespace splat
