#pragma once

#include <glm/glm.hpp>

#include <cmath>

namespace wordspace {

/// Gives the camera weight: a turn speeds up with the pointer and glides on after it is let go, and
/// a step of the wheel becomes a short movement. Behaves the same at every frame rate.
class Motion {
public:
    /// `drag` is how far the pointer moved this frame. Returns how far to turn, in the same unit.
    /// Holding the pointer still stops the glide.
    glm::vec2 turn(glm::vec2 drag, bool dragging, float dt) {
        if (dt <= 0) return glm::vec2(0);
        if (dragging) {
            speed_ += (drag / dt - speed_) * (1 - std::exp(-kGrip * dt));
            return speed_ * dt;
        }
        // The distance covered while the speed falls by exp(-kDrag * dt).
        const float left = std::exp(-kDrag * dt);
        const glm::vec2 by = speed_ * ((1 - left) / kDrag);
        speed_ *= left;
        if (glm::length(speed_) < 1) speed_ = glm::vec2(0); // pixel per second
        return by;
    }

    /// `amount` is added to what is left to zoom (as a logarithm); returns this frame's share.
    float zoom(float amount, float dt) {
        zoomLeft_ += amount;
        const float by = std::abs(zoomLeft_) < 1e-4f ? zoomLeft_ : zoomLeft_ * (1 - std::exp(-kZoom * dt));
        zoomLeft_ -= by;
        return by;
    }

private:
    static constexpr float kGrip = 18, kDrag = 3.5f, kZoom = 9; // per second
    glm::vec2 speed_{0};
    float zoomLeft_ = 0;
};

} // namespace wordspace
