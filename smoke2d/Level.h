#pragma once

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

/// The obstacles in the smoke, and how they move. Positions are in cells of a grid that is 512 high
/// and 1024 wide, with the origin in the middle and y pointing down (shaders/obstacles.glsl).
namespace level {

enum class Shape { Box, Drop, Rotor };

struct Obstacle {
    Shape shape = Shape::Box;
    glm::vec2 position{0};
    /// Box: half size and corner radius. Drop: radius of the nose and of the tail, and the distance
    /// between them. Rotor: length and half width of the blades, and their number.
    glm::vec3 size{0};
    float angle = 0; // radians
    float spin = 0;  // radians per second
    glm::vec2 velocity{0};
    float highlight = 0; // 0 to 1

    /// Distance from the outline, roughly, and negative inside: to find what the pointer is on.
    float distance(glm::vec2 at) const {
        const glm::vec2 d = at - position;
        if (shape == Shape::Rotor) return glm::length(d) - size.x;
        glm::vec2 p{std::cos(angle) * d.x + std::sin(angle) * d.y, std::cos(angle) * d.y - std::sin(angle) * d.x};
        if (shape == Shape::Drop) {
            const float along = std::clamp(p.x / size.z, 0.f, 1.f);
            return glm::length(p - glm::vec2(along * size.z, 0)) - glm::mix(size.x, size.y, along);
        }
        const glm::vec2 q = glm::abs(p) - glm::vec2(size) + size.z;
        return glm::length(glm::max(q, 0.f)) + std::min(std::max(q.x, q.y), 0.f) - size.z;
    }
};

inline Obstacle box(glm::vec2 at, glm::vec2 halfSize) { return {Shape::Box, at, {halfSize, 0}}; }
inline Obstacle circle(glm::vec2 at, float radius) { return {Shape::Box, at, {radius, radius, radius}}; }
inline Obstacle drop(glm::vec2 at, float nose, float tail, float length, float degrees) {
    return {Shape::Drop, at, {nose, tail, length}, glm::radians(degrees)};
}
inline Obstacle rotor(glm::vec2 at, float radius, float halfWidth, int blades, float spin) {
    return {Shape::Rotor, at, {radius, halfWidth, blades}, 0, spin};
}

struct Level {
    const char* name;
    std::vector<Obstacle> obstacles;
};

/// The first one is shown at the start.
inline const std::vector<Level>& levels() {
    static const std::vector<Level> all = {
        // Two rotors chop the smoke and throw it outwards, the pegs behind them make vortices of it, the
        // large rotor stirs them, and the vanes spread what is left.
        {"Turbines",
         {drop({-410, 0}, 13, 2, 70, 0),
          rotor({-265, -84}, 70, 4, 3, -1.3f), rotor({-265, 84}, 70, 4, 3, 1.3f),
          circle({-150, -36}, 13), circle({-150, 40}, 13),
          circle({-105, 2}, 15), circle({-105, -92}, 13), circle({-105, 96}, 13),
          rotor({40, 0}, 88, 5, 5, 0.9f),
          circle({40, -130}, 13), circle({40, 134}, 13),
          drop({190, -70}, 12, 2, 90, -14), drop({180, 0}, 12, 2, 90, 0), drop({190, 70}, 12, 2, 90, 14)}},
        {"Boxes",
         {box({-130, -20}, {20, 10}), box({-130, 20}, {20, 10}), box({-20, 0}, {10, 60}),
          box({130, -120}, {5, 40}), box({130, 120}, {5, 40})}},
    };
    return all;
}

constexpr size_t kMaxObstacles = 24; // MAX_OBSTACLES in shaders/obstacles.glsl
constexpr float kMaxSpeed = 120;     // of an obstacle that is dragged, as the air feels it

/// The Obstacles block of the shaders.
struct Block {
    int32_t count = 0, unused[3]{};
    struct {
        glm::vec4 place, shape, motion;
    } obstacles[kMaxObstacles]{};
};
static_assert(sizeof(Block) == 16 + 48 * kMaxObstacles);

inline Block shaderBlock(const std::vector<Obstacle>& obstacles) {
    Block block;
    block.count = int32_t(std::min(obstacles.size(), kMaxObstacles));
    for (int32_t i = 0; i < block.count; ++i) {
        const Obstacle& o = obstacles[size_t(i)];
        block.obstacles[i] = {{o.position, std::cos(o.angle), std::sin(o.angle)},
                              {float(o.shape), o.size},
                              {o.velocity, o.spin, o.highlight}};
    }
    return block;
}

/// The obstacle at a position, or -1. Those up to `margin` away count too, the nearest first.
inline int find(const std::vector<Obstacle>& obstacles, glm::vec2 at, float margin) {
    int found = -1;
    for (size_t i = 0; i < obstacles.size(); ++i) {
        const float distance = obstacles[i].distance(at);
        if (distance < margin) margin = distance, found = int(i);
    }
    return found;
}

/// One time step. `held` is the obstacle that is being dragged to `target`, or -1: it is there at
/// once, and pushes the air in front of it.
inline void step(std::vector<Obstacle>& obstacles, float dt, int held, glm::vec2 target) {
    for (size_t i = 0; i < obstacles.size(); ++i) {
        Obstacle& o = obstacles[i];
        o.angle = std::remainder(o.angle + dt * o.spin, 6.2831853f);
        glm::vec2 velocity(0);
        if (int(i) == held) {
            velocity = (target - o.position) / dt;
            o.position = target;
            if (const float speed = glm::length(velocity); speed > kMaxSpeed) velocity *= kMaxSpeed / speed;
        }
        // The pointer does not move in every frame; without this the push would flicker.
        o.velocity = glm::mix(velocity, o.velocity, 0.6f);
        if (glm::length(o.velocity) < 0.1f) o.velocity = {};
    }
}

} // namespace level
