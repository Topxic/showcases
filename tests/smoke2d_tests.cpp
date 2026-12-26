// The obstacles of smoke2d without a window: the levels, finding what the pointer is on, and moving.
#include "Level.h"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

constexpr float kStep = 1.f / 60;

void levels() {
    for (const level::Level& l : level::levels()) {
        CHECK(!l.obstacles.empty() && l.obstacles.size() <= level::kMaxObstacles);
        for (size_t i = 0; i < l.obstacles.size(); ++i) {
            const glm::vec2 at = l.obstacles[i].position;
            CHECK(std::abs(at.x) < 512 && std::abs(at.y) < 256);
            CHECK(level::find(l.obstacles, at, 0) == int(i)); // none covers another one
        }
    }
}

void finding() {
    using namespace level;
    const std::vector<Obstacle> obstacles = {circle({0, 0}, 10), box({100, 0}, {20, 5}), drop({200, 0}, 10, 2, 50, 90),
                                             rotor({300, 0}, 30, 4, 3, 1)};
    CHECK(find(obstacles, {9, 0}, 0) == 0);
    CHECK(find(obstacles, {11, 0}, 0) == -1);
    CHECK(find(obstacles, {11, 0}, 4) == 0); // close enough
    CHECK(find(obstacles, {118, 4}, 0) == 1);
    CHECK(find(obstacles, {118, 6}, 0) == -1);
    CHECK(find(obstacles, {200, 51}, 0) == 2); // turned by 90 degrees, its tail points down
    CHECK(find(obstacles, {251, 0}, 0) == -1);
    CHECK(find(obstacles, {300, -25}, 0) == 3); // anywhere in the circle of the blades
    CHECK(find(obstacles, {60, 0}, 60) == 1);   // the nearest of two
}

void moving() {
    using namespace level;
    std::vector<Obstacle> obstacles = {circle({0, 0}, 10), rotor({100, 0}, 30, 4, 3, 1.5f)};
    step(obstacles, kStep, -1, {});
    CHECK(obstacles[0].position == glm::vec2(0) && obstacles[0].velocity == glm::vec2(0));
    CHECK(std::abs(obstacles[1].angle - 1.5f * kStep) < 1e-5f);

    step(obstacles, kStep, 0, {1, 0});
    CHECK(obstacles[0].position == glm::vec2(1, 0)); // follows at once
    CHECK(obstacles[0].velocity.x > 0 && obstacles[0].velocity.y == 0);
    CHECK(obstacles[1].position == glm::vec2(100, 0));

    for (int i = 0; i < 20; ++i) step(obstacles, kStep, 0, {i % 2 ? 400 : -400, 0});
    CHECK(glm::length(obstacles[0].velocity) <= kMaxSpeed); // however fast the pointer is
    for (int i = 0; i < 60; ++i) step(obstacles, kStep, -1, {});
    CHECK(obstacles[0].velocity == glm::vec2(0)); // lets go of the air
}
} // namespace

int main() {
    levels();
    finding();
    moving();
    std::printf("%s\n", failures ? "failed" : "all passed");
    return failures ? 1 : 0;
}
