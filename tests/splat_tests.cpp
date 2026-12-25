// The splat app without a window: SPZ files there and back, and the order from back to front.
#include "DepthOrder.h"
#include "Splats.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>

using namespace splat;

namespace {
int failures = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

template <class F> std::string errorOf(F f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

Cloud randomCloud(int n, int degree) {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1, 1);
    Cloud c;
    c.shDegree = degree;
    for (int i = 0; i < n; ++i) {
        c.positions.push_back(glm::vec3(u(rng), u(rng), u(rng)) * 20.f);
        c.logScales.push_back(glm::vec3(u(rng), u(rng), u(rng)) * 4.f - 4.f);
        c.rotations.push_back(glm::normalize(glm::vec4(u(rng), u(rng), u(rng), u(rng))));
        c.opacities.push_back(0.5f + 0.5f * u(rng));
        c.colors.push_back(glm::vec3(u(rng), u(rng), u(rng)) * 1.5f);
        for (int s = 0; s < shCoefficients(degree); ++s) c.sh.push_back(glm::vec3(u(rng), u(rng), u(rng)) * 0.9f);
    }
    return c;
}

void thereAndBack() {
    for (int degree = 0; degree <= 3; ++degree) {
        const Cloud in = randomCloud(500, degree);
        const Packed packed = pack(in), read = readSpz(writeSpz(packed));
        CHECK(read.size() == in.size() && read.shDegree == degree && read.fractionalBits == packed.fractionalBits);
        CHECK(read.geometry == packed.geometry);
        CHECK(read.colors == packed.colors);
        CHECK(read.sh == packed.sh);
        const Cloud out = unpack(read);
        CHECK(out.sh.size() == in.sh.size());
        float position = 0, scale = 0, turn = 0, opacity = 0, color = 0, sh = 0;
        for (size_t i = 0; i < in.size(); ++i) {
            position = std::max(position, glm::distance(in.positions[i], out.positions[i]));
            scale = std::max(scale, glm::distance(in.logScales[i], out.logScales[i]));
            turn = std::max(turn, 1 - std::abs(glm::dot(in.rotations[i], out.rotations[i])));
            opacity = std::max(opacity, std::abs(in.opacities[i] - out.opacities[i]));
            color = std::max(color, glm::distance(in.colors[i], out.colors[i]));
        }
        for (size_t i = 0; i < in.sh.size(); ++i) sh = std::max(sh, glm::distance(in.sh[i], out.sh[i]));
        CHECK(position < 1e-4f); // of 20
        CHECK(scale < 0.06f);
        CHECK(turn < 1e-5f);
        CHECK(opacity < 0.003f);
        CHECK(color < 0.025f);
        CHECK(sh < 0.12f);
    }
    CHECK(readSpz(writeSpz(Packed{})).size() == 0);
}

void versionTwo() { // rotations as x, y, z of a quaternion with positive w
    Packed one = pack(randomCloud(1, 0));
    std::vector<uint8_t> bytes = detail::gunzip(writeSpz(one));
    bytes[4] = 2;
    bytes.resize(bytes.size() - 4);
    for (const int b : {255, 128, 128}) bytes.push_back(uint8_t(b)); // half a turn about x
    const glm::vec4 q = readSpz(detail::gzip(bytes)).rotation(0);
    CHECK(std::abs(q.x) > 0.999f);
}

void damagedFiles() {
    std::vector<uint8_t> file = writeSpz(pack(randomCloud(100, 1)));
    CHECK(errorOf([&] { readSpz({}); }) == "This is not an SPZ file");
    CHECK(errorOf([&] { readSpz(std::vector<uint8_t>(100, 'x')); }) == "This is not an SPZ file");
    std::vector<uint8_t> cut(file.begin(), file.end() - 40);
    CHECK(errorOf([&] { readSpz(cut); }).find("damaged") != std::string::npos);
    std::vector<uint8_t> bytes = detail::gunzip(file);
    bytes[8] = 101; // one more than there are
    CHECK(errorOf([&] { readSpz(detail::gzip(bytes)); }).find("damaged") != std::string::npos);
    CHECK(errorOf([&] { readSpz({'N', 'G', 'S', 'P', 4, 0, 0, 0}); }).find("version 4") != std::string::npos);
}

void sample() { // written by tools/make_sample.py
    const Packed p = readSpz(readFile(SAMPLE_FILE));
    CHECK(p.size() > 100000 && p.shDegree == 1);
    glm::vec3 low(1e9f), high(-1e9f);
    for (size_t i = 0; i < p.size(); ++i) low = glm::min(low, p.position(i)), high = glm::max(high, p.position(i));
    CHECK(glm::length(low) < 4 && glm::length(high) < 4 && high.y > 0.5f);
}

void backToFront() {
    const Packed p = pack(randomCloud(5000, 0));
    const glm::vec3 eye(3, 2, 30), back = glm::normalize(glm::vec3(0.1f, 0.05f, 1));
    const DepthKeys keys(0.1f, 80);
    DepthOrder order(p);
    const std::vector<float>& sorted = order.update(eye, back, keys);
    std::vector<int> seen(p.size());
    float last = 1e9f, worst = 0;
    bool ended = false;
    for (const float f : sorted) {
        ++seen[size_t(f)];
        const float depth = glm::dot(eye - p.position(size_t(f)), back);
        if (depth <= 0.1f) ended = true; // behind the camera: last
        else CHECK(!ended);
        if (!ended) worst = std::max(worst, depth / last - 1);
        last = depth;
    }
    CHECK(worst < 2e-4f); // a step of the keys
    CHECK(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
    CHECK(keys(-1) == kCulled && keys(1e9f) == 0 && keys(0.11f) < kCulled && keys(0.11f) > keys(70));
}
} // namespace

int main() {
    thereAndBack();
    versionTwo();
    damagedFiles();
    sample();
    backToFront();
    if (failures == 0) std::printf("all passed\n");
    return failures != 0;
}
