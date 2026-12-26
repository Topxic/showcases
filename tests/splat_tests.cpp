// The splat app without a window: SPZ files there and back, and the order from back to front.
#include "Colmap.h"
#include "DepthOrder.h"
#include "Splats.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

void sample() { // made from a video with the app itself
    const Packed p = readSpz(readFile(SAMPLE_FILE));
    CHECK(p.size() > 40000 && p.shDegree == 2);
}

/// Tidying drops only faint Gaussians, keeps the others as they are, and makes the file smaller.
void tidies() {
    const Packed all = pack(randomCloud(4000, 1)), kept = tidy(all);
    const auto key = [](const Packed& p, size_t i) {
        std::string k(reinterpret_cast<const char*>(&p.geometry[i]), sizeof(glm::uvec4));
        k.append(reinterpret_cast<const char*>(&p.colors[i]), 4);
        return k.append(reinterpret_cast<const char*>(&p.sh[i * size_t(p.shBytes())]), size_t(p.shBytes()));
    };
    std::vector<std::string> expected, found;
    for (size_t i = 0; i < all.size(); ++i)
        if ((all.colors[i] >> 24) >= 13) expected.push_back(key(all, i));
    for (size_t i = 0; i < kept.size(); ++i) found.push_back(key(kept, i));
    std::sort(expected.begin(), expected.end());
    std::sort(found.begin(), found.end());
    CHECK(expected == found && kept.size() < all.size());
    CHECK(writeSpz(tidy(all, 0)).size() < writeSpz(all).size());
    CHECK(tidy(Packed{}).size() == 0);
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

/// The three files of a COLMAP folder with one camera of model OPENCV, one photo and two points.
void colmapFolder() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "splat_tests_colmap";
    std::filesystem::create_directories(dir);
    const auto write = [&](const char* name, const auto&... values) {
        std::ofstream file(dir / name, std::ios::binary);
        (file.write(reinterpret_cast<const char*>(&values), sizeof(values)), ...);
    };
    const double k[8] = {100, 110, 40, 30, 0.1, -0.02, 0.003, -0.001};
    write("cameras.bin", uint64_t(1), int32_t(7), int32_t(4), uint64_t(80), uint64_t(60), k);
    const double pose[7] = {std::sqrt(0.5), 0, std::sqrt(0.5), 0, 1, 2, 3}; // a quarter turn around y
    const char name[6] = "a.jpg", seen[24] = {};
    write("images.bin", uint64_t(1), int32_t(3), pose, int32_t(7), name, uint64_t(1), seen);
    const double a[3] = {1, 2, 3}, b[3] = {-1, 0, 5}, error = 0;
    const uint8_t red[3] = {255, 0, 0}, track[8] = {};
    write("points3D.bin", uint64_t(2), uint64_t(1), a, red, error, uint64_t(1), track, uint64_t(2), b, red, error, uint64_t(0));

    std::vector<Colmap::Lens> lenses;
    Scene scene = Colmap::read(dir, lenses);
    CHECK(scene.photos.size() == 1 && scene.points.size() == 2 && lenses.size() == 1);
    CHECK(scene.photos[0].name == "a.jpg" && scene.colors[1] == glm::vec3(1, 0, 0) && scene.points[1] == glm::vec3(-1, 0, 5));
    CHECK(glm::length(scene.photos[0].rotation * glm::vec3(0, 0, 1) - glm::vec3(1, 0, 0)) < 1e-6f);
    CHECK(glm::length(scene.photos[0].rotation * scene.photos[0].eye() + scene.photos[0].translation) < 1e-5f);

    // A photo of half the size that shows where each pixel is, straightened: looks up where the lens put a direction.
    std::vector<uint32_t> pixels(40 * 30);
    for (uint32_t i = 0; i < pixels.size(); ++i) pixels[i] = (i % 40 * 6) | (i / 40 * 8) << 8;
    Colmap::setPicture(scene.photos[0], lenses[0], {40, 30}, pixels);
    const Photo& p = scene.photos[0];
    CHECK(p.focal == glm::vec2(50, 55) && p.centre == glm::vec2(20, 15));
    const double x = (32.5 - 20) / 50, y = (24.5 - 15) / 55, r = x * x + y * y, radial = 1 + 0.1 * r - 0.02 * r * r;
    const double u = 50 * (x * radial + 2 * 0.003 * x * y - 0.001 * (r + 2 * x * x)) + 19.5;
    const double v = 55 * (y * radial + 0.003 * (r + 2 * y * y) - 2 * 0.001 * x * y) + 14.5;
    const uint32_t c = p.pixels[24 * 40 + 32];
    CHECK(std::abs(double(c & 255) - 6 * u) <= 0.51 && std::abs(double((c >> 8) & 255) - 8 * v) <= 0.51);

    std::filesystem::resize_file(dir / "points3D.bin", 60);
    CHECK(errorOf([&] { Colmap::read(dir, lenses); }) == "points3D.bin ends too early");
    std::filesystem::remove_all(dir);
}

/// Afterwards the cameras stand upright around the origin, and every point is still where it was in the photos.
void settled() {
    Scene scene;
    const glm::mat3 tilt = glm::mat3_cast(glm::normalize(glm::quat(0.8f, 0.3f, -0.4f, 0.2f)));
    for (int i = 0; i < 8; ++i) {
        const float a = 0.785398f * float(i);
        Photo p;
        const glm::vec3 eye(10 * std::cos(a), 0, 10 * std::sin(a)), forward = -eye / 10.f;
        const glm::vec3 right = glm::cross(forward, glm::vec3(0, 1, 0));
        p.rotation = glm::transpose(tilt * glm::mat3(right, glm::vec3(0, -1, 0), forward));
        p.translation = -(p.rotation * (tilt * eye + glm::vec3(5, 6, 7)));
        scene.photos.push_back(p);
    }
    scene.points = {{4, 6, 8}, {5, 7, 7}};
    const Scene before = scene;
    settle(scene, 4);
    for (size_t i = 0; i < scene.photos.size(); ++i) {
        const Photo &p = scene.photos[i], &q = before.photos[i];
        CHECK(std::abs(glm::length(p.eye()) - 4) < 1e-3f && std::abs(p.eye().y) < 1e-3f);
        CHECK((glm::transpose(p.rotation) * glm::vec3(0, -1, 0)).y > 0.999f && glm::determinant(p.rotation) > 0);
        for (size_t k = 0; k < 2; ++k) {
            const glm::vec3 a = p.rotation * scene.points[k] + p.translation, b = q.rotation * before.points[k] + q.translation;
            CHECK(glm::length(a / a.z - b / b.z) < 1e-4f);
        }
    }
}
} // namespace

int main() {
    colmapFolder();
    settled();
    thereAndBack();
    versionTwo();
    damagedFiles();
    sample();
    tidies();
    backToFront();
    if (failures == 0) std::printf("all passed\n");
    return failures != 0;
}
