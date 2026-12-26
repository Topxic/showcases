#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace splat {

/// A picture and the camera that took it. The camera looks along its z axis with y down, as in COLMAP;
/// `rotation` and `translation` take a point of the world to it.
struct Photo {
    std::string name;
    glm::uvec2 size{0};
    std::vector<uint32_t> pixels; // r, g, b from the lowest byte up, the top row first
    glm::mat3 rotation{1};
    glm::vec3 translation{0};
    glm::vec2 focal{1}, centre{0}; // in pixels

    glm::vec3 eye() const { return -translation * rotation; }

    /// The same photo with half as many pixels in each direction.
    Photo half() const {
        Photo h;
        h.name = name;
        h.size = glm::max(size / 2u, 1u);
        h.rotation = rotation;
        h.translation = translation;
        h.focal = 0.5f * focal;
        h.centre = 0.5f * centre;
        h.pixels.resize(size_t(h.size.x) * h.size.y);
        for (uint32_t y = 0; y < h.size.y; ++y)
            for (uint32_t x = 0; x < h.size.x; ++x) {
                const uint32_t right = std::min(2 * x + 1, size.x - 1), below = std::min(2 * y + 1, size.y - 1);
                const uint32_t four[4] = {pixels[2 * y * size.x + 2 * x], pixels[2 * y * size.x + right],
                                          pixels[below * size.x + 2 * x], pixels[below * size.x + right]};
                uint32_t& mean = h.pixels[y * h.size.x + x] = 0;
                for (int shift = 0; shift < 24; shift += 8) {
                    uint32_t sum = 2;
                    for (const uint32_t c : four) sum += (c >> shift) & 255u;
                    mean |= (sum / 4) << shift;
                }
            }
        return h;
    }
};

/// What a trainer starts from: photos, and points that COLMAP found on the surfaces.
struct Scene {
    std::vector<Photo> photos;
    std::vector<glm::vec3> points;
    std::vector<glm::vec3> colors; // of the points, 0 to 1
};

/// Reads the `sparse/0` part of a COLMAP folder (cameras.bin, images.bin, points3D.bin). The photos have no
/// pixels yet: fill them, then call fitTo() if they are smaller than the ones COLMAP saw.
class Colmap {
public:
    /// How a lens bends the picture, after dividing by the depth.
    struct Lens {
        glm::uvec2 size{0};
        glm::dvec2 focal{1}, centre{0};
        double k1 = 0, k2 = 0, p1 = 0, p2 = 0;

        bool straight() const { return k1 == 0 && k2 == 0 && p1 == 0 && p2 == 0; }
        glm::dvec2 bend(glm::dvec2 p) const {
            const double r = glm::dot(p, p), radial = 1 + r * (k1 + r * k2);
            return p * radial + glm::dvec2(2 * p1 * p.x * p.y + p2 * (r + 2 * p.x * p.x),
                                           p1 * (r + 2 * p.y * p.y) + 2 * p2 * p.x * p.y);
        }
    };

    static Scene read(const std::filesystem::path& folder, std::vector<Lens>& lensOfPhoto) {
        std::map<int32_t, Lens> lenses = readLenses(folder / "cameras.bin");
        Scene scene;
        lensOfPhoto.clear();
        Reader in(folder / "images.bin");
        for (uint64_t n = in.get<uint64_t>(); n > 0; --n) {
            in.get<int32_t>();
            const auto q = in.get<glm::dvec4>(); // w x y z
            const auto t = in.get<glm::dvec3>();
            const auto lens = lenses.find(in.get<int32_t>());
            if (lens == lenses.end()) throw std::runtime_error("images.bin names a camera that cameras.bin does not have");
            Photo photo;
            while (const char c = in.get<char>()) photo.name += c;
            in.skip(in.get<uint64_t>(), 24);
            photo.rotation = glm::mat3(glm::mat3_cast(glm::normalize(glm::dquat(q[0], q[1], q[2], q[3]))));
            photo.translation = glm::vec3(t);
            photo.size = lens->second.size;
            photo.focal = glm::vec2(lens->second.focal);
            photo.centre = glm::vec2(lens->second.centre);
            scene.photos.push_back(std::move(photo));
            lensOfPhoto.push_back(lens->second);
        }
        Reader points(folder / "points3D.bin");
        for (uint64_t n = points.get<uint64_t>(); n > 0; --n) {
            points.get<uint64_t>();
            scene.points.push_back(glm::vec3(points.get<glm::dvec3>()));
            const auto c = points.get<glm::u8vec3>();
            scene.colors.push_back(glm::vec3(c) / 255.f);
            points.get<double>();
            points.skip(points.get<uint64_t>(), 8);
        }
        if (scene.photos.empty() || scene.points.empty()) throw std::runtime_error("COLMAP found no cameras or no points");
        return scene;
    }

    /// Takes over the picture of a photo: scales the camera to its size and straightens what the lens bent.
    static void setPicture(Photo& photo, const Lens& lens, glm::uvec2 size, const std::vector<uint32_t>& pixels) {
        const glm::dvec2 scale = glm::dvec2(size) / glm::dvec2(lens.size);
        photo.size = size;
        photo.focal = glm::vec2(lens.focal * scale);
        photo.centre = glm::vec2(lens.centre * scale);
        if (lens.straight()) {
            photo.pixels = pixels;
            return;
        }
        photo.pixels.resize(pixels.size());
        for (uint32_t y = 0; y < size.y; ++y)
            for (uint32_t x = 0; x < size.x; ++x) {
                const glm::dvec2 p = (glm::dvec2(x, y) + 0.5 - glm::dvec2(photo.centre)) / glm::dvec2(photo.focal);
                photo.pixels[y * size.x + x] =
                    between(size, pixels, lens.bend(p) * glm::dvec2(photo.focal) + glm::dvec2(photo.centre) - 0.5);
            }
    }

private:
    class Reader {
    public:
        explicit Reader(const std::filesystem::path& path) : name_(path.filename().string()) {
            std::ifstream file(path, std::ios::binary);
            if (!file) throw std::runtime_error("Cannot open " + path.string());
            bytes_.assign(std::istreambuf_iterator<char>(file), {});
        }
        template <class T> T get() {
            T value;
            std::memcpy(&value, take(sizeof(T)), sizeof(T));
            return value;
        }
        void skip(uint64_t count, uint64_t size) {
            if (count > bytes_.size()) fail();
            take(count * size);
        }

    private:
        const char* take(uint64_t size) {
            if (size > bytes_.size() - at_) fail();
            at_ += size;
            return bytes_.data() + at_ - size;
        }
        [[noreturn]] void fail() const { throw std::runtime_error(name_ + " ends too early"); }

        std::string name_;
        std::vector<char> bytes_;
        size_t at_ = 0;
    };

    static std::map<int32_t, Lens> readLenses(const std::filesystem::path& path) {
        Reader in(path);
        std::map<int32_t, Lens> lenses;
        for (uint64_t n = in.get<uint64_t>(); n > 0; --n) {
            const auto id = in.get<int32_t>(), model = in.get<int32_t>();
            Lens lens;
            const auto width = in.get<uint64_t>(), height = in.get<uint64_t>();
            lens.size = {uint32_t(width), uint32_t(height)};
            // Models 0 to 4: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV.
            if (model < 0 || model > 4) throw std::runtime_error("This COLMAP camera model is not supported");
            const bool two = model == 1 || model == 4;
            lens.focal.x = in.get<double>();
            lens.focal.y = two ? in.get<double>() : lens.focal.x;
            lens.centre = in.get<glm::dvec2>();
            if (model >= 2) lens.k1 = in.get<double>();
            if (model >= 3) lens.k2 = in.get<double>();
            if (model == 4) lens.p1 = in.get<double>(), lens.p2 = in.get<double>();
            lenses[id] = lens;
        }
        return lenses;
    }

    static uint32_t between(glm::uvec2 size, const std::vector<uint32_t>& pixels, glm::dvec2 at) {
        at = glm::clamp(at, glm::dvec2(0), glm::dvec2(size - 1u));
        const glm::uvec2 a(at), b = glm::min(a + 1u, size - 1u);
        const glm::dvec2 f = at - glm::dvec2(a);
        uint32_t result = 0;
        for (int shift = 0; shift < 24; shift += 8) {
            const auto c = [&](uint32_t x, uint32_t y) { return double((pixels[y * size.x + x] >> shift) & 255u); };
            const double v = glm::mix(glm::mix(c(a.x, a.y), c(b.x, a.y), f.x), glm::mix(c(a.x, b.y), c(b.x, b.y), f.x), f.y);
            result |= uint32_t(v + 0.5) << shift;
        }
        return result;
    }
};

/// Turns, moves and scales the world so that the photos were taken with y up, around the origin, at most
/// `radius` away from it. COLMAP's own axes and size are arbitrary.
inline void settle(Scene& scene, float radius = 4) {
    glm::vec3 up(0), middle(0);
    for (const Photo& p : scene.photos) {
        up -= glm::vec3(p.rotation[0].y, p.rotation[1].y, p.rotation[2].y); // the camera's y axis points down
        middle += p.eye() / float(scene.photos.size());
    }
    up = glm::length(up) > 1e-3f ? glm::normalize(up) : glm::vec3(0, -1, 0);
    float farthest = 1e-6f;
    for (const Photo& p : scene.photos) farthest = std::max(farthest, glm::distance(p.eye(), middle));
    const float scale = radius / farthest;
    const glm::vec3 side = glm::normalize(std::abs(up.x) < 0.9f ? glm::cross(glm::vec3(1, 0, 0), up) : glm::cross(glm::vec3(0, 0, 1), up));
    const glm::mat3 turn = glm::transpose(glm::mat3(glm::cross(up, side), up, side));
    for (Photo& p : scene.photos) {
        p.translation = scale * (p.translation + p.rotation * middle);
        p.rotation = p.rotation * glm::transpose(turn);
    }
    for (glm::vec3& p : scene.points) p = scale * (turn * (p - middle));
}

/// The point that the cameras look at: the one closest to all lines through the middles of the photos.
inline glm::vec3 lookedAt(const Scene& scene) {
    // Lines that are almost parallel say little about the distance; the points found then decide.
    glm::vec3 middle(0);
    for (const glm::vec3& p : scene.points) middle += p / float(scene.points.size());
    glm::mat3 sum(0.02f * float(scene.photos.size()));
    glm::vec3 right = sum * middle;
    for (const Photo& p : scene.photos) {
        const glm::vec3 forward(p.rotation[0].z, p.rotation[1].z, p.rotation[2].z);
        const glm::mat3 across = glm::mat3(1) - glm::outerProduct(forward, forward);
        sum += across;
        right += across * p.eye();
    }
    return glm::inverse(sum) * right;
}

} // namespace splat
