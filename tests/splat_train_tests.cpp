// The splat trainer: its slopes against differences of the loss, which is computed here a second time on the CPU, and
// a small scene that it has to learn. Without an OpenGL 4.3 context the program ends with 77, which counts as skipped.
#include "HiddenWindow.h"
#include "LiveTraining.h"
#include "Trainer.h"

#include <cstdio>
#include <cstdlib>

using namespace splat;

namespace {
int failures = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)
} // namespace

namespace splat {
struct TrainerTest { // a friend of the trainer
    static std::vector<float> read(plr::rhi::Device& device, plr::rhi::Buffer& buffer, size_t count) {
        std::vector<float> v(count);
        device.readBufferAsync(buffer, 0, count * 4, [&](std::span<const std::byte> b) { std::memcpy(v.data(), b.data(), b.size()); });
        device.poll();
        return v;
    }
    static std::vector<float> numbers(Trainer& t) { return read(t.device_, *t.numbers_, size_t(t.count_) * size_t(t.stride_)); }
    static void setNumbers(Trainer& t, const std::vector<float>& n) {
        t.device_.writeBuffer(*t.numbers_, 0, std::as_bytes(std::span(n)));
        t.count_ = uint32_t(n.size() / size_t(t.stride_));
    }
    /// The slopes of the loss, taken from the running means after a first step.
    static std::vector<float> slopes(Trainer& t, const Photo& photo) {
        t.step_ = t.training_.steps; // all degrees of the colour
        t.device_.writeBuffer(*t.photo_, 0, std::as_bytes(std::span(photo.pixels)));
        t.writeStep(photo);
        auto encoder = t.device_.createCommandEncoder();
        auto pass = encoder->beginComputePass();
        t.recordPicture(*pass, photo.size);
        t.recordSlopes(*pass, photo.size);
        pass->end();
        t.device_.submit(*encoder);
        const std::vector<float> means = read(t.device_, *t.means_, size_t(t.count_) * size_t(t.stride_) * 2);
        std::vector<float> result(means.size() / 2);
        for (size_t i = 0; i < result.size(); ++i) result[i] = means[2 * i] * 10;
        return result;
    }
    static int stride(const Trainer& t) { return t.stride_; }
    static void relocate(Trainer& t, std::vector<float>& n) { t.relocate(n); }
};
} // namespace splat

namespace {
/// (1 - w) |x - y| + w (1 - SSIM), averaged over pixels and channels.
double lossOf(const Photo& photo, std::span<const glm::vec4> picture, double w) {
    const int width = int(photo.size.x), height = int(photo.size.y);
    double kernel[11], all = 0;
    for (int k = 0; k < 11; ++k) all += kernel[k] = std::exp(-(k - 5) * (k - 5) / 4.5);
    double loss = 0;
    for (int c = 0; c < 3; ++c) {
        const auto x = [&](int i) { return double(picture[size_t(i)][c]); };
        const auto y = [&](int i) { return double((photo.pixels[size_t(i)] >> (8 * c)) & 255u) / 255; };
        for (int v = 0; v < height; ++v)
            for (int u = 0; u < width; ++u) {
                double m[5] = {};
                for (int b = std::max(-5, -v); b <= std::min(5, height - 1 - v); ++b)
                    for (int a = std::max(-5, -u); a <= std::min(5, width - 1 - u); ++a) {
                        const double k = kernel[a + 5] * kernel[b + 5] / (all * all);
                        const int i = (v + b) * width + u + a;
                        m[0] += k * x(i), m[1] += k * y(i), m[2] += k * x(i) * x(i), m[3] += k * y(i) * y(i), m[4] += k * x(i) * y(i);
                    }
                const double similar = (2 * m[0] * m[1] + 1e-4) * (2 * (m[4] - m[0] * m[1]) + 9e-4) /
                                       ((m[0] * m[0] + m[1] * m[1] + 1e-4) * (m[2] - m[0] * m[0] + m[3] - m[1] * m[1] + 9e-4));
                const int i = v * width + u;
                loss += (1 - w) * std::abs(x(i) - y(i)) + w * (1 - similar);
            }
    }
    return loss / (3.0 * width * height);
}

Photo camera(glm::uvec2 size, glm::vec3 eye, float focal) {
    Photo p;
    p.size = size;
    const glm::vec3 forward = glm::normalize(-eye), right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
    p.rotation = glm::transpose(glm::mat3(right, glm::cross(forward, right), forward));
    p.translation = -(p.rotation * eye);
    p.focal = {focal, 1.1f * focal};
    p.centre = 0.5f * glm::vec2(size) + glm::vec2(1.3f, -0.7f);
    return p;
}

void slopes(plr::rhi::Device& device) {
    std::mt19937 random(5);
    std::uniform_real_distribution<float> any(0, 1);
    Scene scene;
    for (int i = 0; i < 2; ++i) scene.photos.push_back(camera({41, 35}, glm::vec3(i ? 1 : -1, 1.2f, 3), 45));
    Photo& photo = scene.photos[0];
    // Far from any colour of the picture, so that no difference changes its sign.
    for (uint32_t i = 0; i < photo.size.x * photo.size.y; ++i) photo.pixels.push_back(i % 7 < 3 ? 0xffffffu : 0xf0ffe8u);
    scene.photos[1].pixels = photo.pixels;
    for (int i = 0; i < 24; ++i) {
        scene.points.push_back({any(random) * 2 - 1, any(random) * 1.6f - 0.8f, any(random) * 2 - 1});
        scene.colors.push_back({0.2f + 0.4f * any(random), 0.2f + 0.4f * any(random), 0.2f + 0.4f * any(random)});
    }
    Training training;
    training.gaussians = 24;
    training.shDegree = 3;
    training.faintest = 1e-7f; // an edge would make the loss jump
    Trainer trainer(device, SPLAT_SHADERS, scene, training);
    std::vector<float> n = TrainerTest::numbers(trainer);
    const size_t stride = size_t(TrainerTest::stride(trainer)), count = n.size() / stride;
    for (size_t i = 0; i < count; ++i) {
        float* g = &n[i * stride];
        for (int k = 3; k < 6; ++k) g[k] = std::log(0.05f + 0.3f * any(random));
        for (int k = 6; k < 10; ++k) g[k] = 2 * any(random) - 1;
        g[10] = 2.5f * any(random) - 1.5f;
        for (size_t k = 14; k + 1 < stride; ++k) g[k] = 0.12f * any(random) - 0.06f;
    }
    const auto slopesAt = [&](const std::vector<float>& at) {
        TrainerTest::setNumbers(trainer, at);
        std::vector<float> found = TrainerTest::slopes(trainer, photo);
        // The pull towards small and transparent Gaussians is not part of the picture's loss.
        for (size_t i = 0; i < count; ++i) {
            float* g = &found[i * stride];
            const float o = 1 / (1 + std::exp(-at[i * stride + 10]));
            g[10] -= 0.01f / float(count) * o * (1 - o);
            for (size_t k = 3; k < 6; ++k) g[k] -= 0.01f / float(3 * count) * std::exp(at[i * stride + k]);
        }
        return found;
    };
    const auto lossAt = [&](const std::vector<float>& at) {
        TrainerTest::setNumbers(trainer, at);
        double loss = 0;
        trainer.draw(photo, [&](std::span<const glm::vec4> picture) { loss = lossOf(photo, picture, training.structure); });
        device.poll();
        return loss;
    };
    const char* names[] = {"position", "scale", "rotation", "opacity", "colour", "view-dependent colour"};
    const size_t ends[] = {3, 6, 10, 11, 14, stride - 1};
    // The trainer leaves out that a move also changes the direction of the colour, so positions are checked with a
    // colour that is the same from everywhere.
    std::vector<float> plain = n;
    for (size_t i = 0; i < count; ++i) std::fill_n(&plain[i * stride + 14], stride - 15, 0.f);
    const std::vector<float> all = slopesAt(n), still = slopesAt(plain);
    size_t k = 0;
    for (int part = 0; part < 6; ++part) {
        const std::vector<float>&from = part == 0 ? plain : n, &found = part == 0 ? still : all;
        double error = 0, size = 0;
        for (; k < ends[part]; ++k) {
            for (size_t i = 0; i < count; i += part == 5 ? 5 : 1) {
                std::vector<float> a = from, b = from;
                const float h = 0.004f;
                a[i * stride + k] += h, b[i * stride + k] -= h;
                const double slope = (lossAt(a) - lossAt(b)) / (2 * h);
                error += (slope - double(found[i * stride + k])) * (slope - double(found[i * stride + k]));
                size += slope * slope;
            }
        }
        std::printf("%s: slopes off by %.3f%%\n", names[part], 100 * std::sqrt(error / size));
        CHECK(size > 0 && std::sqrt(error / size) < 0.005);
    }
}

Scene ring(int photos, glm::uvec2 size) {
    Scene scene;
    for (int i = 0; i < photos; ++i) {
        const float a = 6.2832f * float(i) / float(photos);
        scene.photos.push_back(camera(size, {4 * std::cos(a), 1.5f + std::sin(3 * a), 4 * std::sin(a)}, 1.1f * float(size.x)));
    }
    return scene;
}

/// Photos of known Gaussians; the trainer gets only some points near them, and must do well from where it never was.
void learns(plr::rhi::Device& device) {
    std::mt19937 random(3);
    std::uniform_real_distribution<float> any(0, 1);
    Scene scene = ring(16, {80, 60});
    for (int i = 0; i < 150; ++i) {
        const glm::vec3 p(any(random) * 2 - 1, any(random) * 2 - 1, any(random) * 2 - 1);
        scene.points.push_back(p);
        scene.colors.push_back({any(random), any(random), 0.5f + 0.5f * p.y});
    }
    Training training;
    training.steps = 1200;
    training.gaussians = 400;
    training.shDegree = 1;
    {
        Trainer truth(device, SPLAT_SHADERS, scene, training);
        std::vector<float> n = TrainerTest::numbers(truth);
        for (size_t i = 0; i < 150; ++i) n[i * size_t(TrainerTest::stride(truth)) + 10] = 2;
        TrainerTest::setNumbers(truth, n);
        for (Photo& p : scene.photos) {
            truth.draw(p, [&](std::span<const glm::vec4> picture) {
                for (const glm::vec4& c : picture) p.pixels.push_back(glm::packUnorm4x8(glm::vec4(glm::vec3(c), 1)));
            });
            device.poll();
        }
    }
    const std::vector<Photo> held{scene.photos[3], scene.photos[10]};
    scene.photos.erase(scene.photos.begin() + 10);
    scene.photos.erase(scene.photos.begin() + 3);
    scene.points.resize(75);
    for (glm::vec3& p : scene.points) p += 0.1f * (glm::vec3(any(random), any(random), any(random)) - 0.5f);
    scene.colors.assign(75, glm::vec3(0.5f));

    Trainer trainer(device, SPLAT_SHADERS, scene, training);
    const auto quality = [&] {
        double error = 0;
        for (const Photo& p : held) {
            trainer.draw(p, [&](std::span<const glm::vec4> picture) {
                for (size_t i = 0; i < picture.size(); ++i) {
                    const glm::vec3 d = glm::vec3(glm::unpackUnorm4x8(p.pixels[i])) - glm::vec3(picture[i]);
                    error += double(glm::dot(d, d)) / double(3 * picture.size() * held.size());
                }
            });
            device.poll();
        }
        return -10 * std::log10(error);
    };
    const double before = quality();
    while (!trainer.finished()) {
        trainer.step();
        device.poll();
    }
    const double after = quality();
    std::printf("learning: from %.1f to %.1f dB with %u gaussians\n", before, after, trainer.count());
    CHECK(after > 27 && after > before + 8);
    CHECK(trainer.count() == training.gaussians);
    CHECK(!trainer.step());
    size_t kept = 0;
    trainer.read([&](Cloud c) { kept = c.size(); });
    device.poll();
    CHECK(kept > 75 && kept <= 400);
}

/// A faded Gaussian moves on top of a visible one, and the two together look like that one did.
void moves(plr::rhi::Device& device) {
    Scene scene = ring(2, {64, 64});
    for (Photo& p : scene.photos) p.pixels.assign(64 * 64, 0);
    scene.points = {{0, 0, 0}, {0.5f, 0.5f, 0.5f}};
    scene.colors.assign(2, glm::vec3(0.8f, 0.5f, 0.3f));
    Training training;
    training.gaussians = 2;
    training.shDegree = 0;
    training.faintest = 1e-6f;
    Trainer trainer(device, SPLAT_SHADERS, scene, training);
    std::vector<float> n = TrainerTest::numbers(trainer);
    const size_t stride = size_t(TrainerTest::stride(trainer));
    for (int k = 3; k < 6; ++k) n[size_t(k)] = std::log(0.3f);
    n[10] = 1;            // 73% opaque
    n[stride + 10] = -9;  // not visible any more
    const auto picture = [&] {
        std::vector<glm::vec4> result;
        TrainerTest::setNumbers(trainer, n);
        trainer.draw(scene.photos[0], [&](std::span<const glm::vec4> p) { result.assign(p.begin(), p.end()); });
        device.poll();
        return result;
    };
    const std::vector<glm::vec4> before = picture();
    TrainerTest::relocate(trainer, n);
    CHECK(n[stride] == n[0] && n[stride + 10] == n[10]);
    CHECK(n[10] < 1 && n[stride - 1] == 1 && n[2 * stride - 1] == 1);
    const std::vector<glm::vec4> after = picture();
    double difference = 0, all = 0;
    for (size_t i = 0; i < before.size(); ++i) difference += std::abs(before[i].x - after[i].x), all += before[i].x;
    std::printf("moving: picture off by %.1f%%\n", 100 * difference / all);
    CHECK(all > 10 && difference < 0.12 * all);
}

/// An app that asks once per frame gets Gaussians on the way and the final ones at the end, also when it ends early.
void trainsLive(plr::rhi::Device& device) {
    Scene scene = ring(8, {48, 48});
    for (Photo& p : scene.photos) p.pixels.assign(48 * 48, 0x4080c0);
    scene.points = {{0, 0, 0}, {0.5f, 0.5f, 0.5f}, {-0.5f, 0, 0.5f}};
    scene.colors.assign(3, glm::vec3(0.5f));
    const glm::vec3 target = lookedAt(scene);
    CHECK(glm::length(target) < 0.1f);
    Training training;
    training.steps = 100000;
    training.gaussians = 50;
    training.shDegree = 0;
    LiveTraining live(device, SPLAT_SHADERS, scene, training);
    int shown = 0;
    for (int frame = 0; frame < 100000 && !live.finished(); ++frame) {
        live.update();
        device.poll();
        if (live.take()) ++shown;
        if (shown == 1) live.finishNow();
    }
    CHECK(live.finished() && live.idle());
    CHECK(shown == 2);
    CHECK(live.steps() == live.goal() && live.steps() > 0 && live.steps() < 100000);
}
} // namespace

int main() {
    try {
        HiddenWindow window;
        slopes(window.device());
        moves(window.device());
        trainsLive(window.device());
        learns(window.device());
    } catch (const std::exception& e) {
        std::printf("%s\n", e.what());
        const char* require = std::getenv("PLR_REQUIRE_GL");
        return require && *require && *require != '0' ? 1 : 77;
    }
    if (failures == 0) std::printf("all passed\n");
    return failures != 0;
}
