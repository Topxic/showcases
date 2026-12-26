#pragma once

#include "Colmap.h"
#include "PrefixSum.h"
#include "Sort.h"
#include "Splats.h"

#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace splat {

/// For every point, how far its three nearest neighbours are, on average.
std::vector<float> spacing(const std::vector<glm::vec3>& points);

struct Training {
    int steps = 7000;
    uint32_t gaussians = 200000; // the memory for them is taken at the start
    int shDegree = 2;
    float half = 0;              // part of the steps, at the start, with photos of half the size
    float structure = 0.2f;      // weight of the structural difference (SSIM) in the loss
    float faintest = 1 / 255.f;  // opacity that is still drawn
    uint32_t seed = 1;
    glm::vec3 background{0};
};

/// Fits Gaussians to photos (Kerbl et al. 2023), in compute shaders. Each step draws one photo's view tile by tile,
/// follows the loss back to the numbers behind the picture with slopes worked out by hand, and moves them a
/// little. The number of Gaussians is fixed: those that fade are moved to where others are busy
/// (Kheradmand et al. 2024).
class Trainer {
public:
    Trainer(plr::rhi::Device& device, std::string shaders, const Scene& scene, const Training& training)
        : device_(device), shaders_(std::move(shaders)), scene_(scene), training_(training), random_(training.seed) {
        if (scene.photos.empty()) throw std::runtime_error("There are no photos to train on");
        training_.gaussians = std::min(training.gaussians, Sort::kMost);
        stride_ = 15 + 3 * shCoefficients(training.shDegree);
        for (const Photo& p : scene.photos) largest_ = glm::max(largest_, p.size);
        extent_ = 1e-3f;
        glm::vec3 middle(0);
        for (const Photo& p : scene.photos) middle += p.eye() / float(scene.photos.size());
        for (const Photo& p : scene.photos) extent_ = std::max(extent_, 1.1f * glm::distance(p.eye(), middle));
        if (halfSteps() > 0)
            for (const Photo& p : scene.photos) halves_.push_back(p.half());
        build();
        begin();
    }

    int steps() const { return step_; }
    bool finished() const { return step_ >= training_.steps && !waiting_; }
    uint32_t count() const { return count_; }
    /// Whether numbers are on their way to the CPU for the trainer itself. It must not be destroyed until they arrive.
    bool waiting() const { return waiting_; }

    /// One photo. Does nothing while the numbers are on their way to or from the CPU, which Device::poll() ends.
    bool step() {
        if (waiting_ || step_ >= training_.steps) return false;
        if (next_ == order_.size()) {
            order_.resize(scene_.photos.size());
            std::iota(order_.begin(), order_.end(), 0u);
            std::shuffle(order_.begin(), order_.end(), random_);
            next_ = 0;
        }
        const Photo& photo = (step_ < halfSteps() ? halves_ : scene_.photos)[order_[next_++]];
        ++step_;
        device_.writeBuffer(*photo_, 0, std::as_bytes(std::span(photo.pixels)));
        writeStep(photo);
        auto encoder = device_.createCommandEncoder();
        auto pass = encoder->beginComputePass();
        record(*pass, photo.size, Part::Update);
        pass->end();
        device_.submit(*encoder);
        if (step_ % kReview == 0 && step_ >= training_.steps / 20 && step_ <= training_.steps * 17 / 20) review();
        return true;
    }

    /// Draws what the camera of a photo sees now, without learning from it: r, g, b and what is left of the light.
    void draw(const Photo& camera, std::function<void(std::span<const glm::vec4>)> done) {
        writeStep(camera);
        auto encoder = device_.createCommandEncoder();
        auto pass = encoder->beginComputePass();
        record(*pass, camera.size, Part::Render);
        pass->end();
        device_.submit(*encoder);
        device_.readBufferAsync(*picture_, 0, uint64_t(camera.size.x) * camera.size.y * sizeof(glm::vec4),
                                [done = std::move(done)](std::span<const std::byte> bytes) {
                                    done({reinterpret_cast<const glm::vec4*>(bytes.data()), bytes.size() / sizeof(glm::vec4)});
                                });
    }

    /// The Gaussians as they are now, without those too faint to see.
    void read(std::function<void(Cloud)> done) {
        device_.readBufferAsync(*numbers_, 0, uint64_t(count_) * uint64_t(stride_) * 4,
                                [this, done = std::move(done)](std::span<const std::byte> bytes) {
                                    std::vector<float> n(bytes.size() / 4);
                                    std::memcpy(n.data(), bytes.data(), bytes.size());
                                    done(cloudOf(n));
                                });
    }

    /// Replaces the Gaussians, for example with those from a file. Of the same degree, and not more than fit.
    void write(const Cloud& cloud) {
        if (cloud.shDegree != training_.shDegree || cloud.size() > training_.gaussians)
            throw std::runtime_error("These Gaussians do not fit the training");
        count_ = uint32_t(cloud.size());
        std::vector<float> n(size_t(count_) * size_t(stride_), 0.f);
        const size_t coefficients = size_t(shCoefficients(cloud.shDegree));
        for (size_t i = 0; i < cloud.size(); ++i) {
            float* g = &n[i * size_t(stride_)];
            for (int k = 0; k < 3; ++k) {
                g[k] = cloud.positions[i][k];
                g[3 + k] = cloud.logScales[i][k];
                g[11 + k] = cloud.colors[i][k];
                for (size_t s = 0; s < coefficients; ++s) g[14 + 3 * s + size_t(k)] = cloud.sh[i * coefficients + s][k];
            }
            for (int k = 0; k < 4; ++k) g[6 + k] = cloud.rotations[i][k];
            g[10] = logit(std::clamp(cloud.opacities[i], 1e-4f, 0.999f));
            g[stride_ - 1] = 1; // the running means begin anew
        }
        device_.writeBuffer(*numbers_, 0, std::as_bytes(std::span(n)));
        step_ = training_.steps; // all degrees of the colour
    }

    /// What a step consists of, in this order.
    enum class Part { Project, Pairs, SortPairs, Render, Compare, Slopes, Update };

    /// Does the work of a step up to `last`, to measure how long it takes. Only for when the training is over.
    void rehearse(Part last) {
        const Photo& photo = scene_.photos.front();
        writeStep(photo);
        auto encoder = device_.createCommandEncoder();
        auto pass = encoder->beginComputePass();
        record(*pass, photo.size, last);
        pass->end();
        device_.submit(*encoder);
    }

    /// Pairs of a Gaussian and a tile in the last picture; more than kMostPairs do not fit.
    plr::rhi::Buffer& pairCount() { return offsets_->total(); }
    static constexpr uint32_t kMostPairs = Sort::kMost;

private:
    friend struct TrainerTest;
    static constexpr int kReview = 100; // steps between looking for Gaussians that are not needed
    static constexpr float kFaded = 0.005f;
    static constexpr uint32_t kTile = 16, kSlopes = 9; // as in the shaders

    struct StepBlock { // shaders/train/step.glsl
        glm::vec4 right, down, forward, lens;
        glm::ivec4 size, splats;
        glm::vec4 depth, background, rates, colorRates, pull;
        glm::uvec4 seed;
    };

    /// A shader with its buffers: the step's numbers at binding 0, then `buffers` from 1 on.
    struct Program {
        std::unique_ptr<plr::rhi::BindGroupLayout> layout;
        std::unique_ptr<plr::rhi::BindGroup> group;
        std::unique_ptr<plr::shader::ReloadableComputePipeline> pipeline;
    };
    struct Use {
        plr::rhi::Buffer* buffer;
        plr::rhi::BindingType type;
    };
    static Use in(plr::rhi::Buffer& b) { return {&b, plr::rhi::BindingType::ReadOnlyStorageBuffer}; }
    static Use out(plr::rhi::Buffer& b) { return {&b, plr::rhi::BindingType::StorageBuffer}; }

    Program program(const char* name, const std::vector<Use>& buffers) {
        using namespace plr;
        rhi::BindGroupLayoutDesc layout;
        rhi::BindGroupDesc group;
        layout.entries = {{0, rhi::BindingType::UniformBuffer, rhi::ShaderStage::Compute}};
        group.entries = {{0, stepBlock_.get()}};
        for (const Use& u : buffers) {
            layout.entries.push_back({uint32_t(layout.entries.size()), u.type, rhi::ShaderStage::Compute});
            group.entries.push_back({uint32_t(group.entries.size()), u.buffer});
        }
        Program p;
        p.layout = device_.createBindGroupLayout(layout);
        group.layout = p.layout.get();
        p.group = device_.createBindGroup(group);
        const std::string dir = shaders_ + "train/";
        p.pipeline = std::make_unique<shader::ReloadableComputePipeline>(
            device_, dir + name, std::vector<std::filesystem::path>{dir}, std::vector<rhi::BindGroupLayout*>{p.layout.get()});
        return p;
    }

    static void run(plr::rhi::ComputePass& pass, Program& p, uint32_t x, uint32_t y = 1) {
        pass.setPipeline(p.pipeline->pipeline());
        pass.setBindGroup(0, *p.group);
        pass.dispatch(x, y);
    }

    void build() {
        using namespace plr;
        using rhi::BufferUsage;
        const auto storage = [&](uint64_t words, const char* label) {
            return device_.createBuffer({words * 4, BufferUsage::Storage | BufferUsage::CopyDst | BufferUsage::CopySrc, label});
        };
        const uint32_t most = training_.gaussians;
        const uint64_t pixels = uint64_t(largest_.x) * largest_.y;
        const uint32_t tiles = ((largest_.x + kTile - 1) / kTile) * ((largest_.y + kTile - 1) / kTile);
        stepBlock_ = device_.createBuffer({sizeof(StepBlock), BufferUsage::Uniform | BufferUsage::CopyDst, "training step"});
        numbers_ = storage(uint64_t(most) * stride_, "gaussians");
        means_ = storage(uint64_t(most) * stride_ * 2, "running means");
        ellipses_ = storage(uint64_t(most) * 12, "ellipses");
        starts_ = storage(uint64_t(most) * 2, "pairs of a gaussian");
        owners_ = storage(kMostPairs, "gaussian of a pair");
        slopes_ = storage(uint64_t(kMostPairs) * kSlopes, "slopes of a pair");
        ranges_ = storage(tiles + 1, "pairs of a tile");
        picture_ = storage(pixels * 4, "picture");
        photo_ = storage(pixels, "photo");
        wanted_ = storage(pixels * 4, "slopes of the picture");
        moments_[0] = storage(pixels * 16, "moments");
        moments_[1] = storage(pixels * 16, "moments");
        groups_ = device_.createBuffer({48, BufferUsage::Storage | BufferUsage::Indirect, "groups for the pairs"});

        byDepth_ = std::make_unique<Sort>(device_, shaders_, most);
        byTile_ = std::make_unique<Sort>(device_, shaders_, kMostPairs, tiles <= 256 ? 8 : tiles <= 4096 ? 12 : 16);
        offsets_ = std::make_unique<PrefixSum>(device_, shaders_, most);

        rhi::Buffer &order = byDepth_->sortedValues(), &pairs = byTile_->sortedValues();
        project_ = program("project.comp", {in(*numbers_), out(*ellipses_), out(byDepth_->keys()), out(byDepth_->values())});
        countTiles_ = program("count.comp", {in(*ellipses_), in(order), out(offsets_->data())});
        expand_ = program("expand.comp", {in(*ellipses_), in(order), in(offsets_->data()), out(byTile_->keys()),
                                          out(byTile_->values()), out(*owners_), out(*starts_)});
        size_ = program("size.comp", {in(offsets_->total()), out(byTile_->size()), out(*groups_)});
        findRanges_ = program("ranges.comp", {in(byTile_->sortedKeys()), in(byTile_->size()), out(*ranges_)});
        render_ = program("render.comp", {in(*ellipses_), in(pairs), in(*owners_), in(*ranges_), out(*picture_)});
        makeMoments_ = program("moments.comp", {in(*picture_), in(*photo_), out(*moments_[0])});
        structure_ = program("structure.comp", {in(*moments_[0]), out(*moments_[1])});
        for (int i = 0; i < 4; ++i) { // across and down, for the moments and then for the slopes of the similarity
            const int32_t block[4] = {i % 2 == 0, i % 2, i < 2 ? 4 : 3, 0};
            blurBlock_[i] = device_.createBuffer({16, BufferUsage::Uniform | BufferUsage::CopyDst, "blur"});
            device_.writeBuffer(*blurBlock_[i], 0, std::as_bytes(std::span(block)));
            const int from = (i == 1 || i == 2) ? 1 : 0;
            blur_[i] = program("blur.comp", {in(*moments_[from]), out(*moments_[1 - from]),
                                             {blurBlock_[i].get(), rhi::BindingType::UniformBuffer}});
        }
        loss_ = program("loss.comp", {in(*picture_), in(*photo_), in(*moments_[1]), out(*wanted_)});
        backward_ = program("backward.comp", {in(*ellipses_), in(pairs), in(*owners_), in(*ranges_), in(*picture_),
                                              in(*wanted_), out(*slopes_)});
        update_ = program("update.comp", {out(*numbers_), out(*means_), in(*slopes_), in(*starts_)});
    }

    /// A Gaussian on each point, or on some of them if there are too many.
    void begin() {
        std::vector<uint32_t> chosen(scene_.points.size());
        std::iota(chosen.begin(), chosen.end(), 0u);
        std::shuffle(chosen.begin(), chosen.end(), random_);
        chosen.resize(std::min<size_t>(chosen.size(), training_.gaussians));
        std::vector<glm::vec3> points;
        for (const uint32_t i : chosen) points.push_back(scene_.points[i]);
        const std::vector<float> apart = spacing(points);
        count_ = uint32_t(points.size());
        std::vector<float> n(size_t(count_) * stride_, 0.f);
        for (size_t i = 0; i < count_; ++i) {
            float* g = &n[i * stride_];
            const glm::vec3 color = (scene_.colors[chosen[i]] - 0.5f) / kC0;
            for (int k = 0; k < 3; ++k) {
                g[k] = points[i][k];
                g[3 + k] = std::log(std::clamp(0.5f * apart[i], 1e-5f * extent_, 0.1f * extent_));
                g[11 + k] = color[k];
            }
            g[9] = 1;
            g[10] = logit(0.3f);
            g[stride_ - 1] = 1;
        }
        device_.writeBuffer(*numbers_, 0, std::as_bytes(std::span(n)));
    }

    void writeStep(const Photo& photo) {
        const float done = float(step_) / float(training_.steps);
        const float nearest = 0.01f * extent_, farthest = 1000 * extent_;
        const glm::mat3 axes = glm::transpose(photo.rotation);
        const float rate = 1.6e-4f * extent_ * std::pow(0.01f, done);
        const uint32_t across = (photo.size.x + kTile - 1) / kTile, down = (photo.size.y + kTile - 1) / kTile;
        const float n = float(std::max(count_, 1u));
        StepBlock b;
        b.right = {axes[0], photo.translation.x};
        b.down = {axes[1], photo.translation.y};
        b.forward = {axes[2], photo.translation.z};
        b.lens = {photo.focal, photo.centre};
        b.size = {photo.size, across, across * down};
        // View-dependent colour comes in degree by degree, once the plain colour is roughly right.
        b.splats = {count_, stride_, std::min(training_.shDegree, int(10 * done)), kMostPairs};
        b.depth = {nearest, 65534 / std::log(farthest / nearest), training_.faintest, 0};
        b.background = {training_.background, training_.structure};
        b.rates = {rate, 0.005f, 0.001f, 0.05f};
        b.colorRates = {0.0025f, 0.0025f / 20, 1 / (1 - std::pow(0.9f, float(std::max(step_, 1)))),
                        1 / (1 - std::pow(0.999f, float(std::max(step_, 1))))};
        b.pull = {1 / (3.f * float(photo.size.x * photo.size.y)), 0.01f / n, 0.01f / (3 * n), 5e5f * rate};
        b.seed = {training_.seed * 7919u + uint32_t(step_), 0, 0, 0};
        device_.writeBuffer(*stepBlock_, 0, std::as_bytes(std::span(&b, 1)));
    }

    int halfSteps() const { return int(training_.half * float(training_.steps)); }

    void record(plr::rhi::ComputePass& pass, glm::uvec2 size, Part last) {
        const uint32_t groups = (training_.gaussians + 63) / 64, row = (size.x + 63) / 64, column = (size.y + 63) / 64;
        const uint32_t across = (size.x + kTile - 1) / kTile, down = (size.y + kTile - 1) / kTile;
        run(pass, project_, groups);
        byDepth_->record(pass);
        if (last == Part::Project) return;
        run(pass, countTiles_, groups);
        offsets_->record(pass);
        run(pass, expand_, groups);
        run(pass, size_, 1);
        if (last == Part::Pairs) return;
        byTile_->recordIndirect(pass, *groups_);
        run(pass, findRanges_, (across * down + 64) / 64);
        if (last == Part::SortPairs) return;
        run(pass, render_, across, down);
        if (last == Part::Render) return;
        run(pass, makeMoments_, row, size.y);
        run(pass, blur_[0], row, size.y);
        run(pass, blur_[1], column, size.x);
        run(pass, structure_, row, size.y);
        run(pass, blur_[2], row, size.y);
        run(pass, blur_[3], column, size.x);
        run(pass, loss_, row, size.y);
        if (last == Part::Compare) return;
        run(pass, backward_, across, down);
        if (last == Part::Slopes) return;
        run(pass, update_, (count_ + 63) / 64);
    }

    void review() {
        waiting_ = true;
        device_.readBufferAsync(*numbers_, 0, uint64_t(count_) * uint64_t(stride_) * 4, [this](std::span<const std::byte> bytes) {
            std::vector<float> n(bytes.size() / 4);
            std::memcpy(n.data(), bytes.data(), bytes.size());
            relocate(n);
            device_.writeBuffer(*numbers_, 0, std::as_bytes(std::span(n)));
            waiting_ = false;
        });
    }

    /// Faded Gaussians, and new ones until there are as many as wanted, become copies of others: the more opaque one
    /// is, the more likely. All copies together look like the original did.
    void relocate(std::vector<float>& n) {
        std::vector<uint32_t> places;
        std::vector<double> chance(count_);
        for (uint32_t i = 0; i < count_; ++i) {
            const float o = opacity(n[size_t(i) * stride_ + 10]);
            if (o > kFaded && std::isfinite(o)) chance[i] = o;
            else places.push_back(i);
        }
        if (places.size() == count_) return;
        // Enough growth to be complete halfway through.
        const int reviews = std::max(1, (training_.steps / 2 - step_) / kReview + 1);
        const double growth = std::pow(double(training_.gaussians) / count_, 1.0 / reviews);
        const uint32_t grown = std::min(training_.gaussians, uint32_t(std::ceil(count_ * std::max(growth, 1.05))));
        for (uint32_t i = count_; i < grown; ++i) places.push_back(i);
        n.resize(size_t(grown) * stride_, 0.f);

        std::discrete_distribution<uint32_t> pick(chance.begin(), chance.end());
        std::vector<uint32_t> copies(count_, 0), from(places.size());
        for (uint32_t& f : from) ++copies[f = pick(random_)];
        for (uint32_t i = 0; i < count_; ++i)
            if (copies[i] > 0) share(&n[size_t(i) * stride_], int(std::min(copies[i], 50u)) + 1);
        for (size_t k = 0; k < places.size(); ++k)
            std::copy_n(&n[size_t(from[k]) * stride_], stride_, &n[size_t(places[k]) * stride_]);
        count_ = grown;
    }

    /// What `parts` Gaussians in the same place need, each, to look like this one (Kheradmand et al. 2024, eq. 9).
    void share(float* g, int parts) const {
        const double o = opacity(g[10]);
        const double part = 1 - std::pow(1 - o, 1.0 / parts);
        double sum = 0;
        for (int i = 1; i <= parts; ++i) {
            double term = part, choose = 1;
            for (int k = 0; k < i; ++k) {
                sum += choose * term / std::sqrt(double(k + 1));
                term *= -part;
                choose *= double(i - 1 - k) / double(k + 1);
            }
        }
        const float smaller = float(std::log(std::clamp(o / sum, 0.1, 1.0)));
        for (int k = 0; k < 3; ++k) g[3 + k] += smaller;
        g[10] = logit(float(std::clamp(part, 0.005 + 1e-4, 0.999)));
        g[stride_ - 1] = 1; // the running means begin anew
    }

    Cloud cloudOf(const std::vector<float>& n) const {
        Cloud c;
        c.shDegree = training_.shDegree;
        for (size_t at = 0; at + stride_ <= n.size(); at += size_t(stride_)) {
            const float* g = &n[at];
            const float o = opacity(g[10]);
            const glm::vec3 position(g[0], g[1], g[2]);
            if (!(o > kFaded) || !std::isfinite(glm::dot(position, position))) continue;
            c.positions.push_back(position);
            c.logScales.push_back({g[3], g[4], g[5]});
            c.rotations.push_back(glm::normalize(glm::vec4(g[6], g[7], g[8], g[9])));
            c.opacities.push_back(o);
            c.colors.push_back({g[11], g[12], g[13]});
            for (int s = 0; s < shCoefficients(c.shDegree); ++s) c.sh.push_back({g[14 + 3 * s], g[15 + 3 * s], g[16 + 3 * s]});
        }
        return c;
    }

    static float opacity(float x) { return 1 / (1 + std::exp(-x)); }
    static float logit(float o) { return std::log(o / (1 - o)); }

    plr::rhi::Device& device_;
    std::string shaders_;
    const Scene& scene_;
    Training training_;
    std::mt19937 random_;
    int stride_ = 0, step_ = 0;
    uint32_t count_ = 0;
    glm::uvec2 largest_{0};
    float extent_ = 1; // how far the cameras are apart
    bool waiting_ = false;
    std::vector<Photo> halves_;   // the photos in half the size
    std::vector<uint32_t> order_; // of the photos
    size_t next_ = 0;

    std::unique_ptr<plr::rhi::Buffer> stepBlock_, numbers_, means_, ellipses_, starts_, owners_, slopes_, ranges_, picture_,
        photo_, wanted_, moments_[2], groups_, blurBlock_[4];
    std::unique_ptr<Sort> byDepth_, byTile_;
    std::unique_ptr<PrefixSum> offsets_;
    Program project_, countTiles_, expand_, size_, findRanges_, render_, makeMoments_, blur_[4], structure_, loss_, backward_,
        update_;
};

inline std::vector<float> spacing(const std::vector<glm::vec3>& points) {
    // A k-d tree without nodes: the middle of every range splits it along the axis on which it is longest.
    std::vector<uint32_t> order(points.size());
    std::vector<uint8_t> axes(points.size(), 0);
    std::iota(order.begin(), order.end(), 0u);
    const std::function<void(size_t, size_t)> split = [&](size_t a, size_t b) {
        if (b - a < 2) return;
        glm::vec3 low(points[order[a]]), high(low);
        for (size_t i = a; i < b; ++i) low = glm::min(low, points[order[i]]), high = glm::max(high, points[order[i]]);
        const glm::vec3 size = high - low;
        const int axis = size.x > size.y ? (size.x > size.z ? 0 : 2) : (size.y > size.z ? 1 : 2);
        const size_t m = (a + b) / 2;
        std::nth_element(order.begin() + std::ptrdiff_t(a), order.begin() + std::ptrdiff_t(m), order.begin() + std::ptrdiff_t(b),
                         [&](uint32_t i, uint32_t j) { return points[i][axis] < points[j][axis]; });
        axes[m] = uint8_t(axis);
        split(a, m);
        split(m + 1, b);
    };
    split(0, points.size());

    std::vector<float> result(points.size());
    for (uint32_t i = 0; i < points.size(); ++i) {
        std::array<float, 3> best;
        best.fill(1e30f);
        const glm::vec3 p = points[i];
        const std::function<void(size_t, size_t)> search = [&](size_t a, size_t b) {
            if (a >= b) return;
            const size_t m = (a + b) / 2;
            const glm::vec3 d = points[order[m]] - p;
            const float d2 = glm::dot(d, d);
            if (order[m] != i && d2 < best[2]) {
                best[2] = d2;
                std::sort(best.begin(), best.end());
            }
            const float side = d[axes[m]];
            const bool left = side > 0;
            left ? search(a, m) : search(m + 1, b);
            if (side * side < best[2]) left ? search(m + 1, b) : search(a, m);
        };
        search(0, points.size());
        float sum = 0;
        int found = 0;
        for (const float b : best)
            if (b < 1e30f) sum += std::sqrt(b), ++found;
        result[i] = found > 0 ? sum / float(found) : 1.f;
    }
    return result;
}

} // namespace splat
