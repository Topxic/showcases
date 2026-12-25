#pragma once

#include "DepthOrder.h"
#include "Sort.h"
#include "Splats.h"

#include "plr/core/Camera.h"
#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"

#include <glm/gtc/quaternion.hpp>

#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace splat {

/// Draws Gaussians, blended from back to front. With compute shaders the GPU finds ellipses and order for each
/// frame; without (WebGL 2) the CPU sorts and the vertex shader does the rest.
class Viewer {
public:
    struct Options {
        float size = 1;   // of the splats
        int shDegree = 3; // of the view-dependent colour, at most
    };

    Viewer(plr::rhi::Device& device, std::string shaders, plr::rhi::Format format)
        : device_(device), shaders_(std::move(shaders)), compute_(device.features().compute) {
        using namespace plr;
        using S = rhi::ShaderStage;
        using T = rhi::BindingType;
        const std::vector<std::filesystem::path> includes{shaders_};
        view_ = device.createBuffer({sizeof(ViewBlock), rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "view"});
        rhi::RenderPipelineDesc draw;
        draw.colorFormats = {format};
        draw.blendEnabled = true;
        if (compute_) {
            rhi::BindGroupLayoutDesc project;
            project.entries = {{0, T::UniformBuffer, S::Compute}};
            for (uint32_t b = 1; b <= 7; ++b)
                project.entries.push_back({b, b <= 3 ? T::ReadOnlyStorageBuffer : T::StorageBuffer, S::Compute});
            projectLayout_ = device.createBindGroupLayout(project);
            project_ = std::make_unique<shader::ReloadableComputePipeline>(
                device, shaders_ + "project.comp", includes, std::vector<rhi::BindGroupLayout*>{projectLayout_.get()});
            drawLayout_ = device.createBindGroupLayout({{{0, T::UniformBuffer, S::Vertex},
                                                         {1, T::ReadOnlyStorageBuffer, S::Vertex},
                                                         {2, T::ReadOnlyStorageBuffer, S::Vertex},
                                                         {3, T::ReadOnlyStorageBuffer, S::Vertex}}});
        } else {
            rhi::BindGroupLayoutEntry texture{1, T::SampledTexture, S::Vertex};
            texture.filterable = false;
            drawLayout_ = device.createBindGroupLayout({{{0, T::UniformBuffer, S::Vertex}, texture}});
            draw.vertexBuffers = {{sizeof(float), /*perInstance=*/true, {{0, rhi::Format::R32Float, 0}}}};
        }
        draw.bindGroupLayouts = {drawLayout_.get()};
        draw_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders_ + (compute_ ? "splat.vert" : "webgl/splat.vert"), shaders_ + "splat.frag", includes, draw);
    }

    void show(const Packed& splats) {
        using namespace plr;
        if (splats.size() > Sort::kMost)
            throw std::runtime_error("This splat has more than " + std::to_string(Sort::kMost) + " Gaussians");
        count_ = uint32_t(splats.size());
        shDegree_ = splats.shDegree;
        positionStep_ = 1.f / float(1 << splats.fractionalBits);
        if (count_ == 0) return;
        findBounds(splats);
        if (compute_) fillBuffers(splats);
        else fillTexture(splats);
    }

    uint32_t count() const { return count_; }
    /// Where most of the Gaussians are: the middle, and the distance to it that nine in ten do not exceed.
    glm::vec3 middle() const { return middle_; }
    float radius() const { return radius_; }

    void update() { // hot reload
        if (project_) project_->update();
        draw_->update();
        if (sort_) sort_->update();
    }

    /// Call before beginning the render pass that draw() goes into.
    void prepare(plr::rhi::CommandEncoder& encoder, const plr::core::PerspectiveCamera& camera, glm::uvec2 size,
                 const Options& options) {
        if (count_ == 0) return;
        const glm::mat4 view = camera.viewMatrix(), projection = camera.projectionMatrix(float(size.x) / float(size.y));
        const float nearest = 0.01f * radius_;
        const float farthest = std::max(glm::distance(camera.eye(), middle_) + farthest_, 2 * nearest);
        const DepthKeys keys(nearest, farthest);
        ViewBlock block;
        block.view = view;
        block.projection = projection;
        block.eye = glm::vec4(camera.eye(), 0);
        block.screen = glm::vec4(size, 0.5f * float(size.x) * projection[0][0], 0.5f * float(size.y) * projection[1][1]);
        block.depth = {keys.nearest, keys.scale, options.size, positionStep_};
        block.splats = {int(count_), shDegree_, std::min(options.shDegree, shDegree_), 0};
        device_.writeBuffer(*view_, 0, std::as_bytes(std::span(&block, 1)));
        if (compute_) {
            auto pass = encoder.beginComputePass();
            pass->setPipeline(project_->pipeline());
            pass->setBindGroup(0, *projectGroup_);
            pass->dispatch((count_ + 63) / 64);
            sort_->record(*pass);
            pass->end();
        } else if (view != sortedFor_) {
            sortedFor_ = view;
            const glm::vec3 back(view[0].z, view[1].z, view[2].z);
            const std::vector<float>& order = order_->update(camera.eye(), back, keys);
            device_.writeBuffer(*orderBuffer_, 0, std::as_bytes(std::span(order)));
        }
    }

    void draw(plr::rhi::RenderPass& pass) {
        if (count_ == 0) return;
        pass.setPipeline(draw_->pipeline());
        pass.setBindGroup(0, *drawGroup_);
        if (!compute_) pass.setVertexBuffer(0, *orderBuffer_);
        pass.draw(6, count_);
    }

private:
    struct ViewBlock { // shaders/view.glsl
        glm::mat4 view, projection;
        glm::vec4 eye, screen, depth;
        glm::ivec4 splats;
    };

    void findBounds(const Packed& splats) {
        glm::dvec3 sum(0);
        for (size_t i = 0; i < splats.size(); ++i) sum += glm::dvec3(splats.position(i));
        middle_ = glm::vec3(sum / double(splats.size()));
        std::vector<float> distances;
        for (size_t i = 0; i < splats.size(); ++i) distances.push_back(glm::distance(splats.position(i), middle_));
        farthest_ = *std::max_element(distances.begin(), distances.end());
        const auto most = distances.begin() + std::ptrdiff_t(distances.size() * 9 / 10);
        std::nth_element(distances.begin(), most, distances.end());
        radius_ = std::max(*most, 1e-4f);
    }

    void fillBuffers(const Packed& splats) {
        using namespace plr;
        using rhi::BufferUsage;
        const auto filled = [&](std::span<const std::byte> bytes, const char* label) {
            auto b = device_.createBuffer({std::max<size_t>(bytes.size(), 16), BufferUsage::Storage | BufferUsage::CopyDst, label});
            if (!bytes.empty()) device_.writeBuffer(*b, 0, bytes);
            return b;
        };
        std::vector<uint8_t> sh = splats.sh;
        sh.resize((sh.size() + 3) / 4 * 4);
        geometry_ = filled(std::as_bytes(std::span(splats.geometry)), "splat geometry");
        colors_ = filled(std::as_bytes(std::span(splats.colors)), "splat colors");
        harmonics_ = filled(std::as_bytes(std::span(sh)), "splat harmonics");
        ellipses_ = device_.createBuffer({count_ * sizeof(glm::uvec4), BufferUsage::Storage, "splat ellipses"});
        shown_ = device_.createBuffer({count_ * sizeof(uint32_t), BufferUsage::Storage, "splat shown colors"});
        // A splat in training grows. Half as much again saves building the pipelines anew each time.
        if (!sort_ || sort_->capacity() < count_)
            sort_ = std::make_unique<Sort>(device_, shaders_, sort_ ? std::min(count_ + count_ / 2, Sort::kMost) : count_);
        sort_->resize(device_, count_);

        rhi::BindGroupDesc group;
        group.layout = projectLayout_.get();
        group.entries = {{0, view_.get()},     {1, geometry_.get()}, {2, colors_.get()},     {3, harmonics_.get()},
                         {4, ellipses_.get()}, {5, shown_.get()},    {6, &sort_->keys()}, {7, &sort_->values()}};
        projectGroup_ = device_.createBindGroup(group);
        group.layout = drawLayout_.get();
        group.entries = {{0, view_.get()}, {1, ellipses_.get()}, {2, shown_.get()}, {3, &sort_->sortedValues()}};
        drawGroup_ = device_.createBindGroup(group);
    }

    void fillTexture(const Packed& splats) {
        using namespace plr;
        constexpr uint32_t kTexels = 4, kPerRow = 512; // every WebGL 2 device has 2048 texels a row
        const uint32_t rows = (count_ + kPerRow - 1) / kPerRow;
        std::vector<glm::vec4> texels(size_t(rows) * kPerRow * kTexels, glm::vec4(0));
        for (size_t i = 0; i < splats.size(); ++i) {
            const glm::vec4 q = splats.rotation(i);
            const glm::vec3 size = glm::exp(splats.logScale(i)), p = splats.position(i);
            glm::mat3 shape = glm::mat3_cast(glm::quat(q.w, q.x, q.y, q.z));
            for (int k = 0; k < 3; ++k) shape[k] *= size[k];
            glm::vec4* t = &texels[i * kTexels];
            t[0] = {p, shape[0].x};
            t[1] = {shape[0].y, shape[0].z, shape[1].x, shape[1].y};
            t[2] = {shape[1].z, shape[2]};
            t[3] = glm::clamp(splats.color(i), 0.f, 1.f);
        }
        rhi::TextureDesc desc;
        desc.width = kPerRow * kTexels;
        desc.height = rows;
        desc.format = rhi::Format::RGBA32Float;
        desc.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::CopyDst;
        desc.label = "splats";
        texture_ = device_.createTexture(desc);
        device_.writeTexture(*texture_, std::as_bytes(std::span(texels)));
        order_.emplace(splats);
        sortedFor_ = glm::mat4(0);
        orderBuffer_ = device_.createBuffer(
            {count_ * sizeof(float), rhi::BufferUsage::Vertex | rhi::BufferUsage::CopyDst, "splat order"});
        rhi::BindGroupDesc group;
        group.layout = drawLayout_.get();
        group.entries = {{0, view_.get()}, {.binding = 1, .texture = texture_.get()}};
        drawGroup_ = device_.createBindGroup(group);
    }

    plr::rhi::Device& device_;
    std::string shaders_;
    bool compute_;
    uint32_t count_ = 0;
    int shDegree_ = 0;
    float positionStep_ = 1, radius_ = 1, farthest_ = 1;
    glm::vec3 middle_{0};

    std::unique_ptr<plr::rhi::Buffer> view_, geometry_, colors_, harmonics_, ellipses_, shown_, orderBuffer_;
    std::unique_ptr<plr::rhi::Texture> texture_;
    std::unique_ptr<Sort> sort_;
    std::optional<DepthOrder> order_;
    glm::mat4 sortedFor_{0};
    std::unique_ptr<plr::rhi::BindGroupLayout> projectLayout_, drawLayout_;
    std::unique_ptr<plr::rhi::BindGroup> projectGroup_, drawGroup_;
    std::unique_ptr<plr::shader::ReloadableComputePipeline> project_;
    std::unique_ptr<plr::shader::ReloadableRenderPipeline> draw_;
};

} // namespace splat
