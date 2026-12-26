#pragma once

#include "FragmentPass.h"

#include <glm/glm.hpp>

/// The solver without compute shaders, for WebGL 2 (shaders/webgl). The same passes as the compute
/// solver in the same order, each one a draw into a texture. A pass cannot write to the texture it
/// reads, so the flow (velocity, pressure, obstacles) and the smoke are two textures each, which
/// swap after every pass that writes them.
class FragmentSolver {
public:
    FragmentSolver(plr::rhi::Device& device, const std::string& shaders) : device_(device) {
        using namespace plr::rhi;
        layout_ = device.createBindGroupLayout(
            {{{kParams, BindingType::UniformBuffer, ShaderStage::Fragment, false},
              {kIteration, BindingType::UniformBuffer, ShaderStage::Fragment, true},
              {kObstacles, BindingType::UniformBuffer, ShaderStage::Fragment, false},
              showcase::fetchedTexture(kFlow),
              showcase::fetchedTexture(kSmoke)}});
        auto pipeline = [&](const char* name, Format format) {
            return showcase::fragmentPipeline(device, shaders, name, *layout_, format);
        };
        source_ = pipeline("webgl/source.frag", kSmokeFormat);
        applyGravity_ = pipeline("webgl/applyGravity.frag", kFlowFormat);
        forceIncompressibility_ = pipeline("webgl/forceIncompressibility.frag", kFlowFormat);
        extrapolate_ = pipeline("webgl/extrapolate.frag", kFlowFormat);
        advectVelocities_ = pipeline("webgl/advectVelocities.frag", kFlowFormat);
        advectSmoke_ = pipeline("webgl/advectSmoke.frag", kSmokeFormat);
    }

    /// Bindings of smokeHeader.glsl with SMOKE_TEXTURES; binding 1 has a dynamic offset.
    plr::rhi::BindGroupLayout& layout() { return *layout_; }
    /// The current fields, to draw them.
    plr::rhi::BindGroup& fields() { return *groups_[flow_][smoke_]; }
    /// The SmokeParams block of the shaders.
    const std::vector<plr::shader::BlockInfo>& blocks() const { return applyGravity_->fragmentBlocks(); }

    void update() {
        for (auto* p : {&source_, &applyGravity_, &forceIncompressibility_, &extrapolate_,
                        &advectVelocities_, &advectSmoke_})
            (*p)->update();
    }

    /// New fields for a grid. `iterations` holds the numbers 0, 1, 2, ... `stride` bytes apart. The
    /// contents are undefined until a step with the `reset` property.
    void build(glm::uvec2 grid, plr::rhi::Buffer& params, uint64_t paramsSize, plr::rhi::Buffer& iterations,
               uint32_t stride, plr::rhi::Buffer& obstacles, uint64_t obstaclesSize) {
        using namespace plr::rhi;
        stride_ = stride;
        auto texture = [&](glm::uvec2 size, Format format, const char* label) {
            TextureDesc desc;
            desc.width = size.x, desc.height = size.y;
            desc.format = format;
            desc.usage = TextureUsage::RenderTarget | TextureUsage::Sampled;
            desc.label = label;
            return device_.createTexture(desc);
        };
        for (int i = 0; i < 2; ++i) {
            flowTextures_[i] = texture(grid + 1u, kFlowFormat, "flow");
            smokeTextures_[i] = texture(grid, kSmokeFormat, "smoke");
        }
        for (int f = 0; f < 2; ++f)
            for (int s = 0; s < 2; ++s)
                groups_[f][s] = device_.createBindGroup({layout_.get(),
                                                         {{kParams, &params, 0, paramsSize},
                                                          {kIteration, &iterations, 0, 16},
                                                          {kObstacles, &obstacles, 0, obstaclesSize},
                                                          {kFlow, nullptr, 0, 0, flowTextures_[f].get()},
                                                          {kSmoke, nullptr, 0, 0, smokeTextures_[s].get()}}});
        flow_ = smoke_ = 0;
    }

    /// One time step with `iterations` half (red or black) passes of the pressure solver.
    void step(plr::rhi::CommandEncoder& encoder, int iterations) {
        auto draw = [&](auto& pipeline, plr::rhi::Texture& target, int iteration = 0) {
            const uint32_t offset = uint32_t(iteration) * stride_;
            showcase::fragmentPass(encoder, *pipeline, fields(), target, std::span(&offset, 1));
        };
        auto flow = [&](auto& pipeline, int iteration = 0) {
            draw(pipeline, *flowTextures_[flow_ ^ 1], iteration);
            flow_ ^= 1;
        };
        auto smoke = [&](auto& pipeline) {
            draw(pipeline, *smokeTextures_[smoke_ ^ 1]);
            smoke_ ^= 1;
        };
        smoke(source_);
        flow(applyGravity_);
        for (int i = 0; i < iterations; ++i) flow(forceIncompressibility_, i);
        flow(extrapolate_);
        flow(advectVelocities_);
        smoke(advectSmoke_);
    }

private:
    enum Binding : uint32_t { kParams = 0, kIteration = 1, kObstacles = 2, kFlow = 3, kSmoke = 4 };
    static constexpr auto kFlowFormat = plr::rhi::Format::RGBA32Float;
    static constexpr auto kSmokeFormat = plr::rhi::Format::R32Float;

    plr::rhi::Device& device_;
    std::unique_ptr<plr::rhi::BindGroupLayout> layout_;
    std::unique_ptr<plr::shader::ReloadableRenderPipeline> source_, applyGravity_, forceIncompressibility_,
        extrapolate_, advectVelocities_, advectSmoke_;
    uint32_t stride_ = 256;
    std::unique_ptr<plr::rhi::Texture> flowTextures_[2], smokeTextures_[2];
    std::unique_ptr<plr::rhi::BindGroup> groups_[2][2];
    int flow_ = 0, smoke_ = 0;
};
