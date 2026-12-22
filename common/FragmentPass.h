#pragma once

#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace showcase {

/// For computing in fragment shaders where there are no compute shaders (WebGL 2): one draw that
/// covers `target`, or slice `depthSlice` of it if it is a 3D texture. The fragment shader finds
/// its texel with ivec2(gl_FragCoord.xy).
inline void fragmentPass(plr::rhi::CommandEncoder& encoder, plr::shader::ReloadableRenderPipeline& pipeline,
                         plr::rhi::BindGroup& group, plr::rhi::Texture& target,
                         std::span<const uint32_t> dynamicOffsets = {}, uint32_t depthSlice = 0) {
    plr::rhi::RenderPassDesc desc;
    desc.colorAttachments = {{&target, plr::rhi::LoadOp::Clear, {0, 0, 0, 0}, depthSlice}};
    auto pass = encoder.beginRenderPass(desc);
    pass->setPipeline(pipeline.pipeline());
    pass->setBindGroup(0, group, dynamicOffsets);
    pass->draw(3);
    pass->end();
}

/// Pipeline for fragmentPass. `shaders` is the app's shader folder, `vertex` its full-screen triangle.
inline std::unique_ptr<plr::shader::ReloadableRenderPipeline>
fragmentPipeline(plr::rhi::Device& device, const std::string& shaders, const char* fragment,
                 plr::rhi::BindGroupLayout& layout, plr::rhi::Format format,
                 const char* vertex = "quad.vert") {
    plr::rhi::RenderPipelineDesc desc;
    desc.bindGroupLayouts = {&layout};
    desc.colorFormats = {format};
    return std::make_unique<plr::shader::ReloadableRenderPipeline>(
        device, shaders + vertex, shaders + fragment, std::vector<std::filesystem::path>{shaders}, desc);
}

/// Layout entry for a texture that is read with texelFetch; 32-bit float formats allow no more.
inline plr::rhi::BindGroupLayoutEntry
fetchedTexture(uint32_t binding, plr::rhi::TextureDimension dimension = plr::rhi::TextureDimension::D2) {
    return {binding, plr::rhi::BindingType::SampledTexture, plr::rhi::ShaderStage::Fragment, false,
            dimension, plr::rhi::Format::Undefined, /*filterable=*/false};
}

} // namespace showcase
