#pragma once

#include "FragmentPass.h"

#include <cstring>

/// The noise volumes without compute shaders, for WebGL 2 (shaders/noise/webgl). The same functions
/// as the compute generators write the raw values into the slices of a float texture. Finding
/// their range, which takes atomics there, is three reductions here: along z, then y, then x.
class FragmentNoise {
public:
    /// 2^kMaxExponent texels per axis: larger volumes would keep one draw busy for too long.
    static constexpr int kMaxExponent = 7;

    FragmentNoise(plr::rhi::Device& device, const std::string& shaders) : device_(device) {
        using namespace plr::rhi;
        using S = ShaderStage;
        const BindGroupLayoutEntry params{kParams, BindingType::UniformBuffer, S::Fragment, false};
        const BindGroupLayoutEntry slice{kSlice, BindingType::UniformBuffer, S::Fragment, true};
        const auto raw = showcase::fetchedTexture(kRaw, TextureDimension::D3);
        const auto range = showcase::fetchedTexture(kRange);
        generateLayout_ = device.createBindGroupLayout({{params, slice}});
        volumeLayout_ = device.createBindGroupLayout({{slice, raw}});
        rowLayout_ = device.createBindGroupLayout({{slice, range}});
        normalizeLayout_ = device.createBindGroupLayout({{slice, raw, range}});

        auto pipeline = [&](const char* name, BindGroupLayout& layout, Format format) {
            return showcase::fragmentPipeline(device, shaders, name, layout, format);
        };
        worley_ = pipeline("noise/webgl/worley.frag", *generateLayout_, Format::R32Float);
        fbm_ = pipeline("noise/webgl/fbm.frag", *generateLayout_, Format::R32Float);
        reduceVolume_ = pipeline("noise/webgl/reduceVolume.frag", *volumeLayout_, Format::RG32Float);
        reduceRow_ = pipeline("noise/webgl/reduceRow.frag", *rowLayout_, Format::RG32Float);
        normalize_ = pipeline("noise/webgl/normalize.frag", *normalizeLayout_, Format::RGBA16Float);
    }

    /// The NoiseParams block of the shaders.
    const std::vector<plr::shader::BlockInfo>& blocks() const { return worley_->fragmentBlocks(); }

    /// Hot reload. Tells which volumes have to be generated again.
    void update(bool& worleyChanged, bool& fbmChanged) {
        worleyChanged |= worley_->update();
        fbmChanged |= fbm_->update();
        bool shared = reduceVolume_->update();
        shared |= reduceRow_->update();
        shared |= normalize_->update();
        worleyChanged |= shared;
        fbmChanged |= shared;
    }

    /// Fills `volume`, a cube of `resolution` RGBA16F texels per axis that can be rendered into.
    void generate(plr::rhi::Texture& volume, uint32_t resolution, bool fbm, plr::rhi::Buffer& params,
                  uint64_t paramsSize) {
        using namespace plr::rhi;
        prepare(resolution);
        auto group = [&](BindGroupLayout& layout, std::vector<BindGroupEntry> entries) {
            entries.push_back({kSlice, slices_.get(), 0, 16});
            return device_.createBindGroup({&layout, std::move(entries)});
        };
        auto generate = group(*generateLayout_, {{kParams, &params, 0, paramsSize}});
        auto alongZ = group(*volumeLayout_, {{kRaw, nullptr, 0, 0, raw_.get()}});
        auto alongY = group(*rowLayout_, {{kRange, nullptr, 0, 0, ranges_[0].get()}});
        auto alongX = group(*rowLayout_, {{kRange, nullptr, 0, 0, ranges_[1].get()}});
        auto normalize = group(*normalizeLayout_, {{kRaw, nullptr, 0, 0, raw_.get()},
                                                   {kRange, nullptr, 0, 0, ranges_[2].get()}});

        auto encoder = device_.createCommandEncoder();
        auto draw = [&](auto& pipeline, BindGroup& g, Texture& target, uint32_t slice, uint32_t layer = 0) {
            const uint32_t offset = slice * stride_;
            showcase::fragmentPass(*encoder, pipeline, g, target, std::span(&offset, 1), layer);
        };
        for (uint32_t z = 0; z < resolution; ++z) draw(fbm ? *fbm_ : *worley_, *generate, *raw_, z, z);
        draw(*reduceVolume_, *alongZ, *ranges_[0], 0);
        draw(*reduceRow_, *alongY, *ranges_[1], 0);
        draw(*reduceRow_, *alongX, *ranges_[2], 1);
        for (uint32_t z = 0; z < resolution; ++z) draw(*normalize_, *normalize, volume, z, z);
        device_.submit(*encoder);
    }

private:
    enum Binding : uint32_t { kParams = 0, kSlice = 1, kRaw = 2, kRange = 3 };

    /// Textures and the Slice uniforms (one per z) for this resolution.
    void prepare(uint32_t resolution) {
        using namespace plr::rhi;
        if (resolution == resolution_) return;
        resolution_ = resolution;
        auto texture = [&](uint32_t w, uint32_t h, uint32_t d, Format format, const char* label) {
            TextureDesc desc;
            desc.dimension = d > 1 ? TextureDimension::D3 : TextureDimension::D2;
            desc.width = w, desc.height = h, desc.depth = d;
            desc.format = format;
            desc.usage = TextureUsage::RenderTarget | TextureUsage::Sampled;
            desc.label = label;
            return device_.createTexture(desc);
        };
        raw_ = texture(resolution, resolution, resolution, Format::R32Float, "raw noise");
        ranges_[0] = texture(resolution, resolution, 1, Format::RG32Float, "noise range per column");
        ranges_[1] = texture(resolution, 1, 1, Format::RG32Float, "noise range per row");
        ranges_[2] = texture(1, 1, 1, Format::RG32Float, "noise range");

        stride_ = uint32_t(alignUp(16, device_.limits().minUniformBufferOffsetAlignment));
        std::vector<std::byte> bytes(size_t(resolution) * stride_);
        for (uint32_t z = 0; z < resolution; ++z) {
            const int32_t block[2] = {int32_t(resolution), int32_t(z)};
            std::memcpy(bytes.data() + size_t(z) * stride_, block, sizeof block);
        }
        slices_ = device_.createBuffer({bytes.size(), BufferUsage::Uniform | BufferUsage::CopyDst, "noise slices"});
        device_.writeBuffer(*slices_, 0, bytes);
    }

    plr::rhi::Device& device_;
    std::unique_ptr<plr::rhi::BindGroupLayout> generateLayout_, volumeLayout_, rowLayout_, normalizeLayout_;
    std::unique_ptr<plr::shader::ReloadableRenderPipeline> worley_, fbm_, reduceVolume_, reduceRow_, normalize_;
    uint32_t resolution_ = 0, stride_ = 256;
    std::unique_ptr<plr::rhi::Texture> raw_, ranges_[3];
    std::unique_ptr<plr::rhi::Buffer> slices_;
};
