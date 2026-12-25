#pragma once

#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"

#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

namespace splat {

/// Sorts 16-bit keys on the GPU, lowest first, together with a value each. Fill keys() and values() in a compute
/// shader, then record(); the result is in the same buffers.
class Sort {
public:
    static constexpr uint32_t kMost = 1u << 20; // keys; more would need another level of sums

    Sort(plr::rhi::Device& device, const std::string& shaders, uint32_t count) : count_(count) {
        using namespace plr;
        using rhi::BufferUsage;
        const auto storage = [&](uint64_t words, const char* label) {
            return device.createBuffer({words * 4, BufferUsage::Storage | BufferUsage::CopyDst | BufferUsage::CopySrc, label});
        };
        for (int side = 0; side < 2; ++side) {
            keys_[side] = storage(count, "sort keys");
            values_[side] = storage(count, "sort values");
        }
        blocks_ = (count + kBlock - 1) / kBlock;
        counters_ = storage(kDigits * blocks_, "sort counters");
        sums_ = storage(kBlock, "sort sums");

        const uint64_t stride = rhi::alignUp(16, device.limits().minUniformBufferOffsetAlignment);
        stride_ = uint32_t(stride);
        passes_ = device.createBuffer({kPasses * stride, BufferUsage::Uniform | BufferUsage::CopyDst, "sort passes"});
        std::vector<std::byte> bytes(kPasses * stride);
        for (uint32_t p = 0; p < kPasses; ++p) {
            const uint32_t block[4] = {count, 4 * p, blocks_, 0};
            std::memcpy(bytes.data() + p * stride, block, sizeof(block));
        }
        device.writeBuffer(*passes_, 0, bytes);

        rhi::BindGroupLayoutDesc layout;
        layout.entries = {{0, rhi::BindingType::UniformBuffer, rhi::ShaderStage::Compute, /*hasDynamicOffset=*/true}};
        for (uint32_t b = 1; b <= 6; ++b)
            layout.entries.push_back({b, rhi::BindingType::StorageBuffer, rhi::ShaderStage::Compute});
        layout_ = device.createBindGroupLayout(layout);
        for (int from = 0; from < 2; ++from) {
            rhi::BindGroupDesc group;
            group.layout = layout_.get();
            group.entries = {{0, passes_.get(), 0, 16},        {1, keys_[from].get()},      {2, values_[from].get()},
                             {3, keys_[1 - from].get()},       {4, values_[1 - from].get()}, {5, counters_.get()},
                             {6, sums_.get()}};
            groups_[from] = device.createBindGroup(group);
        }
        const std::string dir = shaders + "sort/";
        const char* names[] = {"count.comp", "sum.comp", "spread.comp", "scan.comp", "scatter.comp"};
        for (size_t i = 0; i < pipelines_.size(); ++i)
            pipelines_[i] = std::make_unique<shader::ReloadableComputePipeline>(
                device, dir + names[i], std::vector<std::filesystem::path>{dir},
                std::vector<rhi::BindGroupLayout*>{layout_.get()});
    }

    plr::rhi::Buffer& keys() { return *keys_[0]; }
    plr::rhi::Buffer& values() { return *values_[0]; }

    void update() {
        for (auto& p : pipelines_) p->update();
    }

    void record(plr::rhi::ComputePass& pass) {
        const uint32_t scans = (kDigits * blocks_ + kBlock - 1) / kBlock;
        const uint32_t groups[] = {blocks_, (scans + 63) / 64, 1, scans, blocks_};
        for (uint32_t p = 0; p < kPasses; ++p) {
            const uint32_t offset = p * stride_;
            for (size_t i = 0; i < pipelines_.size(); ++i) {
                pass.setPipeline(pipelines_[i]->pipeline());
                pass.setBindGroup(0, *groups_[p % 2], std::span(&offset, 1));
                pass.dispatch(groups[i]);
            }
        }
    }

private:
    static constexpr uint32_t kBlock = 256, kDigits = 16; // as in shaders/sort/sort.glsl
    static constexpr uint32_t kPasses = 4;                // even, so that the result ends where it began

    uint32_t count_, blocks_ = 0, stride_ = 256;
    std::unique_ptr<plr::rhi::Buffer> keys_[2], values_[2], counters_, sums_, passes_;
    std::unique_ptr<plr::rhi::BindGroupLayout> layout_;
    std::unique_ptr<plr::rhi::BindGroup> groups_[2];
    std::array<std::unique_ptr<plr::shader::ReloadableComputePipeline>, 5> pipelines_;
};

} // namespace splat
