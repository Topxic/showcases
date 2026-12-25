#pragma once

#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"

#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

namespace splat {

/// Sorts keys on the GPU, lowest first, together with a value each; equal keys keep their order. Fill keys() and
/// values() in a compute shader, then record(); the result is in sortedKeys() and sortedValues().
class Sort {
public:
    static constexpr uint32_t kMost = 1u << 20; // keys; more would need another level of sums

    /// `count` keys of `bits` bits. If a shader decides how many of them to sort, it writes that to size() and
    /// the groups that recordIndirect() takes.
    Sort(plr::rhi::Device& device, const std::string& shaders, uint32_t count, uint32_t bits = 16)
        : passCount_((bits + 3) / 4) {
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

        size_ = storage(4, "sort size");
        capacity_ = count;
        resize(device, count);

        const uint64_t stride = rhi::alignUp(16, device.limits().minUniformBufferOffsetAlignment);
        stride_ = uint32_t(stride);
        passes_ = device.createBuffer({passCount_ * stride, BufferUsage::Uniform | BufferUsage::CopyDst, "sort passes"});
        std::vector<std::byte> bytes(passCount_ * stride);
        for (uint32_t p = 0; p < passCount_; ++p) {
            const uint32_t block[4] = {4 * p, 0, 0, 0};
            std::memcpy(bytes.data() + p * stride, block, sizeof(block));
        }
        device.writeBuffer(*passes_, 0, bytes);

        rhi::BindGroupLayoutDesc layout;
        layout.entries = {{0, rhi::BindingType::UniformBuffer, rhi::ShaderStage::Compute, /*hasDynamicOffset=*/true}};
        for (uint32_t b = 1; b <= 6; ++b)
            layout.entries.push_back({b, rhi::BindingType::StorageBuffer, rhi::ShaderStage::Compute});
        layout.entries.push_back({7, rhi::BindingType::ReadOnlyStorageBuffer, rhi::ShaderStage::Compute});
        layout_ = device.createBindGroupLayout(layout);
        for (int from = 0; from < 2; ++from) {
            rhi::BindGroupDesc group;
            group.layout = layout_.get();
            group.entries = {{0, passes_.get(), 0, 16},        {1, keys_[from].get()},      {2, values_[from].get()},
                             {3, keys_[1 - from].get()},       {4, values_[1 - from].get()}, {5, counters_.get()},
                             {6, sums_.get()},                 {7, size_.get()}};
            groups_[from] = device.createBindGroup(group);
        }
        const std::string dir = shaders + "sort/";
        const char* names[] = {"count.comp", "sum.comp", "spread.comp", "scan.comp", "scatter.comp"};
        for (size_t i = 0; i < pipelines_.size(); ++i)
            pipelines_[i] = std::make_unique<shader::ReloadableComputePipeline>(
                device, dir + names[i], std::vector<std::filesystem::path>{dir},
                std::vector<rhi::BindGroupLayout*>{layout_.get()});
    }

    /// How many keys the next record() sorts, at most capacity().
    void resize(plr::rhi::Device& device, uint32_t count) {
        blocks_ = (count + kBlock - 1) / kBlock;
        const uint32_t size[4] = {count, blocks_, 0, 0};
        device.writeBuffer(*size_, 0, std::as_bytes(std::span(size)));
    }
    uint32_t capacity() const { return capacity_; }

    plr::rhi::Buffer& keys() { return *keys_[0]; }
    plr::rhi::Buffer& values() { return *values_[0]; }
    plr::rhi::Buffer& sortedKeys() { return *keys_[passCount_ % 2]; }
    plr::rhi::Buffer& sortedValues() { return *values_[passCount_ % 2]; }
    plr::rhi::Buffer& size() { return *size_; }

    void update() {
        for (auto& p : pipelines_) p->update();
    }

    void record(plr::rhi::ComputePass& pass) {
        const uint32_t scans = (kDigits * blocks_ + kBlock - 1) / kBlock;
        const uint32_t groups[] = {blocks_, (scans + 63) / 64, 1, scans, blocks_};
        each(pass, [&](size_t i) { pass.dispatch(groups[i]); });
    }

    /// `groups`: three workgroup counts of 16 bytes each, for the blocks, the sums and the scans.
    void recordIndirect(plr::rhi::ComputePass& pass, plr::rhi::Buffer& groups) {
        const int from[] = {0, 1, -1, 2, 0};
        each(pass, [&](size_t i) {
            if (from[i] < 0) pass.dispatch(1);
            else pass.dispatchIndirect(groups, uint64_t(from[i]) * 16);
        });
    }

private:
    template <class Dispatch> void each(plr::rhi::ComputePass& pass, Dispatch dispatch) {
        for (uint32_t p = 0; p < passCount_; ++p) {
            const uint32_t offset = p * stride_;
            for (size_t i = 0; i < pipelines_.size(); ++i) {
                pass.setPipeline(pipelines_[i]->pipeline());
                pass.setBindGroup(0, *groups_[p % 2], std::span(&offset, 1));
                dispatch(i);
            }
        }
    }

    static constexpr uint32_t kBlock = 256, kDigits = 16; // as in shaders/sort/sort.glsl

    uint32_t passCount_, capacity_ = 0, blocks_ = 0, stride_ = 256;
    std::unique_ptr<plr::rhi::Buffer> keys_[2], values_[2], counters_, sums_, passes_, size_;
    std::unique_ptr<plr::rhi::BindGroupLayout> layout_;
    std::unique_ptr<plr::rhi::BindGroup> groups_[2];
    std::array<std::unique_ptr<plr::shader::ReloadableComputePipeline>, 5> pipelines_;
};

} // namespace splat
