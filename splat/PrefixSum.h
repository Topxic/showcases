#pragma once

#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace splat {

/// Replaces every number in a buffer by the sum of those before it, on the GPU.
class PrefixSum {
public:
    PrefixSum(plr::rhi::Device& device, const std::string& shaders, uint32_t count) {
        using namespace plr;
        using rhi::BufferUsage;
        using T = rhi::BindingType;
        constexpr auto S = rhi::ShaderStage::Compute;
        const auto layout = [&](T data, T sums) {
            return device.createBindGroupLayout({{{0, T::UniformBuffer, S}, {1, data, S}, {2, sums, S}}});
        };
        reduceLayout_ = layout(T::ReadOnlyStorageBuffer, T::StorageBuffer);
        spreadLayout_ = layout(T::StorageBuffer, T::ReadOnlyStorageBuffer);
        const std::vector<std::filesystem::path> includes{shaders + "prefix/", shaders + "sort/"};
        const auto pipeline = [&](const char* name, rhi::BindGroupLayout& l) {
            return std::make_unique<shader::ReloadableComputePipeline>(device, shaders + "prefix/" + name, includes,
                                                                       std::vector<rhi::BindGroupLayout*>{&l});
        };
        reduce_ = pipeline("reduce.comp", *reduceLayout_);
        spread_ = pipeline("spread.comp", *spreadLayout_);

        const auto numbers = [&](uint32_t n) {
            return device.createBuffer({std::max(n, 4u) * 4ull, BufferUsage::Storage | BufferUsage::CopySrc, "prefix sums"});
        };
        data_ = numbers(count);
        plr::rhi::Buffer* data = data_.get();
        while (true) {
            Level level;
            level.blocks = (count + 255) / 256;
            level.sums = numbers(level.blocks);
            level.count = device.createBuffer({16, BufferUsage::Uniform | BufferUsage::CopyDst, "prefix count"});
            const uint32_t block[4] = {count, 0, 0, 0};
            device.writeBuffer(*level.count, 0, std::as_bytes(std::span(block)));
            rhi::BindGroupDesc group;
            group.entries = {{0, level.count.get()}, {1, data}, {2, level.sums.get()}};
            group.layout = reduceLayout_.get();
            level.reduce = device.createBindGroup(group);
            group.layout = spreadLayout_.get();
            level.spread = device.createBindGroup(group);
            data = level.sums.get();
            count = level.blocks;
            levels_.push_back(std::move(level));
            if (count == 1) break;
        }
    }

    plr::rhi::Buffer& data() { return *data_; }
    /// Its first number is the sum of all.
    plr::rhi::Buffer& total() { return *levels_.back().sums; }

    void record(plr::rhi::ComputePass& pass) {
        pass.setPipeline(reduce_->pipeline());
        for (Level& l : levels_) {
            pass.setBindGroup(0, *l.reduce);
            pass.dispatch((l.blocks + 63) / 64);
        }
        pass.setPipeline(spread_->pipeline());
        for (size_t i = levels_.size(); i-- > 0;) {
            pass.setBindGroup(0, *levels_[i].spread);
            pass.dispatch(levels_[i].blocks);
        }
    }

private:
    struct Level {
        uint32_t blocks = 0;
        std::unique_ptr<plr::rhi::Buffer> sums, count;
        std::unique_ptr<plr::rhi::BindGroup> reduce, spread;
    };
    std::unique_ptr<plr::rhi::BindGroupLayout> reduceLayout_, spreadLayout_;
    std::unique_ptr<plr::shader::ReloadableComputePipeline> reduce_, spread_;
    std::unique_ptr<plr::rhi::Buffer> data_;
    std::vector<Level> levels_;
};

} // namespace splat
