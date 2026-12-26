// Volumetric cloud renderer: a sky of clouds with different shapes and thickness (Sky.h). Ray march
// through their distance field and two tileable 3D noise textures (Worley + FBM, generated on the GPU),
// Beer-powder absorption and Henyey-Greenstein scattering.
#include "CameraPanel.h"
#include "FragmentNoise.h"
#include "Panels.h"
#include "PropertyDefaults.h"
#include "Sky.h"

#include "plr/core/Camera.h"
#include "plr/core/Controls.h"
#include "plr/core/PropertySystem.h"
#include "plr/platform/App.h"
#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"
#include "plr/ui/Gui.h"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <utility>

using namespace plr;

namespace {

constexpr uint32_t kGroupSize = 4; // matches local_size in noiseHeader.glsl

// Noise generation bindings (noiseHeader.glsl)
enum NoiseBinding : uint32_t { kNoiseParams = 0, kRaw = 1, kStats = 2, kOutput = 3 };
// Render bindings (cloud.glsl)
enum RenderBinding : uint32_t {
    kCloudParams = 0, kFrame = 1, kLightParams = 2, kWorley = 3, kFbm = 4, kSampler = 5, kPreview = 6,
    kSky = 7
};

constexpr const char* kCloudConfig = SHOWCASE_DIR "/config/cloudProperties.json";
constexpr const char* kSkyConfig = SHOWCASE_DIR "/config/skyProperties.json";
constexpr const char* kLightConfig = SHOWCASE_DIR "/config/lightProperties.json";
constexpr const char* kNoiseConfig = SHOWCASE_DIR "/config/noiseProperties.json";
constexpr const char* kCameraConfig = SHOWCASE_DIR "/config/cameraProperties.json";

constexpr uint32_t kPreviewSize = 256;
constexpr int kPreviewCount = 3; // worley, fbm, worley + fbm
constexpr const char* kPreviewNames[kPreviewCount] = {"Worley", "FBM", "Worley + FBM"};

struct PreviewBlockData { // std140 PreviewBlock in noisePreview.frag
    int32_t mode;
    float tiles, slice, pad;
};

struct NoiseTexture {
    std::unique_ptr<rhi::Texture> texture;
    std::unique_ptr<rhi::Buffer> raw;
    glm::ivec3 resolution{0};
};

class CloudApp final : public platform::App {
public:
    void onInit(rhi::Device& device) override {
        device_ = &device;
        showcase::showCameraHint();
        cloudProps_ = core::PropertySystem::fromJsonFile(kCloudConfig);
        skyProps_ = core::PropertySystem::fromJsonFile(kSkyConfig);
        lightProps_ = core::PropertySystem::fromJsonFile(kLightConfig);
        noiseProps_ = core::PropertySystem::fromJsonFile(kNoiseConfig);
        quality_.init(device, SHOWCASE_DIR "/config/quality.json", {&cloudProps_, &lightProps_});
        cameraPanel_.applyDefaults(camera_, orbit_, free_);
        // Fresh noise every launch; not exposed in the GUI. Fixed in render tests.
        const int seed = showcase::deterministicRun()
            ? 1
            : int(uint32_t(std::chrono::system_clock::now().time_since_epoch().count()) & 0x7fffffffu);
        noiseProps_.add({"seed", seed, seed, {}, {}});
        // Shader-only uniforms, filled from the camera every frame; never shown in the GUI.
        frame_ = core::PropertySystem(std::vector<core::Property>{
            {"cameraEye", glm::vec3(0), glm::vec3(0), {}, {}},
            {"cameraCenter", glm::vec3(0), glm::vec3(0), {}, {}},
            {"cameraUp", glm::vec3(0, 0, 1), glm::vec3(0, 0, 1), {}, {}},
            {"cameraFovDeg", 60.f, 60.f, {}, {}},
            {"aspect", 1.f, 1.f, {}, {}},
            {"frameCounter", 0, 0, {}, {}},
            {"skyPeriod", sky::kPeriod, sky::kPeriod, {}, {}},
            {"skyBottom", sky::kBottom, sky::kBottom, {}, {}},
            {"skyTop", sky::kTop, sky::kTop, {}, {}},
        });

        const std::vector<std::filesystem::path> includes{SHOWCASE_DIR "/shaders"};
        const std::string shaders = SHOWCASE_DIR "/shaders/";

        using S = rhi::ShaderStage;
        renderLayout_ = device.createBindGroupLayout(
            {{{kCloudParams, rhi::BindingType::UniformBuffer, S::Fragment, false},
              {kFrame, rhi::BindingType::UniformBuffer, S::Fragment, false},
              {kLightParams, rhi::BindingType::UniformBuffer, S::Fragment, false},
              {kWorley, rhi::BindingType::SampledTexture, S::Fragment, false, rhi::TextureDimension::D3},
              {kFbm, rhi::BindingType::SampledTexture, S::Fragment, false, rhi::TextureDimension::D3},
              {kSampler, rhi::BindingType::Sampler, S::Fragment, false},
              {kSky, rhi::BindingType::SampledTexture, S::Fragment, false, rhi::TextureDimension::D3}}});

        previewLayout_ = device.createBindGroupLayout(
            {{{kCloudParams, rhi::BindingType::UniformBuffer, S::Fragment, false},
              {kFrame, rhi::BindingType::UniformBuffer, S::Fragment, false},
              {kLightParams, rhi::BindingType::UniformBuffer, S::Fragment, false},
              {kWorley, rhi::BindingType::SampledTexture, S::Fragment, false, rhi::TextureDimension::D3},
              {kFbm, rhi::BindingType::SampledTexture, S::Fragment, false, rhi::TextureDimension::D3},
              {kSampler, rhi::BindingType::Sampler, S::Fragment, false},
              {kPreview, rhi::BindingType::UniformBuffer, S::Fragment, false}}});

        if (device.features().compute) {
            noiseLayout_ = device.createBindGroupLayout(
                {{{kNoiseParams, rhi::BindingType::UniformBuffer, S::Compute, false},
                  {kRaw, rhi::BindingType::StorageBuffer, S::Compute, false},
                  {kStats, rhi::BindingType::StorageBuffer, S::Compute, false},
                  {kOutput, rhi::BindingType::StorageTexture, S::Compute, false, rhi::TextureDimension::D3,
                   rhi::Format::RGBA16Float}}});
            auto compute = [&](const char* name) {
                return std::make_unique<shader::ReloadableComputePipeline>(
                    device, shaders + name, includes, std::vector<rhi::BindGroupLayout*>{noiseLayout_.get()});
            };
            worleyGen_ = compute("noise/worleyGen.comp");
            fbmGen_ = compute("noise/fbmGen.comp");
            normalize_ = compute("noise/normalize.comp");
            statsBuffer_ = device.createBuffer(
                {5 * sizeof(uint32_t), rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst, "noise stats"});
        } else {
            fragmentNoise_ = std::make_unique<FragmentNoise>(device, shaders);
        }

        rhi::RenderPipelineDesc rp;
        rp.bindGroupLayouts = {renderLayout_.get()};
        rp.colorFormats = {rhi::Format::RGBA8Unorm};
        rp.blendEnabled = true;
        render_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders + "quad.vert", shaders + "quad.frag", includes, rp);

        rhi::RenderPipelineDesc pp;
        pp.bindGroupLayouts = {previewLayout_.get()};
        pp.colorFormats = {rhi::Format::RGBA8Unorm};
        preview_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders + "quad.vert", shaders + "noise/noisePreview.frag", includes, pp);
        for (int i = 0; i < kPreviewCount; ++i) {
            previewBuffers_[i] = uniform(sizeof(PreviewBlockData), "noise preview");
            rhi::TextureDesc td;
            td.width = td.height = kPreviewSize;
            td.format = rhi::Format::RGBA8Unorm;
            td.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
            td.label = kPreviewNames[i];
            previewTargets_[i] = device.createTexture(td);
        }

        for (const auto& b : worleyGen_ ? worleyGen_->blocks() : fragmentNoise_->blocks())
            if (b.set == 0 && b.binding == kNoiseParams) noiseBlock_ = b;
        for (const auto& b : render_->fragmentBlocks()) {
            if (b.set == 0 && b.binding == kCloudParams) cloudParamsBlock_ = b;
            if (b.set == 0 && b.binding == kFrame) frameBlock_ = b;
            if (b.set == 0 && b.binding == kLightParams) lightParamsBlock_ = b;
        }
        if (!noiseBlock_.size || !cloudParamsBlock_.size || !frameBlock_.size || !lightParamsBlock_.size)
            throw std::runtime_error("cloud uniform blocks not found");

        noiseParamsBuffer_ = uniform(noiseBlock_.size, "noise params");
        cloudParamsBuffer_ = uniform(cloudParamsBlock_.size, "cloud params");
        lightParamsBuffer_ = uniform(lightParamsBlock_.size, "light params");
        frameBuffer_ = uniform(frameBlock_.size, "frame");

        rhi::SamplerDesc sd; // tileable noise: repeat in all directions
        sd.addressU = sd.addressV = sd.addressW = rhi::AddressMode::Repeat;
        sampler_ = device.createSampler(sd);

        rhi::TextureDesc sky;
        sky.dimension = rhi::TextureDimension::D3;
        sky.width = sky::kResolution.x, sky.height = sky::kResolution.y, sky.depth = sky::kResolution.z;
        sky.format = rhi::Format::RGBA16Float;
        sky.usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::CopyDst;
        sky.label = "sky";
        sky_ = device.createTexture(sky);
        makeSky();

        resizeViewport({1024, 576});
        generate(worley_, /*fbm=*/false);
        generate(fbm_, /*fbm=*/true);
    }

    void onGui() override {
        showcase::performancePanel(dt_, quality_);
        configPanel("Cloud", cloudProps_, kCloudConfig, {10, 170}, {310, 220});
        skyChanged_ |= configPanel("Sky", skyProps_, kSkyConfig, {10, 400}, {310, 240});
        configPanel("Light", lightProps_, kLightConfig, {320, 170});
        if (cameraPanel_.show(camera_)) cameraPanel_.syncControls(camera_, orbit_, free_);
        noisePreviewPanel();
        const glm::uvec2 size = ui::sceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) pendingViewport_ = quality_.renderSize(size);
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        time_ += dt;
        frameCounter_ += 1;
        retired_.clear(); // ImGui has finished with last frame's textures

        if (input.wasPressed(platform::Key::F2)) useOrbit_ = !useOrbit_;
        if (useOrbit_) orbit_.update(camera_, input, dt);
        else free_.update(camera_, input, dt);

        // Generators reload -> regenerate; the render shader just swaps in.
        bool worleyChanged = false, fbmChanged = false;
        if (fragmentNoise_) {
            fragmentNoise_->update(worleyChanged, fbmChanged);
        } else {
            worleyChanged = worleyGen_->update();
            fbmChanged = fbmGen_->update();
            if (normalize_->update()) worleyChanged = fbmChanged = true;
        }
        if (std::exchange(skyChanged_, false)) makeSky();
        render_->update();
        preview_->update();

        if (noiseProps_.get<bool>("reloadWorley") || worleyChanged) {
            noiseProps_.set<bool>("reloadWorley", false);
            generate(worley_, false);
        }
        if (noiseProps_.get<bool>("reloadFBM") || fbmChanged) {
            noiseProps_.set<bool>("reloadFBM", false);
            generate(fbm_, true);
        }
        if (pendingViewport_ != viewport_) resizeViewport(pendingViewport_);
    }

    void onRender() override {
        // Write Cloud uniforms
        std::vector<std::byte> cloudParams(cloudParamsBlock_.size);
        for (const auto& p : cloudProps_.writeToBlock(cloudParamsBlock_, cloudParams)) warnOnce(p);
        device_->writeBuffer(*cloudParamsBuffer_, 0, cloudParams);

        // Write light uniforms
        std::vector<std::byte> lightParams(lightParamsBlock_.size);
        for (const auto& p : lightProps_.writeToBlock(lightParamsBlock_, lightParams)) warnOnce(p);
        device_->writeBuffer(*lightParamsBuffer_, 0, lightParams);

        frame_.set<glm::vec3>("cameraEye", camera_.eye());
        frame_.set<glm::vec3>("cameraCenter", camera_.center());
        frame_.set<glm::vec3>("cameraUp", camera_.up());
        frame_.set<float>("cameraFovDeg", camera_.fovDegrees());
        frame_.set<float>("aspect", float(viewport_.x) / float(viewport_.y));
        frame_.set<int>("frameCounter", frameCounter_);
        std::vector<std::byte> frame(frameBlock_.size);
        for (const auto& p : frame_.writeToBlock(frameBlock_, frame)) warnOnce(p);
        device_->writeBuffer(*frameBuffer_, 0, frame);

        auto encoder = device_->createCommandEncoder();
        rhi::RenderPassDesc desc;
        desc.colorAttachments = {{color_.get(), rhi::LoadOp::Clear, {0.088f, 0.084f, 0.084f, 1.f}}};
        auto pass = encoder->beginRenderPass(desc);
        pass->setPipeline(render_->pipeline());
        pass->setBindGroup(0, *renderBindGroup_);
        pass->draw(3);
        pass->end();
        device_->submit(*encoder);
        renderPreviews();
    }

private:
    void noisePreviewPanel() {
        if (ui::beginPanel("Noise", {10, 650}, {830, 330})) {
            // Parameters on the left, previews on the right; below each other on a phone.
            const bool stacked = ui::compact();
            if (stacked) {
                noiseParamWidgets();
            } else {
                ImGui::BeginChild("noiseParams", ImVec2(280, 0), ImGuiChildFlags_Borders | ImGuiChildFlags_ResizeX);
                noiseParamWidgets();
                ImGui::EndChild();
                ImGui::SameLine();
            }
            ImGui::BeginGroup();
            ImGui::PushItemWidth(160); // fixed so the labels stay visible as the panel grows
            ImGui::SliderFloat("Tiles", &previewTiles_, 1.f, 4.f, "%.1f");
            ImGui::SliderFloat("Slice z", &previewSlice_, -0.5f, 0.5f);
            ImGui::PopItemWidth();
            const float spacing = ImGui::GetStyle().ItemSpacing.x;
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const float textH = ImGui::GetTextLineHeightWithSpacing();
            // Single row, as large as fits.
            const float wide = (avail.x - (kPreviewCount - 1) * spacing) / kPreviewCount;
            const float side = std::max(48.f, stacked ? wide : std::min(wide, avail.y - textH));
            for (int i = 0; i < kPreviewCount; ++i) {
                if (i > 0) ImGui::SameLine();
                ImGui::BeginGroup();
                ImGui::TextUnformatted(kPreviewNames[i]);
                ui::image(*previewTargets_[i], {side, side});
                ImGui::EndGroup();
            }
            ImGui::EndGroup();
        }
        ui::endPanel();
    }

    void noiseParamWidgets() {
        using core::PropertyRole;
        const std::vector<core::Property> props = noiseProps_.all(); // widgets assign while iterating
        for (const auto& p : props) {
            if (p.name == "seed") continue; // time-based, set at startup
            const std::string label = p.label + "##" + p.name;
            const char* name = label.c_str();
            const bool bounded = p.min && p.max;
            switch (p.value.index()) {
            case 0:
                if (ImGui::Button(name)) noiseProps_.set<bool>(p.name, true);
                break;
            case 1: {
                int v = std::get<int>(p.value);
                const char* fmt = p.name == "resolution" ? "2^%d" : "%d";
                if (bounded ? ImGui::SliderInt(name, &v, int(*p.min), int(*p.max), fmt) : ImGui::DragInt(name, &v, 1.f, 0, 0, fmt))
                    noiseProps_.set<int>(p.name, v);
                break;
            }
            case 2: {
                float v = std::get<float>(p.value);
                if (bounded ? ImGui::SliderFloat(name, &v, float(*p.min), float(*p.max)) : ImGui::DragFloat(name, &v, 0.01f))
                    noiseProps_.set<float>(p.name, v);
                break;
            }
            default: break;
            }
        }
        ImGui::Separator();
        if (ImGui::Button("Reset to defaults")) noiseProps_.reset();
        ImGui::SameLine();
        showcase::overrideDefaultsButton(noiseProps_, kNoiseConfig, {"seed"}); // seed is per launch
    }

    /// Property panel plus an "Override Defaults" button that writes the values back to `path`.
    bool configPanel(const char* title, core::PropertySystem& props, const char* path, glm::vec2 pos,
                     glm::vec2 size = {310, 470}) {
        return ui::propertyPanel(title, props, pos, size, [&] {
            ImGui::SameLine();
            showcase::overrideDefaultsButton(props, path);
        });
    }

    void renderPreviews() {
        if (!previewGroups_[0]) {
            for (int i = 0; i < kPreviewCount; ++i) {
                rhi::BindGroupDesc bg;
                bg.layout = previewLayout_.get();
                bg.entries = {{kCloudParams, cloudParamsBuffer_.get(), 0, cloudParamsBlock_.alignedSize()},
                              {kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                              {kLightParams, lightParamsBuffer_.get(), 0, lightParamsBlock_.alignedSize()},
                              {kWorley, nullptr, 0, 0, worley_.texture.get()},
                              {kFbm, nullptr, 0, 0, fbm_.texture.get()},
                              {kSampler, nullptr, 0, 0, nullptr, sampler_.get()},
                              {kPreview, previewBuffers_[i].get(), 0, rhi::alignUp(sizeof(PreviewBlockData), 16)}};
                previewGroups_[i] = device_->createBindGroup(bg);
            }
        }
        auto encoder = device_->createCommandEncoder();
        for (int i = 0; i < kPreviewCount; ++i) {
            const PreviewBlockData data{i, previewTiles_, previewSlice_, 0.f};
            device_->writeBuffer(*previewBuffers_[i], 0, std::as_bytes(std::span(&data, 1)));
            rhi::RenderPassDesc desc;
            desc.colorAttachments = {{previewTargets_[i].get(), rhi::LoadOp::Clear, {0, 0, 0, 1}}};
            auto pass = encoder->beginRenderPass(desc);
            pass->setPipeline(preview_->pipeline());
            pass->setBindGroup(0, *previewGroups_[i]);
            pass->draw(3);
            pass->end();
        }
        device_->submit(*encoder);
    }

    std::unique_ptr<rhi::Buffer> uniform(uint64_t size, const char* label) {
        return device_->createBuffer({rhi::alignUp(size, 16),
                                      rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, label});
    }

    /// Fills `noise` on the GPU: raw values + min/max, then normalisation into the texture.
    void generate(NoiseTexture& noise, bool fbm) {
        const int maxExponent = fragmentNoise_ ? FragmentNoise::kMaxExponent : 10;
        const glm::ivec3 res(1 << std::clamp(noiseProps_.get<int>("resolution"), 1, maxExponent)); // 2^x, one size for all axes
        if (noise.resolution != res) {
            rhi::TextureDesc td;
            td.dimension = rhi::TextureDimension::D3;
            td.width = res.x, td.height = res.y, td.depth = res.z;
            td.format = rhi::Format::RGBA16Float; // filterable and writable as storage on every backend
            td.usage = rhi::TextureUsage::Sampled |
                       (fragmentNoise_ ? rhi::TextureUsage::RenderTarget : rhi::TextureUsage::Storage);
            td.label = fbm ? "fbm noise" : "worley noise";
            noise.texture = device_->createTexture(td);
            if (!fragmentNoise_)
                noise.raw = device_->createBuffer(
                    {uint64_t(res.x) * res.y * res.z * sizeof(float), rhi::BufferUsage::Storage, "raw noise"});
            noise.resolution = res;
            rebuildRenderBindGroup();
        }

        std::vector<std::byte> params(noiseBlock_.size);
        for (const auto& p : noiseProps_.writeToBlock(noiseBlock_, params)) warnOnce(p);
        device_->writeBuffer(*noiseParamsBuffer_, 0, params);
        if (fragmentNoise_) {
            fragmentNoise_->generate(*noise.texture, uint32_t(res.x), fbm, *noiseParamsBuffer_,
                                     noiseBlock_.alignedSize());
            return;
        }

        const uint32_t stats[5] = {0xFFFFFFFFu, 0u, uint32_t(res.x), uint32_t(res.y), uint32_t(res.z)};
        device_->writeBuffer(*statsBuffer_, 0, std::as_bytes(std::span(stats)));

        rhi::BindGroupDesc bg;
        bg.layout = noiseLayout_.get();
        bg.entries = {{kNoiseParams, noiseParamsBuffer_.get(), 0, noiseBlock_.alignedSize()},
                      {kRaw, noise.raw.get(), 0, 0},
                      {kStats, statsBuffer_.get(), 0, 0},
                      {kOutput, nullptr, 0, 0, noise.texture.get()}};
        auto group = device_->createBindGroup(bg);

        const uint32_t gx = (res.x + kGroupSize - 1) / kGroupSize, gy = (res.y + kGroupSize - 1) / kGroupSize,
                       gz = (res.z + kGroupSize - 1) / kGroupSize;
        auto encoder = device_->createCommandEncoder();
        auto pass = encoder->beginComputePass();
        pass->setBindGroup(0, *group);
        pass->setPipeline(fbm ? fbmGen_->pipeline() : worleyGen_->pipeline());
        pass->dispatch(gx, gy, gz);
        pass->setPipeline(normalize_->pipeline());
        pass->dispatch(gx, gy, gz);
        pass->end();
        device_->submit(*encoder);
    }

    /// Places the clouds and fills the volume the ray march finds them in.
    void makeSky() {
        const sky::Settings settings{skyProps_.get<int>("arrangement"), skyProps_.get<int>("cloudCount"),
                                     skyProps_.get<float>("cloudSize"), skyProps_.get<float>("thicknessVariation")};
        const auto texels = sky::bake(sky::makeClouds(settings));
        device_->writeTexture(*sky_, std::as_bytes(std::span(texels)));
    }

    void rebuildRenderBindGroup() {
        if (!worley_.texture || !fbm_.texture) return; // both exist after the first generation
        rhi::BindGroupDesc bg;
        bg.layout = renderLayout_.get();
        bg.entries = {{kCloudParams, cloudParamsBuffer_.get(), 0, cloudParamsBlock_.alignedSize()},
                      {kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                      {kLightParams, lightParamsBuffer_.get(), 0, lightParamsBlock_.alignedSize()},
                      {kWorley, nullptr, 0, 0, worley_.texture.get()},
                      {kFbm, nullptr, 0, 0, fbm_.texture.get()},
                      {kSampler, nullptr, 0, 0, nullptr, sampler_.get()},
                      {kSky, nullptr, 0, 0, sky_.get()}};
        renderBindGroup_ = device_->createBindGroup(bg);
        for (auto& g : previewGroups_) g.reset(); // reference the old textures; rebuilt lazily
    }

    void resizeViewport(glm::uvec2 size) {
        if (color_) retired_.push_back(std::move(color_));
        rhi::TextureDesc td;
        td.width = size.x;
        td.height = size.y;
        td.format = rhi::Format::RGBA8Unorm;
        td.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
        td.label = "scene color";
        color_ = device_->createTexture(td);
        viewport_ = pendingViewport_ = size;
    }

    void warnOnce(const std::string& message) {
        if (message == lastWarning_) return;
        lastWarning_ = message;
        std::fprintf(stderr, "[cloud] %s\n", message.c_str());
    }

    rhi::Device* device_ = nullptr;
    core::PropertySystem cloudProps_, skyProps_, lightProps_, noiseProps_, frame_;
    bool skyChanged_ = false;
    showcase::QualityControl quality_;
    shader::BlockInfo noiseBlock_, cloudParamsBlock_, lightParamsBlock_, frameBlock_;

    core::PerspectiveCamera camera_{{3, 2.8, 0.5}, {0, 0, 0}}; // replaced by kCameraConfig in onInit
    core::OrbitalControls orbit_{0.005f, 0.1f, {0, 0, 0}};
    core::FreeControls free_{0.005f, 0.5f};
    bool useOrbit_ = true;
    showcase::CameraPanel cameraPanel_{kCameraConfig};

    std::unique_ptr<rhi::BindGroupLayout> noiseLayout_, renderLayout_;
    std::unique_ptr<shader::ReloadableComputePipeline> worleyGen_, fbmGen_, normalize_;
    std::unique_ptr<FragmentNoise> fragmentNoise_; // instead of those three, without compute shaders
    std::unique_ptr<shader::ReloadableRenderPipeline> render_;
    std::unique_ptr<rhi::Buffer> noiseParamsBuffer_, statsBuffer_, cloudParamsBuffer_, lightParamsBuffer_,
        frameBuffer_;
    std::unique_ptr<rhi::Sampler> sampler_;
    NoiseTexture worley_, fbm_;
    std::unique_ptr<rhi::Texture> sky_;
    std::unique_ptr<rhi::BindGroup> renderBindGroup_;

    std::unique_ptr<rhi::BindGroupLayout> previewLayout_;
    std::unique_ptr<shader::ReloadableRenderPipeline> preview_;
    std::array<std::unique_ptr<rhi::Buffer>, kPreviewCount> previewBuffers_;
    std::array<std::unique_ptr<rhi::Texture>, kPreviewCount> previewTargets_;
    std::array<std::unique_ptr<rhi::BindGroup>, kPreviewCount> previewGroups_;
    float previewTiles_ = 2.f, previewSlice_ = 0.f;

    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 viewport_{1, 1}, pendingViewport_{1, 1};
    float dt_ = 0, time_ = 0;
    int frameCounter_ = 0;
    std::string lastWarning_;
};

} // namespace

int main() {
    platform::AppConfig config;
    config.title = "cloud";
    config.width = 1600;
    config.height = 900;
    return platform::run(config, std::make_unique<CloudApp>());
}
