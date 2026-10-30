// SDF path tracer: ray-marched scene (planes, boxes, spheres) with diffuse/glossy reflection,
// refraction (Schlick Fresnel), depth of field and progressive accumulation. The image resolution
// follows the scene window and "Save picture" uses asynchronous readback.
#include "CameraPanel.h"
#include "Panels.h"

#include "darling/core/Camera.h"
#include "darling/core/Controls.h"
#include "darling/core/PropertySystem.h"
#include "darling/platform/App.h"
#include "darling/rhi/Device.h"
#include "darling/shader/ReloadablePipeline.h"
#include "darling/ui/Gui.h"

#include <stb_image_write.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>

using namespace darling;

namespace {

constexpr glm::uvec2 kWorkgroup{16, 16}; // matches calculateScene.comp (256 invocations)

enum Binding : uint32_t { kParams = 0, kFrame = 1, kImage = 2 };

class PathTracerApp final : public platform::App {
public:
    void onInit(rhi::Device& device) override {
        device_ = &device;
        properties_ = core::PropertySystem::fromJsonFile(SHOWCASE_DIR "/config/pathtracerProperties.json");
        frame_ = core::PropertySystem(std::vector<core::Property>{
            {"imageResolution", glm::vec2(1), glm::vec2(1), {}, {}},
            {"time", 0.f, 0.f, {}, {}},
            {"cameraPosition", glm::vec3(0), glm::vec3(0), {}, {}},
            {"cameraDirection", glm::vec3(0, 0, 1), glm::vec3(0, 0, 1), {}, {}},
            {"currentFrame", 0, 0, {}, {}},
            {"update", false, false, {}, {}},
        });

        const std::vector<std::filesystem::path> includes{SHOWCASE_DIR "/shaders"};
        const std::string shaders = SHOWCASE_DIR "/shaders/";

        // WebGPU does not allow read-write storage in the fragment stage: the display pass sees
        // the accumulation image through a read-only layout.
        using S = rhi::ShaderStage;
        using T = rhi::BindingType;
        computeLayout_ = device.createBindGroupLayout(
            {{{kParams, T::UniformBuffer, S::Compute, false},
              {kFrame, T::UniformBuffer, S::Compute, false},
              {kImage, T::StorageBuffer, S::Compute, false}}});
        renderLayout_ = device.createBindGroupLayout(
            {{{kFrame, T::UniformBuffer, S::Fragment, false},
              {kImage, T::ReadOnlyStorageBuffer, S::Fragment, false}}});

        calculate_ = std::make_unique<shader::ReloadableComputePipeline>(
            device, shaders + "calculateScene.comp", includes,
            std::vector<rhi::BindGroupLayout*>{computeLayout_.get()});
        rhi::RenderPipelineDesc rp;
        rp.bindGroupLayouts = {renderLayout_.get()};
        rp.colorFormats = {rhi::Format::RGBA8Unorm};
        render_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders + "renderScene.vert", shaders + "renderScene.frag", includes, rp);

        for (const auto& b : calculate_->blocks()) {
            if (b.set == 0 && b.binding == kParams) paramsBlock_ = b;
            if (b.set == 0 && b.binding == kFrame) frameBlock_ = b;
        }
        if (!paramsBlock_.size || !frameBlock_.size) throw std::runtime_error("uniform blocks not found");
        paramsBuffer_ = uniform(paramsBlock_.size, "params");
        frameBuffer_ = uniform(frameBlock_.size, "frame");

        orbit_.setRadiusLimits(1.f, 10.f);
        resizeImage({1024, 576});
    }

    void onGui() override {
        showcase::fpsPanel(dt_);
        ui::propertyPanel("Pathtracer params", properties_, {10, 170}, {310, 430});
        cameraPanel_.show(camera_);
        const glm::uvec2 size = ui::sceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) pendingSize_ = size;
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        retired_.clear(); // ImGui has finished with last frame's textures

        // Buttons are consumed here
        if (properties_.get<bool>("reset")) {
            properties_.set<bool>("reset", false);
            reset();
        }
        const bool calculate = properties_.get<bool>("calculate");
        if (calculate && !wasCalculating_) reset(); // starting to accumulate begins from scratch
        wasCalculating_ = calculate;
        if (properties_.get<bool>("savePicture")) {
            properties_.set<bool>("savePicture", false);
            savePicture();
        }

        // The camera is frozen while accumulating, as before
        if (!calculate) {
            if (input.wasPressed(platform::Key::F2)) useOrbit_ = !useOrbit_;
            const glm::vec3 eye = camera_.eye(), center = camera_.center();
            if (useOrbit_) orbit_.update(camera_, input, dt);
            else free_.update(camera_, input, dt);
            if (camera_.eye() != eye || camera_.center() != center) update_ = true;
        }

        const bool reloaded = calculate_->update() | render_->update();
        if (reloaded) reset();

        if (pendingSize_ != size_) resizeImage(pendingSize_);
    }

    void onRender() override {
        std::vector<std::byte> params(paramsBlock_.size);
        for (const auto& p : properties_.writeToBlock(paramsBlock_, params)) warnOnce(p);
        device_->writeBuffer(*paramsBuffer_, 0, params);

        frame_.set<glm::vec2>("imageResolution", glm::vec2(size_));
        frame_.set<float>("time", time_());
        frame_.set<glm::vec3>("cameraPosition", camera_.eye());
        frame_.set<glm::vec3>("cameraDirection", glm::normalize(camera_.center() - camera_.eye()));
        frame_.set<int>("currentFrame", iteration_);
        frame_.set<bool>("update", update_);
        std::vector<std::byte> frame(frameBlock_.size);
        for (const auto& p : frame_.writeToBlock(frameBlock_, frame)) warnOnce(p);
        device_->writeBuffer(*frameBuffer_, 0, frame);

        auto encoder = device_->createCommandEncoder();
        {
            auto pass = encoder->beginComputePass();
            pass->setPipeline(calculate_->pipeline());
            pass->setBindGroup(0, *computeGroup_);
            const glm::uvec2 groups = (size_ + kWorkgroup - glm::uvec2(1)) / kWorkgroup;
            pass->dispatch(groups.x, groups.y);
            pass->end();
        }
        {
            rhi::RenderPassDesc desc;
            desc.colorAttachments = {{color_.get(), rhi::LoadOp::Clear, {0.f, 0.f, 0.f, 1.f}}};
            auto pass = encoder->beginRenderPass(desc);
            pass->setPipeline(render_->pipeline());
            pass->setBindGroup(0, *renderGroup_);
            pass->draw(3);
            pass->end();
        }
        device_->submit(*encoder);

        ++iteration_;
        update_ = false;
    }

private:
    float time_() const {
        return std::chrono::duration<float>(std::chrono::steady_clock::now() - start_).count();
    }

    std::unique_ptr<rhi::Buffer> uniform(uint64_t size, const char* label) {
        return device_->createBuffer({rhi::alignUp(size, 16),
                                      rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, label});
    }

    /// Clears the accumulation buffer and redraws the preview.
    void reset() {
        iteration_ = 0;
        update_ = true;
        std::vector<float> zeros(uint64_t(size_.x) * size_.y * 4, 0.f);
        device_->writeBuffer(*image_, 0, std::as_bytes(std::span(zeros)));
    }

    void resizeImage(glm::uvec2 size) {
        size_ = pendingSize_ = size;
        image_ = device_->createBuffer({uint64_t(size.x) * size.y * 4 * sizeof(float),
                                        rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst |
                                            rhi::BufferUsage::CopySrc,
                                        "accumulation image"});
        rhi::BindGroupDesc compute;
        compute.layout = computeLayout_.get();
        compute.entries = {{kParams, paramsBuffer_.get(), 0, paramsBlock_.alignedSize()},
                           {kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                           {kImage, image_.get(), 0, 0}};
        computeGroup_ = device_->createBindGroup(compute);
        rhi::BindGroupDesc render;
        render.layout = renderLayout_.get();
        render.entries = {{kFrame, frameBuffer_.get(), 0, frameBlock_.alignedSize()},
                          {kImage, image_.get(), 0, 0}};
        renderGroup_ = device_->createBindGroup(render);

        if (color_) retired_.push_back(std::move(color_));
        rhi::TextureDesc td;
        td.width = size.x;
        td.height = size.y;
        td.format = rhi::Format::RGBA8Unorm;
        td.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
        td.label = "scene color";
        color_ = device_->createTexture(td);
        reset();
    }

    /// Asynchronous readback of the accumulation buffer, written as PNG when it arrives.
    void savePicture() {
        const glm::uvec2 size = size_;
        char name[64];
        const std::time_t now = std::time(nullptr);
        std::strftime(name, sizeof name, "pathtracer_%Y-%m-%d_%H-%M-%S.png", std::localtime(&now));
        const std::string file = name;
        std::printf("[pathtracer] saving %s ...\n", name);
        device_->readBufferAsync(
            *image_, 0, uint64_t(size.x) * size.y * 4 * sizeof(float),
            [size, file](std::span<const std::byte> bytes) {
                const auto* pixels = reinterpret_cast<const float*>(bytes.data());
                std::vector<unsigned char> rgb(uint64_t(size.x) * size.y * 3);
                for (uint64_t i = 0; i < uint64_t(size.x) * size.y; ++i)
                    for (int c = 0; c < 3; ++c)
                        rgb[3 * i + c] = static_cast<unsigned char>(
                            std::clamp(pixels[4 * i + c], 0.f, 1.f) * 255.f + 0.5f);
#ifdef __EMSCRIPTEN__
                // No file system in the browser: encode in memory and trigger a download.
                std::vector<unsigned char> png;
                const bool ok = stbi_write_png_to_func(
                                    [](void* ctx, void* data, int n) {
                                        auto* out = static_cast<std::vector<unsigned char>*>(ctx);
                                        out->insert(out->end(), static_cast<unsigned char*>(data),
                                                    static_cast<unsigned char*>(data) + n);
                                    },
                                    &png, int(size.x), int(size.y), 3, rgb.data(), int(size.x) * 3) != 0;
                if (ok) {
                    EM_ASM({
                        const bytes = HEAPU8.slice($0, $0 + $1);
                        const url = URL.createObjectURL(new Blob([bytes], {type : 'image/png'}));
                        const a = document.createElement('a');
                        a.href = url;
                        a.download = UTF8ToString($2);
                        a.click();
                        setTimeout(() => URL.revokeObjectURL(url), 1000);
                    }, png.data(), int(png.size()), file.c_str());
                }
#else
                const bool ok = stbi_write_png(file.c_str(), int(size.x), int(size.y), 3, rgb.data(),
                                               int(size.x) * 3) != 0;
#endif
                std::printf(ok ? "[pathtracer] saved %s\n" : "[pathtracer] failed to save %s\n",
                            file.c_str());
            });
    }

    void warnOnce(const std::string& message) {
        if (message == lastWarning_) return;
        lastWarning_ = message;
        std::fprintf(stderr, "[pathtracer] %s\n", message.c_str());
    }

    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_, frame_;
    shader::BlockInfo paramsBlock_, frameBlock_;

    core::PerspectiveCamera camera_{{3.2f, 1.5f, 3.2f}, {0, 0, 0}, {0, 1, 0}};
    core::OrbitalControls orbit_{0.005f, 0.2f, {0, 0, 0}, {0, 1, 0}};
    core::FreeControls free_{0.005f, 0.8f, {0, 1, 0}};
    bool useOrbit_ = true;
    showcase::CameraPanel cameraPanel_;

    std::unique_ptr<rhi::BindGroupLayout> computeLayout_, renderLayout_;
    std::unique_ptr<shader::ReloadableComputePipeline> calculate_;
    std::unique_ptr<shader::ReloadableRenderPipeline> render_;
    std::unique_ptr<rhi::Buffer> paramsBuffer_, frameBuffer_, image_;
    std::unique_ptr<rhi::BindGroup> computeGroup_, renderGroup_;

    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 size_{1, 1}, pendingSize_{1, 1};

    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    int iteration_ = 0;
    bool update_ = true, wasCalculating_ = false;
    float dt_ = 0;
    std::string lastWarning_;
};

} // namespace

int main() {
    platform::AppConfig config;
    config.title = "pathtracer";
    config.width = 1600;
    config.height = 900;
    return platform::run(config, std::make_unique<PathTracerApp>());
}
