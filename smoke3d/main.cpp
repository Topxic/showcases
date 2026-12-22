// 3D grid-based smoke simulation (staggered MAC grid, red-black Gauss-Seidel pressure solve) with
// a DDA ray-marched renderer. Reference implementation for the 2D variant and the web port.
#include "CameraPanel.h"
#include "Panels.h"

#include "plr/core/Camera.h"
#include "plr/core/Controls.h"
#include "plr/core/PropertySystem.h"
#include "plr/platform/App.h"
#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"
#include "plr/ui/Gui.h"

#include <glm/gtc/type_ptr.hpp>

#include <cstdio>
#include <filesystem>
#include <cstring>

using namespace plr;

namespace {

constexpr glm::uvec3 kWorkgroup{8, 8, 4}; // 256 invocations (WebGPU default limit)

// Binding layout, mirrored in shaders/smokeHeader.glsl.
enum Binding : uint32_t {
    kParams = 0,
    kIteration = 1,
    kCamera = 2,
    kVelocity = 3,
    kNextVelocity = 4,
    kObstacle = 5,
    kPressure = 6,
    kSmoke = 7,
    kNextSmoke = 8,
};

struct FieldSizes {
    uint64_t velocityFloats, scalarFloats;
};

FieldSizes fieldSizes(glm::ivec3 r) {
    const uint64_t u = uint64_t(r.x + 1) * r.y * r.z;
    const uint64_t v = uint64_t(r.x) * (r.y + 1) * r.z;
    const uint64_t w = uint64_t(r.x) * r.y * (r.z + 1);
    return {u + v + w, uint64_t(r.x) * r.y * r.z};
}

// Unit box scaled so that its longest side is 1, as the ray marcher expects.
std::vector<float> boxVertices(glm::vec3 dims) {
    const float longest = glm::max(dims.x, glm::max(dims.y, dims.z));
    const float x = 0.5f * dims.x / longest, y = 0.5f * dims.y / longest,
                z = 0.5f * dims.z / longest;
    return {
        -x, -y, z,  x,  -y, z,  x,  y,  z,  -x, y,  z,  // front
        x,  -y, -z, -x, -y, -z, -x, y,  -z, x,  y,  -z, // back
        -x, -y, -z, -x, -y, z,  -x, y,  z,  -x, y,  -z, // left
        x,  -y, z,  x,  -y, -z, x,  y,  -z, x,  y,  z,  // right
        -x, y,  -z, -x, y,  z,  x,  y,  z,  x,  y,  -z, // top
        -x, -y, z,  -x, -y, -z, x,  -y, -z, x,  -y, z,  // bottom
    };
}

std::vector<uint32_t> boxIndices() {
    std::vector<uint32_t> idx;
    for (uint32_t f = 0; f < 6; ++f) {
        const uint32_t b = f * 4;
        for (uint32_t i : {0u, 1u, 2u, 2u, 3u, 0u}) idx.push_back(b + i);
    }
    return idx;
}

class Smoke3DApp final : public platform::App {
public:
    void onInit(rhi::Device& device) override {
        device_ = &device;
        showcase::showCameraHint();
        properties_ = core::PropertySystem::fromJsonFile(SHOWCASE_DIR "/config/smokeProperties3d.json");
        quality_.init(device, SHOWCASE_DIR "/config/quality.json", {&properties_});

        const std::vector<std::filesystem::path> includes{SHOWCASE_DIR "/shaders"};
        const std::string shaders = SHOWCASE_DIR "/shaders/";

        // WebGPU does not allow read-write storage in the fragment stage, so the simulation and
        // the renderer get separate layouts over the same buffers (read-only for rendering).
        using S = rhi::ShaderStage;
        using T = rhi::BindingType;
        const S vf = S::Vertex | S::Fragment;
        computeLayout_ = device.createBindGroupLayout(
            {{{kParams, T::UniformBuffer, S::Compute, false},
              {kIteration, T::UniformBuffer, S::Compute, true},
              {kVelocity, T::StorageBuffer, S::Compute, false},
              {kNextVelocity, T::StorageBuffer, S::Compute, false},
              {kObstacle, T::StorageBuffer, S::Compute, false},
              {kPressure, T::StorageBuffer, S::Compute, false},
              {kSmoke, T::StorageBuffer, S::Compute, false},
              {kNextSmoke, T::StorageBuffer, S::Compute, false}}});
        renderLayout_ = device.createBindGroupLayout(
            {{{kParams, T::UniformBuffer, vf, false},
              {kCamera, T::UniformBuffer, vf, false},
              {kVelocity, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kNextVelocity, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kObstacle, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kPressure, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kSmoke, T::ReadOnlyStorageBuffer, S::Fragment, false},
              {kNextSmoke, T::ReadOnlyStorageBuffer, S::Fragment, false}}});

        auto compute = [&](const char* name) {
            return std::make_unique<shader::ReloadableComputePipeline>(
                device, shaders + name, includes, std::vector<rhi::BindGroupLayout*>{computeLayout_.get()});
        };
        applyGravity_ = compute("applyGravity.comp");
        forceIncompressibility_ = compute("forceIncompressibility.comp");
        extrapolate_ = compute("extrapolate.comp");
        advectVelocities_ = compute("advectVelocities.comp");
        advectSmoke_ = compute("advectSmoke.comp");

        rhi::RenderPipelineDesc rp;
        rp.bindGroupLayouts = {renderLayout_.get()};
        rp.vertexBuffers = {{3 * sizeof(float), false, {{0, rhi::Format::RGB32Float, 0}}}};
        rp.colorFormats = {rhi::Format::RGBA8Unorm};
        rp.cullBackFaces = true;
        render_ = std::make_unique<shader::ReloadableRenderPipeline>(
            device, shaders + "cube.vert", shaders + "cube.frag", includes, rp);

        // The block layout comes from reflection, not from a C++ struct.
        for (const auto& b : applyGravity_->blocks())
            if (b.set == 0 && b.binding == kParams) paramsBlock_ = b;
        if (paramsBlock_.size == 0) throw std::runtime_error("SmokeParams block not found");

        const std::vector<uint32_t> indices = boxIndices();
        indexBuffer_ = device.createBuffer(
            {indices.size() * 4, rhi::BufferUsage::Index | rhi::BufferUsage::CopyDst, "box indices"});
        device.writeBuffer(*indexBuffer_, 0, std::as_bytes(std::span(indices)));

        const uint64_t uniformAlign = device.limits().minUniformBufferOffsetAlignment;
        iterationStride_ = rhi::alignUp(16, uniformAlign);
        cameraBuffer_ = device.createBuffer(
            {80, rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "camera"});
        paramsBuffer_ = device.createBuffer(
            {paramsBlock_.alignedSize(), rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "params"});

        resizeViewport({1024, 576});
        buildGrid(clampedResolution(properties_.get<glm::ivec3>("gridResolution")));
    }

    void onGui() override {
        showcase::performancePanel(dt_, quality_);
        ui::propertyPanel("Smoke", properties_, {10, 170}, {310, 470});
        if (cameraPanel_.show(camera_)) cameraPanel_.syncControls(camera_, orbit_, free_);
        const glm::uvec2 size = ui::sceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) pendingViewport_ = quality_.renderSize(size);
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        retired_.clear(); // ImGui has finished with last frame's textures

        if (input.wasPressed(platform::Key::F2)) useOrbit_ = !useOrbit_;
        if (useOrbit_) orbit_.update(camera_, input, dt);
        else free_.update(camera_, input, dt);

        // Hot reload of any pass
        bool reloaded = applyGravity_->update();
        reloaded |= forceIncompressibility_->update();
        reloaded |= extrapolate_->update();
        reloaded |= advectVelocities_->update();
        reloaded |= advectSmoke_->update();
        reloaded |= render_->update();
        (void)reloaded;

        if (pendingViewport_ != viewport_) resizeViewport(pendingViewport_);

        const glm::ivec3 wanted = properties_.get<glm::ivec3>("gridResolution");
        if (wanted != res_) {
            const glm::ivec3 clamped = clampedResolution(wanted);
            if (clamped != wanted) properties_.set<glm::ivec3>("gridResolution", clamped);
            if (clamped != res_) buildGrid(clamped);
        }
    }

    void onRender() override {
        writeUniforms();

        const glm::uvec3 groups = (glm::uvec3(res_) + kWorkgroup) / kWorkgroup; // covers res + 1
        const int totalIterations = properties_.get<int>("totalIterations");

        auto encoder = device_->createCommandEncoder();
        {
            auto pass = encoder->beginComputePass();
            // (p, q): which velocity / smoke buffer is "current".
            auto bind = [&](int vel, int smoke, uint32_t iteration) {
                const uint32_t offset = uint32_t(iteration * iterationStride_);
                pass->setBindGroup(0, *computeGroups_[vel][smoke], std::span(&offset, 1));
            };
            pass->setPipeline(applyGravity_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y, groups.z);

            // Two passes per iteration (checkerboard); each one sees its own iteration index
            // through a dynamic offset into the Iteration buffer.
            pass->setPipeline(forceIncompressibility_->pipeline());
            for (int i = 0; i < 2 * totalIterations; ++i) {
                bind(vel_, smoke_, i);
                pass->dispatch(groups.x, groups.y, groups.z);
            }

            pass->setPipeline(extrapolate_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y, groups.z);

            pass->setPipeline(advectVelocities_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y, groups.z);
            vel_ ^= 1; // the freshly advected velocity becomes current (replaces copyVelocityBuffer)

            pass->setPipeline(advectSmoke_->pipeline());
            bind(vel_, smoke_, 0);
            pass->dispatch(groups.x, groups.y, groups.z);
            smoke_ ^= 1; // replaces copySmokeBuffer
            pass->end();
        }
        {
            rhi::RenderPassDesc desc;
            desc.colorAttachments = {{color_.get(), rhi::LoadOp::Clear, {0.088f, 0.084f, 0.084f, 1.f}}};
            auto pass = encoder->beginRenderPass(desc);
            pass->setPipeline(render_->pipeline());
            pass->setBindGroup(0, *renderGroups_[vel_][smoke_]);
            pass->setVertexBuffer(0, *vertexBuffer_);
            pass->setIndexBuffer(*indexBuffer_, rhi::IndexFormat::Uint32);
            pass->drawIndexed(36);
            pass->end();
        }
        device_->submit(*encoder);
    }

private:
    glm::ivec3 clampedResolution(glm::ivec3 r) const {
        r = glm::max(r, glm::ivec3(1));
        const uint64_t limitFloats = device_->limits().maxStorageBufferBindingSize / sizeof(float);
        if (fieldSizes(r).velocityFloats <= limitFloats) return r;
        std::fprintf(stderr, "[smoke3d] %dx%dx%d exceeds the device's storage buffer limit\n", r.x, r.y, r.z);
        return res_.x > 0 ? res_ : glm::ivec3(32, 32, 128);
    }

    void fill(rhi::Buffer& buffer, uint64_t floats, float value) {
        std::vector<float> data(floats, value);
        device_->writeBuffer(buffer, 0, std::as_bytes(std::span(data)));
    }

    void buildGrid(glm::ivec3 res) {
        res_ = res;
        const auto sizes = fieldSizes(res);
        constexpr auto storage = rhi::BufferUsage::Storage | rhi::BufferUsage::CopyDst;
        auto make = [&](uint64_t floats, float value, const char* label) {
            auto b = device_->createBuffer({floats * sizeof(float), storage, label});
            fill(*b, floats, value);
            return b;
        };
        velocity_[0] = make(sizes.velocityFloats, 0.f, "velocity A");
        velocity_[1] = make(sizes.velocityFloats, 0.f, "velocity B");
        obstacle_ = make(sizes.scalarFloats, 1.f, "obstacle");
        pressure_ = make(sizes.scalarFloats, 1.f, "pressure");
        smoke_buf_[0] = make(sizes.scalarFloats, 1.f, "smoke A");
        smoke_buf_[1] = make(sizes.scalarFloats, 1.f, "smoke B");

        const auto vertices = boxVertices(glm::vec3(res));
        vertexBuffer_ = device_->createBuffer(
            {vertices.size() * 4, rhi::BufferUsage::Vertex | rhi::BufferUsage::CopyDst, "box vertices"});
        device_->writeBuffer(*vertexBuffer_, 0, std::as_bytes(std::span(vertices)));

        // The Iteration buffer holds one 256-byte slot per red-black pass. Sized for the
        // property's maximum so changing the iteration count never reallocates.
        int maxIterations = 100;
        for (const auto& p : properties_.all())
            if (p.name == "totalIterations" && p.max) maxIterations = int(*p.max);
        const uint64_t slots = 2 * uint64_t(maxIterations);
        iterationBuffer_ = device_->createBuffer(
            {slots * iterationStride_, rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "iteration"});
        std::vector<std::byte> bytes(slots * iterationStride_);
        for (uint64_t i = 0; i < slots; ++i) {
            const int32_t v = int32_t(i);
            std::memcpy(bytes.data() + i * iterationStride_, &v, 4);
        }
        device_->writeBuffer(*iterationBuffer_, 0, bytes);

        // Four bind groups per layout cover every (velocity, smoke) ping-pong state.
        const uint64_t paramsSize = paramsBlock_.alignedSize();
        for (int v = 0; v < 2; ++v) {
            for (int s = 0; s < 2; ++s) {
                const std::vector<rhi::BindGroupEntry> storage = {
                    {kVelocity, velocity_[v].get(), 0, 0},
                    {kNextVelocity, velocity_[v ^ 1].get(), 0, 0},
                    {kObstacle, obstacle_.get(), 0, 0},
                    {kPressure, pressure_.get(), 0, 0},
                    {kSmoke, smoke_buf_[s].get(), 0, 0},
                    {kNextSmoke, smoke_buf_[s ^ 1].get(), 0, 0},
                };
                rhi::BindGroupDesc compute;
                compute.layout = computeLayout_.get();
                compute.entries = {{kParams, paramsBuffer_.get(), 0, paramsSize},
                                   {kIteration, iterationBuffer_.get(), 0, 16}};
                compute.entries.insert(compute.entries.end(), storage.begin(), storage.end());
                computeGroups_[v][s] = device_->createBindGroup(compute);

                rhi::BindGroupDesc render;
                render.layout = renderLayout_.get();
                render.entries = {{kParams, paramsBuffer_.get(), 0, paramsSize},
                                  {kCamera, cameraBuffer_.get(), 0, 80}};
                render.entries.insert(render.entries.end(), storage.begin(), storage.end());
                renderGroups_[v][s] = device_->createBindGroup(render);
            }
        }
        vel_ = smoke_ = 0;
        properties_.set<bool>("reset", true); // initialise obstacles on the first frame
    }

    void writeUniforms() {
        // Simulation parameters, in the layout the shader reports.
        std::vector<std::byte> block(paramsBlock_.size);
        for (const auto& problem : properties_.writeToBlock(paramsBlock_, block)) warnOnce(problem);
        device_->writeBuffer(*paramsBuffer_, 0, block);
        // "reset" is a button: consumed after one frame.
        if (properties_.get<bool>("reset")) properties_.set<bool>("reset", false);

        const float aspect = float(viewport_.x) / float(viewport_.y);
        const glm::mat4 viewProj = camera_.projectionMatrix(aspect) * camera_.viewMatrix();
        float camera[20];
        std::memcpy(camera, glm::value_ptr(viewProj), 64);
        const glm::vec3 eye = camera_.eye();
        camera[16] = eye.x, camera[17] = eye.y, camera[18] = eye.z, camera[19] = 1.f;
        device_->writeBuffer(*cameraBuffer_, 0, std::as_bytes(std::span(camera)));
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
        std::fprintf(stderr, "[smoke3d] %s\n", message.c_str());
    }

    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_;
    showcase::QualityControl quality_;
    shader::BlockInfo paramsBlock_;
    uint64_t iterationStride_ = 256;

    core::PerspectiveCamera camera_{{-0.549534f, -0.369212f, 0.227356f}, {0, 0, 0}};
    core::OrbitalControls orbit_{0.005f, 0.1f, {0, 0, 0}};
    core::FreeControls free_{0.005f, 0.5f};
    bool useOrbit_ = true;
    showcase::CameraPanel cameraPanel_;

    std::unique_ptr<rhi::BindGroupLayout> computeLayout_, renderLayout_;
    std::unique_ptr<shader::ReloadableComputePipeline> applyGravity_, forceIncompressibility_,
        extrapolate_, advectVelocities_, advectSmoke_;
    std::unique_ptr<shader::ReloadableRenderPipeline> render_;

    glm::ivec3 res_{0};
    std::unique_ptr<rhi::Buffer> velocity_[2], smoke_buf_[2], obstacle_, pressure_;
    std::unique_ptr<rhi::Buffer> paramsBuffer_, iterationBuffer_, cameraBuffer_;
    std::unique_ptr<rhi::Buffer> vertexBuffer_, indexBuffer_;
    std::unique_ptr<rhi::BindGroup> computeGroups_[2][2], renderGroups_[2][2];
    int vel_ = 0, smoke_ = 0;

    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 viewport_{1, 1}, pendingViewport_{1, 1};
    float dt_ = 0;
    std::string lastWarning_;
};

} // namespace

int main() {
    platform::AppConfig config;
    config.title = "smoke3d";
    config.width = 1600;
    config.height = 900;
    config.requiresCompute = true;
    return platform::run(config, std::make_unique<Smoke3DApp>());
}
