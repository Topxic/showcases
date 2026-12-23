// Word Space: 20,000 English words as points in 3D, placed by a language model's embeddings so that
// words used in similar contexts are close together. From afar the most common word of a region stands for
// all words there, as an orb that glows with their number and splits up on the way in; a click compares a word with all others, and k-means finds groups, both live on the embeddings.
#include "Clusters.h"
#include "Merging.h"
#include "Motion.h"
#include "Panels.h"
#include "WordSet.h"

#include "plr/core/Camera.h"
#include "plr/core/Controls.h"
#include "plr/core/PropertySystem.h"
#include "plr/platform/App.h"
#include "plr/rhi/Device.h"
#include "plr/shader/ReloadablePipeline.h"
#include "plr/ui/Gui.h"

#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>

using namespace plr;
using namespace wordspace;

namespace {

constexpr glm::vec3 kBackground{0.055f, 0.06f, 0.075f};
constexpr glm::vec3 kUnassigned{0.55f, 0.57f, 0.6f};
constexpr float kOverview = 14.f, kNearest = 0.25f; // camera distance
/// How much further away than the middle of the picture words are at their darkest.
float fogDepth(float middle) { return std::max(middle, 6.f); }
constexpr int kNeighbours = 12;
constexpr int kWordsPerFrame = 2500; // of k-means: an iteration takes a few frames and can be followed

constexpr glm::vec3 rgb(uint32_t hex) {
    return glm::vec3((hex >> 16) & 255, (hex >> 8) & 255, hex & 255) / 255.f;
}
/// Neighbouring slots stay apart for colour-blind people too. More clusters than hues repeat them,
/// so every cluster also has its name in the picture and in the list.
constexpr std::array<glm::vec3, Clusters::kHues> kHues{rgb(0x338ced), rgb(0xe76624), rgb(0x00a888),
                                                       rgb(0xd28e05), rgb(0xe24d8b), rgb(0x0aac23),
                                                       rgb(0x9887ef), rgb(0xeb6263)};

/// Unrelated to the same meaning: one hue from the background to bright.
glm::vec3 similarityColor(float similarity) {
    const float t = std::clamp((similarity - 0.05f) / 0.55f, 0.f, 1.f);
    const glm::vec3 low = rgb(0x262b36), middle = rgb(0x2f78c8), high = rgb(0xd9ebff);
    return t < 0.5f ? glm::mix(low, middle, t * 2) : glm::mix(middle, high, t * 2 - 1);
}

ImU32 color(glm::vec3 c, float alpha = 1) { return ImGui::GetColorU32(ImVec4(c.x, c.y, c.z, alpha)); }

struct Orb { // vertex attributes of orb.vert
    glm::vec3 position;
    float radius;
    glm::vec3 color;
    float emittance;
    float opacity;
};

struct ViewBlock { // view.glsl
    glm::mat4 viewProjection;
    glm::vec4 eye, pixel;
};

class WordSpaceApp final : public platform::App {
public:
    void onInit(rhi::Device& device) override {
        device_ = &device;
        // Dragging in the scene turns it and must not move its window.
        ImGui::GetIO().ConfigWindowsMoveFromTitleBarOnly = true;
        ui::setSceneHint("Drag to turn, scroll to zoom in on the pointer, click a word",
                         "Drag to turn, pinch to zoom, tap a word");
        words_ = WordSet::load(SHOWCASE_DIR "/config/words.bin");
        properties_ = core::PropertySystem::fromJsonFile(SHOWCASE_DIR "/config/viewProperties.json");
        quality_.init(device, SHOWCASE_DIR "/config/quality.json", {&properties_});

        points_.resize(words_.size());
        labels_.assign(words_.size(), 0.f);
        for (int i = 0; i < words_.size(); ++i) points_[i].position = words_.position(i);

        layout_ = device.createBindGroupLayout({{{0, rhi::BindingType::UniformBuffer,
                                                  rhi::ShaderStage::Vertex | rhi::ShaderStage::Fragment, false}}});
        const std::string shaders = SHOWCASE_DIR "/shaders/";
        const std::vector<std::filesystem::path> includes{shaders};
        rhi::RenderPipelineDesc desc;
        desc.bindGroupLayouts = {layout_.get()};
        desc.colorFormats = {rhi::Format::RGBA8Unorm};
        desc.blendEnabled = true;
        gridPipeline_ = std::make_unique<shader::ReloadableRenderPipeline>(device, shaders + "grid.vert",
                                                                           shaders + "grid.frag", includes, desc);
        desc.vertexBuffers = {{sizeof(Orb), /*perInstance=*/true,
                               {{0, rhi::Format::RGBA32Float, offsetof(Orb, position)},
                                {1, rhi::Format::RGBA32Float, offsetof(Orb, color)},
                                {2, rhi::Format::R32Float, offsetof(Orb, opacity)}}}};
        orbPipeline_ = std::make_unique<shader::ReloadableRenderPipeline>(device, shaders + "orb.vert",
                                                                          shaders + "orb.frag", includes, desc);

        orbBuffer_ = device.createBuffer({size_t(words_.size()) * sizeof(Orb),
                                          rhi::BufferUsage::Vertex | rhi::BufferUsage::CopyDst, "orbs"});
        viewBuffer_ = device.createBuffer(
            {sizeof(ViewBlock), rhi::BufferUsage::Uniform | rhi::BufferUsage::CopyDst, "view"});
        rhi::BindGroupDesc group;
        group.layout = layout_.get();
        group.entries = {{0, viewBuffer_.get(), 0, sizeof(ViewBlock)}};
        bindGroup_ = device.createBindGroup(group);

        camera_.setNearFar(0.02f, 200.f);
        resizeViewport(ui::initialViewportSize());
        cluster();
    }

    void onGui() override {
        // Share the height below the first panel, so that all fit next to a small scene.
        const float height = std::max(ImGui::GetMainViewport()->WorkSize.y - 180, 300.f);
        const float wordHeight = 0.42f * height, clusterHeight = 0.36f * height;
        showcase::performancePanel(dt_, quality_);
        wordPanel({10, 170}, {310, wordHeight - 10});
        clusterPanel({10, 170 + wordHeight}, {310, clusterHeight - 10});
        ui::propertyPanel("View", properties_, {10, 170 + wordHeight + clusterHeight},
                          {310, height - wordHeight - clusterHeight}, [this] {
                              ImGui::SameLine();
                              if (ImGui::Button("Show all")) showAll();
                              ImGui::SameLine();
                              ImGui::Checkbox("Grid", &grid_);
                          });

        const glm::uvec2 size = ui::beginSceneViewport("Scene", *color_);
        if (size.x > 0 && size.y > 0) {
            pendingViewport_ = quality_.renderSize(size);
            drawScene();
        }
        ui::endSceneViewport();
    }

    void onUpdate(float dt, const platform::InputState& input) override {
        dt_ = dt;
        retired_.clear(); // ImGui has finished with last frame's textures
        gridPipeline_->update();
        orbPipeline_->update();
        if (pendingViewport_ != viewport_) resizeViewport(pendingViewport_);

        const int count = std::min(properties_.get<int>("wordCount"), words_.size());
        if (count != clusters_.words()) {
            if (selected_ >= count) select(-1);
            else if (selected_ >= 0) select(selected_, /*fly=*/false);
            cluster();
        }
        // Which words may merge depends on their cluster while only one is shown.
        if (clusters_.step(kWordsPerFrame) && only_ >= 0) merge();
        moveCamera(dt, input);
        updateWords(dt);
    }

    void onRender() override {
        ViewBlock view;
        view.viewProjection = viewProjection();
        view.eye = glm::vec4(camera_.eye(), glm::distance(camera_.eye(), camera_.center()));
        view.pixel = glm::vec4(2.f / glm::vec2(viewport_), 0, 0);
        device_->writeBuffer(*viewBuffer_, 0, std::as_bytes(std::span(&view, 1)));
        collectOrbs();
        if (!orbs_.empty()) device_->writeBuffer(*orbBuffer_, 0, std::as_bytes(std::span(orbs_)));

        auto encoder = device_->createCommandEncoder();
        rhi::RenderPassDesc desc;
        desc.colorAttachments = {
            {color_.get(), rhi::LoadOp::Clear, {kBackground.x, kBackground.y, kBackground.z, 1.f}}};
        auto pass = encoder->beginRenderPass(desc);
        if (grid_) {
            pass->setPipeline(gridPipeline_->pipeline());
            pass->setBindGroup(0, *bindGroup_);
            pass->draw(6);
        }
        if (!orbs_.empty()) {
            pass->setPipeline(orbPipeline_->pipeline());
            pass->setBindGroup(0, *bindGroup_);
            pass->setVertexBuffer(0, *orbBuffer_);
            pass->draw(6, uint32_t(orbs_.size()));
        }
        pass->end();
        device_->submit(*encoder);
    }

private:
    // ---- State --------------------------------------------------------------------------------

    void cluster() { // starts over; onUpdate does the work
        only_ = -1;
        clusters_.start(words_, std::min(properties_.get<int>("wordCount"), words_.size()), clusterCount_, seed_);
        merge();
    }

    /// Finds out anew which words can stand for which others. While one cluster is shown alone, its
    /// words do not disappear in others.
    void merge() {
        std::vector<glm::vec3> positions(clusters_.words());
        std::vector<uint8_t> groups;
        for (int i = 0; i < clusters_.words(); ++i) positions[i] = target(i);
        if (only_ >= 0)
            for (int i = 0; i < clusters_.words(); ++i) groups.push_back(clusters_.of(i) == only_);
        merging_.build(positions, groups);
    }
    void showOnly(int cluster) {
        if (cluster == only_) return;
        only_ = cluster;
        merge();
    }

    void select(int word, bool fly = true) {
        selected_ = word;
        similarities_.clear();
        neighbours_.clear();
        if (word < 0) return;
        const int count = std::min(properties_.get<int>("wordCount"), words_.size());
        similarities_ = words_.similarities(word, count);
        neighbours_ = nearest(similarities_, word, kNeighbours);
        showOnly(-1);
        if (fly) flyTo(target(word), std::min(glm::distance(camera_.eye(), camera_.center()), 5.f));
    }

    void flyTo(glm::vec3 center, float distance) {
        flight_ = {center, distance};
        turning_ = false;
    }
    void showAll() {
        select(-1);
        showOnly(-1);
        flyTo(glm::vec3(0), kOverview);
    }

    void arrange(bool mainDirections) {
        mainDirections_ = mainDirections;
        merge();
        if (selected_ >= 0) flyTo(target(selected_), glm::distance(camera_.eye(), camera_.center()));
        else flyTo(glm::vec3(0), kOverview);
    }

    /// Where the word belongs in the current arrangement.
    glm::vec3 target(int word) const {
        return mainDirections_ ? words_.mainDirections(word) : words_.position(word);
    }

    void moveCamera(float dt, const platform::InputState& input) {
        glm::vec3 center = orbit_.center(), eye = camera_.eye();
        float distance = glm::distance(eye, center);

        const float zoom = std::log(0.88f) * input.scroll() - std::log(input.touchZoom());
        if (zoom != 0) {
            flight_.reset();
            turning_ = false;
        }
        const float factor = std::exp(motion_.zoom(zoom, dt));
        if (factor != 1) {
            const float wanted = std::clamp(distance * factor, kNearest, 1.6f * kOverview);
            const float f = wanted / distance;
            if (selected_ >= 0) { // stays in the middle, see below
                eye = center + (eye - center) * f;
            } else if (f < 1) {
                const glm::vec3 pivot = zoomPivot(center);
                center = pivot + (center - pivot) * f;
                eye = pivot + (eye - pivot) * f;
            } else { // back out, so that the whole cloud is in the middle again at its distance
                const float left = kOverview - distance;
                const float home = left > 0 ? std::clamp((wanted - distance) / left, 0.f, 1.f) : 1.f;
                const glm::vec3 view = (eye - center) * f;
                center = glm::mix(center, glm::vec3(0), home);
                eye = center + view;
            }
            distance = wanted;
        }
        if (flight_) {
            const float t = 1 - std::exp(-5 * dt);
            const glm::vec3 direction = (eye - center) / distance;
            center = glm::mix(center, flight_->center, t);
            distance = glm::mix(distance, flight_->distance, t);
            eye = center + direction * distance;
            if (glm::distance(center, flight_->center) < 0.002f * distance &&
                std::abs(distance - flight_->distance) < 0.002f * distance)
                flight_.reset();
        } else if (selected_ >= 0) { // the camera turns and zooms around the selected word
            const glm::vec3 shift = (target(selected_) - center) * (1 - std::exp(-5 * dt));
            center += shift;
            eye += shift;
        }
        camera_.setEye(eye);
        orbit_.setCenter(center);

        // The left button turns as well as the right one.
        const bool held = input.isDown(platform::MouseButton::Left) || input.isDown(platform::MouseButton::Right);
        glm::vec2 drag(input.touchDragX(), input.touchDragY());
        const bool dragging = held || drag != glm::vec2(0);
        if (held) drag += glm::vec2(input.mouseDeltaX(), input.mouseDeltaY());
        if (dragging) turning_ = false;
        glm::vec2 by = motion_.turn(drag, dragging, dt);
        if (turning_) by.x += 12.f * dt;
        platform::InputState turn; // nothing but the turn: zooming is done above
        turn.addTouchDrag(by.x, by.y);
        orbit_.update(camera_, turn, dt);
    }

    /// Where zooming in leads: the word under the pointer, else the point under it that is as far
    /// away as the middle of the picture.
    glm::vec3 zoomPivot(glm::vec3 center) const {
        if (hovered_ >= 0) return points_[hovered_].position;
        if (!pointer_) return center;
        const glm::vec3 forward = glm::normalize(center - camera_.eye());
        const glm::vec3 right = glm::normalize(glm::cross(forward, camera_.up())), up = glm::cross(right, forward);
        const glm::vec2 ndc = (*pointer_ - sceneMin_) / sceneSize_ * 2.f - 1.f;
        const float tangent = std::tan(glm::radians(camera_.fovDegrees()) / 2) * glm::distance(center, camera_.eye());
        return center + right * (ndc.x * tangent * sceneSize_.x / sceneSize_.y) - up * (ndc.y * tangent);
    }

    bool highlighted(int word) const {
        return word == selected_ || std::find(neighbours_.begin(), neighbours_.end(), word) != neighbours_.end();
    }

    /// Pixels on screen per unit at a distance of 1.
    float focalLength() const {
        return 0.5f * sceneSize_.y / std::tan(glm::radians(camera_.fovDegrees()) / 2);
    }

    /// Splits and merges the orbs for the current distance, and moves everything smoothly to where
    /// it should be.
    void updateWords(float dt) {
        const float fast = 1 - std::exp(-10 * dt), t = 1 - std::exp(-7 * dt);
        const float focal = focalLength(), mergeBelow = properties_.get<float>("mergeDistance");
        const int n = clusters_.words();
        apart_.resize(n);
        light_.resize(n);
        for (int i = 0; i < n; ++i) { // parents come before their children
            Point& p = points_[i];
            const int parent = merging_.parent(i);
            const glm::vec3 own = target(i);
            float apart = 1;
            if (parent >= 0 && !highlighted(i))
                apart = Merging::apart(merging_.gap(i) * focal / std::max(glm::distance(own, camera_.eye()), 0.01f),
                                       mergeBelow);
            p.apart += (apart - p.apart) * fast;
            if (std::abs(apart - p.apart) < 1e-3f) p.apart = apart;
            apart_[i] = p.apart;
            // On the way it comes out of its parent.
            const glm::vec3 place = parent >= 0 ? glm::mix(points_[parent].position, own, p.apart) : own;
            p.position += (place - p.position) * fast;

            glm::vec3 color = kUnassigned;
            float opacity = 1;
            const int c = clusters_.of(i);
            if (selected_ >= 0) color = similarityColor(i < int(similarities_.size()) ? similarities_[i] : 0.f);
            else if (colorClusters_ && c >= 0) color = kHues[clusters_[c].hue];
            if (only_ >= 0 && c != only_) opacity = 0.1f;
            p.color += (color - p.color) * t;
            p.opacity += (opacity - p.opacity) * t;
            light_[i] = p.color;
        }
        merging_.count(apart_, count_);
        // The light of an orb is that of all its words.
        for (int i = n - 1; i >= 0; --i)
            if (const int parent = merging_.parent(i); parent >= 0) {
                light_[parent] += light_[i] * (1 - apart_[i]);
                light_[i] *= apart_[i];
            }
    }

    /// 0 for one word to 1 for a thousand and more: we see brightness in ratios.
    float emittance(int word) const {
        return std::clamp(std::log2(std::max(count_[word], 1.f)) / 10.f, 0.f, 1.f);
    }

    /// Everything that can be seen, far ones first, because near ones shine over them.
    void collectOrbs() {
        order_.clear();
        for (int i = 0; i < clusters_.words(); ++i)
            if (apart_[i] > 0.02f) order_.push_back({-glm::distance(points_[i].position, camera_.eye()), i});
        std::sort(order_.begin(), order_.end());
        const float middle = glm::distance(camera_.eye(), camera_.center());
        // Sizes are given for a picture as large as on screen.
        const float scale = sceneSize_.y > 0 ? float(viewport_.y) / sceneSize_.y : 1.f;
        orbs_.clear();
        for (const auto& [distance, i] : order_) {
            const Point& p = points_[i];
            const float far = std::clamp((-distance - middle) / fogDepth(middle), 0.f, 1.f);
            // Its own colour for the word that names it, and the mixture for the ones inside.
            const glm::vec3 inside = light_[i] / std::max(count_[i], 1e-3f);
            orbs_.push_back({p.position, scale * radius(i, -distance), glm::mix(inside, p.color, 0.6f), emittance(i),
                             std::min(p.apart * 1.5f, 1.f) * p.opacity * (1 - 0.7f * far)});
        }
    }

    /// Of the core of an orb, in pixels on screen.
    float radius(int word, float distance) const {
        // Weaker than real perspective, so that near orbs do not cover the picture.
        const float middle = glm::distance(camera_.center(), camera_.eye());
        const float perspective = std::clamp(std::pow(middle / std::max(distance, 1e-3f), 0.5f), 0.5f, 2.2f);
        const float emphasis = word == selected_ ? 1.6f : highlighted(word) ? 1.3f : 1.f;
        return properties_.get<float>("pointSize") * (1 + 2.4f * emittance(word)) * emphasis * perspective;
    }

    // ---- Drawing over the scene ---------------------------------------------------------------

    glm::mat4 viewProjection() const {
        return camera_.projectionMatrix(float(viewport_.x) / float(viewport_.y)) * camera_.viewMatrix();
    }

    struct Projected {
        glm::vec2 at;
        float radius;   // of the core
        float distance; // to the camera
        float visible;  // 0 to 1
        bool inside;    // the picture
    };

    Projected project(const glm::mat4& matrix, glm::vec3 position) const {
        const glm::vec4 clip = matrix * glm::vec4(position, 1);
        if (clip.w <= camera_.nearPlane()) return {{}, 0, 0, 0, false};
        const glm::vec2 ndc = glm::vec2(clip) / clip.w;
        return {sceneMin_ + sceneSize_ * glm::vec2(0.5f + 0.5f * ndc.x, 0.5f - 0.5f * ndc.y), 0,
                glm::distance(position, camera_.eye()), 1, std::abs(ndc.x) < 1 && std::abs(ndc.y) < 1};
    }

    /// Labels, links to the neighbours, and what the pointer does. Between begin- and endSceneViewport.
    void drawScene() {
        const ImVec2 min = ImGui::GetItemRectMin(), size = ImGui::GetItemRectSize();
        sceneMin_ = {min.x, min.y};
        sceneSize_ = {size.x, size.y};
        const ImGuiIO& io = ImGui::GetIO();
        const bool over = ui::sceneHovered();
        pointer_.reset();
        if (over) pointer_ = glm::vec2(io.MousePos.x, io.MousePos.y);

        const glm::mat4 matrix = viewProjection();
        projected_.assign(clusters_.words(), {});
        for (int i = 0; i < clusters_.words() && i < int(count_.size()); ++i) {
            if (apart_[i] <= 0.02f) continue;
            projected_[i] = project(matrix, points_[i].position);
            projected_[i].visible = apart_[i];
            projected_[i].radius = radius(i, projected_[i].distance);
        }

        ImDrawList& draw = *ImGui::GetWindowDrawList();
        draw.PushClipRect(min, {min.x + size.x, min.y + size.y}, true);
        drawLinks(draw);
        boxes_.clear();
        if (selected_ < 0 && colorClusters_ && clusters_.iterations() > 0) drawClusterNames(draw, matrix);
        drawLabels(draw);
        drawAxes(draw);
        draw.PopClipRect();
        pick();
    }

    void drawLinks(ImDrawList& draw) {
        if (selected_ < 0 || projected_[selected_].visible <= 0) return;
        const glm::vec2 from = projected_[selected_].at;
        for (const int n : neighbours_) {
            const glm::vec2 to = projected_[n].at;
            if (projected_[n].visible <= 0) continue;
            const float strength = std::clamp(similarities_[n] * 1.2f, 0.25f, 0.9f);
            draw.AddLine({from.x, from.y}, {to.x, to.y}, color(similarityColor(similarities_[n]), strength), 1.5f);
        }
        draw.AddCircle({from.x, from.y}, projected_[selected_].radius + 4, IM_COL32_WHITE, 0, 2.f);
    }

    struct Box {
        glm::vec2 min, max;
        int word;
    };
    bool isFree(const Box& box) const {
        return std::none_of(boxes_.begin(), boxes_.end(), [&](const Box& o) {
            return box.min.x < o.max.x && o.min.x < box.max.x && box.min.y < o.max.y && o.min.y < box.max.y;
        });
    }

    std::string clusterName(int c, int words) const {
        std::string name;
        for (const int w : clusters_[c].typical)
            if (words-- > 0) name += (name.empty() ? "" : ", ") + words_.text(w);
        return name.empty() ? "empty" : name;
    }

    /// In the overview only: closer, the words speak for themselves.
    void drawClusterNames(ImDrawList& draw, const glm::mat4& matrix) {
        const float distance = glm::distance(camera_.eye(), camera_.center());
        const float alpha = std::clamp((distance - 0.45f * kOverview) / (0.2f * kOverview), 0.f, 1.f);
        if (alpha <= 0 || mainDirections_) return;
        const float font = ImGui::GetFontSize();
        for (int c = 0; c < clusters_.count(); ++c) {
            if (clusters_[c].count == 0 || (only_ >= 0 && only_ != c)) continue;
            const Projected p = project(matrix, clusters_[c].middle);
            if (!p.inside) continue;
            const std::string name = clusterName(c, 2);
            const ImVec2 text = ImGui::GetFont()->CalcTextSizeA(font, 1e6f, 0, name.c_str());
            const glm::vec2 half(text.x / 2 + 16, text.y / 2 + 4);
            const Box box{p.at - half, p.at + half, -1};
            if (!isFree(box)) continue;
            boxes_.push_back(box);
            const glm::vec3 hue = kHues[clusters_[c].hue];
            draw.AddRectFilled({box.min.x, box.min.y}, {box.max.x, box.max.y}, color(kBackground, 0.45f * alpha), 6);
            draw.AddRect({box.min.x, box.min.y}, {box.max.x, box.max.y}, color(hue, 0.8f * alpha), 6);
            draw.AddCircleFilled({box.min.x + 11, p.at.y}, 4, color(hue, alpha));
            draw.AddText(ImGui::GetFont(), font, {box.min.x + 20, p.at.y - text.y / 2},
                         IM_COL32(255, 255, 255, int(255 * alpha)), name.c_str());
        }
    }

    /// Labels for the words that matter most in this view, as far as there is room. They fade in and
    /// out, as turning the cloud changes which ones fit.
    void drawLabels(ImDrawList& draw) {
        int left = properties_.get<int>("maxLabels");
        const float t = 1 - std::exp(-10 * dt_);
        const float middle = glm::distance(camera_.center(), camera_.eye());
        auto label = [&](int word, bool always) {
            const Projected& p = projected_[word];
            const bool candidate = p.inside && p.visible > 0.5f && (always || left > 0) &&
                                   (always || only_ < 0 || clusters_.of(word) == only_);
            if (!candidate && labels_[word] < 0.02f) {
                labels_[word] = 0;
                return;
            }
            const std::string& text = words_.text(word);
            const float font = ImGui::GetFontSize();
            const ImVec2 size = ImGui::GetFont()->CalcTextSizeA(font, 1e6f, 0, text.c_str());
            // The selected word's goes above it: its links and neighbours are all around.
            const glm::vec2 at = glm::round(p.at + (word == selected_ ? glm::vec2(-size.x / 2, -p.radius - 6 - size.y)
                                                           : glm::vec2(p.radius + 3, -size.y / 2)));
            const Box box{at - glm::vec2(2, 0), at + glm::vec2(size.x + 2, size.y), word};
            const bool shown = candidate && isFree(box);
            if (shown) {
                boxes_.push_back(box);
                if (!always) --left;
            }
            float& alpha = labels_[word];
            alpha += ((shown ? 1.f : 0.f) - alpha) * t;
            if (alpha < 0.02f || !p.inside) return;
            float strength = alpha;
            if (!always) strength *= 1 - 0.6f * std::clamp((p.distance - middle) / fogDepth(middle), 0.f, 1.f);
            if (selected_ >= 0 && !always) strength *= 0.45f; // the comparison comes first
            const int a = int(235 * strength);
            draw.AddText(ImGui::GetFont(), font, {at.x + 1, at.y + 1}, color(kBackground, strength), text.c_str());
            draw.AddText(ImGui::GetFont(), font, {at.x, at.y}, IM_COL32(236, 238, 242, a), text.c_str());
        };
        if (selected_ >= 0) label(selected_, true);
        for (const int n : neighbours_) label(n, true);
        if (hovered_ >= 0 && hovered_ < clusters_.words() && !highlighted(hovered_)) label(hovered_, true);

        // First the orbs with many words and much room around them, but near ones before far ones.
        order_.clear();
        for (int i = 0; i < clusters_.words(); ++i)
            if ((labels_[i] > 0 || (projected_[i].inside && projected_[i].visible > 0.5f)) && i != hovered_ &&
                !highlighted(i))
                order_.push_back({projected_[i].distance * projected_[i].distance /
                                      (merging_.gap(i) * std::sqrt(std::max(count_[i], 1.f))),
                                  i});
        std::sort(order_.begin(), order_.end());
        for (const auto& [priority, i] : order_) label(i, false);
    }

    /// Which way the axes of the grid point, in the corner of the picture as in 3D programs.
    void drawAxes(ImDrawList& draw) const {
        if (!grid_) return;
        const glm::mat4 view = camera_.viewMatrix();
        const glm::vec2 middle = sceneMin_ + glm::vec2(sceneSize_.x - 50, 50);
        constexpr float kLength = 30;
        struct Axis {
            float depth;
            int axis;
            bool positive;
        };
        std::array<Axis, 6> axes;
        for (int i = 0; i < 6; ++i) axes[i] = {(i < 3 ? 1.f : -1.f) * view[i % 3].z, i % 3, i < 3};
        std::sort(axes.begin(), axes.end(), [](const Axis& a, const Axis& b) { return a.depth < b.depth; });
        constexpr std::array<glm::vec3, 3> kColors{rgb(0xf0505c), rgb(0x8ccc40), rgb(0x4a90f0)};
        constexpr std::array<const char*, 3> kNames{"X", "Y", "Z"};
        for (const Axis& a : axes) {
            const glm::vec2 direction = (a.positive ? 1.f : -1.f) * glm::vec2(view[a.axis].x, -view[a.axis].y);
            const glm::vec2 tip = middle + kLength * direction;
            const float alpha = 0.75f + 0.25f * a.depth;
            if (!a.positive) {
                draw.AddCircleFilled({tip.x, tip.y}, 5, color(glm::mix(kBackground, kColors[a.axis], 0.35f), alpha));
                continue;
            }
            draw.AddLine({middle.x, middle.y}, {tip.x, tip.y}, color(kColors[a.axis], alpha), 2);
            draw.AddCircleFilled({tip.x, tip.y}, 9, color(kColors[a.axis], alpha));
            const ImVec2 size = ImGui::CalcTextSize(kNames[a.axis]);
            draw.AddText({std::round(tip.x - size.x / 2), std::round(tip.y - size.y / 2)}, color(kBackground),
                         kNames[a.axis]);
        }
    }

    /// The word under the pointer: hovering describes it, a click selects it.
    void pick() {
        hovered_ = -1;
        const ImGuiIO& io = ImGui::GetIO();
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) pressedInScene_ = pointer_.has_value();
        if (!pointer_) return;
        for (const Box& b : boxes_)
            if (b.word >= 0 && pointer_->x >= b.min.x && pointer_->x <= b.max.x && pointer_->y >= b.min.y &&
                pointer_->y <= b.max.y)
                hovered_ = b.word;
        if (hovered_ < 0) {
            float best = 10; // pixels from the edge of the point
            for (int i = 0; i < clusters_.words(); ++i) {
                const Projected& p = projected_[i];
                if (!p.inside || p.visible < 0.3f) continue;
                const float d = glm::distance(p.at, *pointer_) - p.radius;
                if (d < best) best = d, hovered_ = i;
            }
        }
        const float moved = io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Left];
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && pressedInScene_ && moved < 25) {
            if (hovered_ >= 0) select(hovered_);
            else select(-1);
        } else if (hovered_ >= 0 && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImGui::BeginTooltip();
            ImGui::TextUnformatted(words_.text(hovered_).c_str());
            ImGui::TextDisabled("Number %d by frequency", hovered_ + 1);
            if (const int inside = int(std::lround(count_[hovered_])) - 1; inside > 0)
                ImGui::TextDisabled("Stands for %d more around it", inside);
            if (selected_ >= 0 && hovered_ != selected_)
                ImGui::TextDisabled("%.2f similar to %s", similarities_[hovered_], words_.text(selected_).c_str());
            if (const int c = clusters_.of(hovered_); c >= 0 && clusters_.iterations() > 0)
                ImGui::TextDisabled("Cluster: %s", clusterName(c, 3).c_str());
            ImGui::EndTooltip();
        }
    }

    // ---- Panels -------------------------------------------------------------------------------

    void wordPanel(glm::vec2 at, glm::vec2 size) {
        if (ui::beginPanel("Similar words", at, size)) {
            if (selected_ < 0) {
                ImGui::TextWrapped("Click a word to see which others are used in similar contexts. Or try:");
                ui::Flow row;
                for (const char* example : {"music", "london", "python", "happy", "coffee", "einstein"})
                    if (const int word = words_.find(example); word >= 0 && word < clusters_.words())
                        if (row.button(example)) select(word);
            } else {
                ImGui::AlignTextToFramePadding();
                ImGui::Text("%s", words_.text(selected_).c_str());
                ImGui::SameLine();
                ImGui::TextDisabled("number %d", selected_ + 1);
                ImGui::SameLine();
                const bool clear = ImGui::Button("Clear");
                const std::vector<int> neighbours = neighbours_; // a click replaces them
                int clicked = -1;
                for (const int n : neighbours) {
                    ImGui::PushID(n);
                    const ImVec2 from = ImGui::GetCursorScreenPos();
                    const float width = ImGui::GetContentRegionAvail().x, line = ImGui::GetTextLineHeight();
                    if (ImGui::Selectable("##word", false)) clicked = n;
                    ImDrawList& draw = *ImGui::GetWindowDrawList();
                    const ImU32 ink = ImGui::GetColorU32(ImGuiCol_Text);
                    draw.AddText(from, ink, words_.text(n).c_str());
                    const float bar = from.x + width * 0.5f, end = from.x + width - 40;
                    const float value = std::clamp(similarities_[n], 0.f, 1.f);
                    draw.AddRectFilled({bar, from.y + line * 0.3f}, {bar + (end - bar) * value, from.y + line * 0.75f},
                                       color(rgb(0x338ced)), 2);
                    char number[8];
                    std::snprintf(number, sizeof number, "%.2f", similarities_[n]);
                    draw.AddText({end + 6, from.y}, ink, number);
                    ImGui::PopID();
                }
                if (clicked >= 0) select(clicked);
                else if (clear) select(-1);
            }
        }
        ui::endPanel();
    }

    void clusterPanel(glm::vec2 at, glm::vec2 size) {
        if (ui::beginPanel("Clusters", at, size)) {
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.55f);
            if (ImGui::SliderInt("Number", &clusterCount_, 2, 24, "%d", ImGuiSliderFlags_AlwaysClamp)) cluster();
            ui::Flow row;
            if (row.button("Cluster again")) ++seed_, cluster();
            row.checkbox("Colours", &colorClusters_);
            if (clusters_.settled()) ImGui::TextDisabled("Settled after %d rounds", clusters_.iterations());
            else ImGui::TextDisabled("Round %d, %d words moved", clusters_.iterations() + 1, clusters_.changed());

            for (int c = 0; c < clusters_.count() && clusters_.iterations() > 0; ++c) {
                ImGui::PushID(c);
                const ImVec2 from = ImGui::GetCursorScreenPos();
                const float line = ImGui::GetTextLineHeight();
                if (ImGui::Selectable("##cluster", only_ == c)) {
                    const bool show = only_ != c;
                    select(-1);
                    showOnly(show ? c : -1);
                    colorClusters_ = true;
                    if (show && !mainDirections_) flyTo(clusters_[c].middle, 0.6f * kOverview);
                }
                ImDrawList& draw = *ImGui::GetWindowDrawList();
                draw.AddCircleFilled({from.x + 7, from.y + line / 2}, 5, color(kHues[clusters_[c].hue]));
                draw.AddText({from.x + 18, from.y}, ImGui::GetColorU32(ImGuiCol_Text), clusterName(c, 3).c_str());
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%d words", clusters_[c].count);
                ImGui::PopID();
            }
            ImGui::Separator();
            ImGui::TextUnformatted("Arrange by");
            if (ImGui::RadioButton("Similar contexts (UMAP)", !mainDirections_)) arrange(false);
            if (ImGui::RadioButton("Main directions (PCA)", mainDirections_)) arrange(true);
        }
        ui::endPanel();
    }

    void resizeViewport(glm::uvec2 size) {
        // In portrait format the width decides how much of the cloud is in view.
        const float aspect = std::min(float(size.x) / float(size.y), 1.f);
        camera_.setFovDegrees(std::min(glm::degrees(2 * std::atan(std::tan(glm::radians(25.f)) / aspect)), 85.f));
        if (color_) retired_.push_back(std::move(color_));
        rhi::TextureDesc desc;
        desc.width = size.x;
        desc.height = size.y;
        desc.format = rhi::Format::RGBA8Unorm;
        desc.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::Sampled;
        desc.label = "scene color";
        color_ = device_->createTexture(desc);
        viewport_ = pendingViewport_ = size;
    }

    rhi::Device* device_ = nullptr;
    core::PropertySystem properties_;
    showcase::QualityControl quality_;

    WordSet words_;
    Clusters clusters_;
    int clusterCount_ = 16;
    uint32_t seed_ = 1;
    bool colorClusters_ = true, mainDirections_ = false;
    int only_ = -1; // the one cluster to show

    int selected_ = -1, hovered_ = -1;
    std::vector<float> similarities_; // of all words to the selected one
    std::vector<int> neighbours_;

    struct Flight {
        glm::vec3 center;
        float distance;
    };
    core::PerspectiveCamera camera_{{0.35f * kOverview, -0.88f * kOverview, 0.32f * kOverview}, {0, 0, 0}};
    core::OrbitalControls orbit_{0.005f, 0.f, {0, 0, 0}};
    std::optional<Flight> flight_;
    Motion motion_;
    bool turning_ = true; // slowly, until the first input

    struct Point { // what is shown of a word, on its way to what should be
        glm::vec3 position{0}, color = kUnassigned;
        float apart = 0, opacity = 1;
    };
    std::vector<Point> points_;
    Merging merging_;
    std::vector<float> apart_, count_; // of the words that are not merged; how many each stands for
    std::vector<glm::vec3> light_;     // the sum of their colours
    std::vector<Orb> orbs_;            // to draw this frame
    bool grid_ = true;

    std::vector<Projected> projected_;
    std::vector<float> labels_; // opacity
    std::vector<std::pair<float, int>> order_; // of drawing, first come first served
    std::vector<Box> boxes_;    // what labels cover this frame
    glm::vec2 sceneMin_{0}, sceneSize_{0};
    std::optional<glm::vec2> pointer_;
    bool pressedInScene_ = false;

    std::unique_ptr<rhi::BindGroupLayout> layout_;
    std::unique_ptr<shader::ReloadableRenderPipeline> gridPipeline_, orbPipeline_;
    std::unique_ptr<rhi::Buffer> orbBuffer_, viewBuffer_;
    std::unique_ptr<rhi::BindGroup> bindGroup_;
    std::unique_ptr<rhi::Texture> color_;
    std::vector<std::unique_ptr<rhi::Texture>> retired_;
    glm::uvec2 viewport_{1, 1}, pendingViewport_{1, 1};
    float dt_ = 0;
};

} // namespace

int main() {
    platform::AppConfig config;
    config.title = "wordspace";
    config.width = 1600;
    config.height = 900;
    return platform::run(config, std::make_unique<WordSpaceApp>());
}
