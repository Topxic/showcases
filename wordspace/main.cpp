// Word Space: 20,000 English words as points in 3D, placed by a language model's embeddings so that
// words used in similar contexts are close together. From afar the most common word of a region stands for
// all words there, as an orb that glows with their number and splits up on the way in; a click compares a word
// with all others, formulas such as "king - man + woman" make new points, and k-means finds groups, all live
// on the embeddings.
#include "Arm.h"
#include "Clusters.h"
#include "Combine.h"
#include "PlaneVolume.h"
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
#include "plr/ui/TextField.h"

#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <utility>

using namespace plr;
using namespace wordspace;

namespace {

constexpr glm::vec3 kBackground{0.055f, 0.06f, 0.075f};
constexpr glm::vec3 kUnassigned{0.55f, 0.57f, 0.6f};
constexpr float kOverview = 14.f, kNearest = 0.25f; // camera distance
/// How much further away than the middle of the picture words are at their darkest.
float fogDepth(float middle) { return std::max(middle, 6.f); }
constexpr int kNeighbours = 12, kNearPlane = 20, kMostNearPlane = 100;
constexpr int kMostCombined = 12; // points of the user, the oldest go first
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

constexpr glm::vec3 kAdded = rgb(0xffc857), kSubtracted = rgb(0xff6f61); // the words of a formula
constexpr glm::vec3 kVolume = rgb(0x5fc9d8); // around a plane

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
        for (int i = 0; i < words_.size(); ++i) points_[i].position = target(i);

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

        orbBuffer_ = device.createBuffer({size_t(words_.size() + kMostCombined) * sizeof(Orb),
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

        applyWordCount();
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

    void applyWordCount() {
        const int count = shownWords();
        if (count == clusters_.words()) return;
        if (selected_ >= count) select(-1);
        else if (selected_ >= 0) select(selected_, /*fly=*/false);
        cluster();
        calculateAgain();
    }
    int shownWords() const { return std::min(properties_.get<int>("wordCount"), words_.size()); }

    void cluster() { // starts over; onUpdate does the work
        only_ = -1;
        clusters_.start(words_, shownWords(), clusterCount_, seed_);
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
        chosen_ = -1;
        similarities_.clear();
        neighbours_.clear();
        if (word < 0) return;
        similarities_ = words_.similarities(word, shownWords());
        neighbours_ = nearest(similarities_, word, kNeighbours);
        showOnly(-1);
        if (fly) flyTo(target(word), std::min(glm::distance(camera_.eye(), camera_.center()), 5.f));
    }

    /// A point made from words, the path between two of them or the plane through three.
    struct Combined {
        Formula formula;
        std::string text;
        std::vector<int> words;          // those of the formula that are shown, or all of the path
        std::vector<float> similarities; // of all words to it
        std::vector<int> neighbours;     // without `words`; none for a path
        std::array<glm::vec3, 2> places; // by mainDirections_
        glm::vec3 position{0};           // on its way there
        std::vector<int> ranked;              // for a plane: the closest words, of which neighbours are the first
        std::optional<float> reach;           // the lowest similarity of its neighbours, if the user has set it
        PlaneVolume volume;                   // of a plane, to its neighbours
        float arrangement = 0;                // between the two, on its way to mainDirections_

        bool isPoint() const { return formula.kind == Formula::Kind::Sum; }
    };

    /// Works out everything that depends on the formula and on how many words there are. Returns why
    /// that is not possible, or nothing.
    std::string calculate(Combined& c) const {
        const int count = shownWords();
        c.words.clear();
        c.neighbours.clear();
        const auto& terms = c.formula.terms;
        for (const Formula::Term& t : terms) {
            if (t.word < count) c.words.push_back(t.word);
            else if (!c.isPoint()) return "\"" + words_.text(t.word) + "\" is not among the words shown";
        }
        if (c.formula.kind == Formula::Kind::Path) {
            c.words = wordPath(words_, terms[0].word, terms[1].word, count);
            c.similarities.assign(count, -1.f);
            for (const int w : c.words) {
                const std::vector<float> s = words_.similarities(w, count);
                for (int i = 0; i < count; ++i) c.similarities[i] = std::max(c.similarities[i], s[i]);
            }
            for (int k = 0; k < 2; ++k) { // the middle of what it covers
                glm::vec3 low(1e9f), high(-1e9f);
                for (const int w : c.words) low = glm::min(low, place(w, k)), high = glm::max(high, place(w, k));
                c.places[k] = (low + high) / 2.f;
            }
            return {};
        }
        if (c.formula.kind == Formula::Kind::Plane) {
            const std::vector<ToPlane> all =
                compareWithPlane(words_, {terms[0].word, terms[1].word, terms[2].word}, count);
            c.similarities.resize(count);
            for (int i = 0; i < count; ++i) c.similarities[i] = all[i].similarity;
            std::vector<float> others = c.similarities;
            for (const int w : c.words) others[w] = -1;
            c.ranked = nearest(others, -1, kMostNearPlane);
            std::vector<PlaneVolume::Goal> goals;
            for (const int w : c.ranked) {
                // From the point of the triangle that is about the closest in the space of the embeddings.
                glm::vec3 weights = glm::max(all[w].weights, 0.f);
                weights /= weights.x + weights.y + weights.z;
                PlaneVolume::Goal goal{w, {}, {place(w, 0), place(w, 1)}};
                for (int k = 0; k < 2; ++k)
                    goal.from[k] = weights.x * place(c.words[0], k) + weights.y * place(c.words[1], k) +
                                   weights.z * place(c.words[2], k);
                goals.push_back(goal);
            }
            c.volume = PlaneVolume(goals, c.words, count);
            reachOut(c, c.reach);
            for (int k = 0; k < 2; ++k)
                c.places[k] = (place(c.words[0], k) + place(c.words[1], k) + place(c.words[2], k)) / 3.f;
            return {};
        }
        const std::vector<float> point = sum(words_, terms);
        if (point.empty()) return "Nothing is left of these words";
        c.similarities = words_.similarities(point.data(), count);
        // Its own words are always close and say nothing new.
        std::vector<float> others = c.similarities;
        for (const int w : c.words) others[w] = -1;
        c.neighbours = nearest(others, -1, kNeighbours);
        c.places = {placeAmong(words_, c.neighbours, c.similarities), WordSet::mainDirections(point.data())};
        return {};
    }

    /// Which words count as close to a plane: all with this similarity to it, or else the closest few.
    void reachOut(Combined& plane, std::optional<float> similarity) const {
        plane.reach = similarity;
        size_t n = std::min<size_t>(kNearPlane, plane.ranked.size());
        if (similarity)
            for (n = 1; n < plane.ranked.size() && plane.similarities[plane.ranked[n]] >= *similarity;) ++n;
        plane.neighbours.assign(plane.ranked.begin(), plane.ranked.begin() + n);
        plane.volume.reach(int(n));
    }

    /// Makes a point, path or plane of what the user wrote, or says what is wrong with it.
    void combine() {
        Combined c;
        c.formula = Formula::parse(words_, formula_);
        note_.clear();
        formulaError_ = c.formula.error;
        if (!formulaError_.empty()) {
            // Behind a last word the signs that can follow are offered.
            if (c.formula.errorAt == formula_.size() && lastIsKnown()) formula_ += ' ', ++c.formula.errorAt;
            cursor_ = c.formula.errorAt;
            typeAt_ = cursor_; // go on typing where the mistake is
            return;
        }
        // Words that are not shown yet come into view.
        int rarest = 0;
        for (const Formula::Term& t : c.formula.terms) rarest = std::max(rarest, t.word);
        if (rarest >= shownWords()) {
            const int count = std::min((rarest / 1000 + 1) * 1000, words_.size());
            properties_.set<int>("wordCount", count);
            applyWordCount();
            note_ = "Now showing " + std::to_string(count) + " words, to include " + words_.text(rarest);
        }
        c.text = c.formula.text(words_);
        formulaError_ = calculate(c);
        if (!formulaError_.empty()) return;
        formula_ = c.text;
        const auto same = std::find_if(combined_.begin(), combined_.end(), [&](const Combined& o) { return o.text == c.text; });
        if (same != combined_.end()) return choose(int(same - combined_.begin()));
        // It comes out of its words.
        for (const int w : c.words) c.position += target(w) / float(c.words.size());
        if (combined_.size() == size_t(kMostCombined)) combined_.erase(combined_.begin());
        c.arrangement = float(mainDirections_);
        combined_.push_back(std::move(c));
        choose(int(combined_.size()) - 1);
    }

    /// Like select, for one of the combined points.
    void choose(int index, bool fly = true) {
        select(-1);
        showOnly(-1);
        chosen_ = index;
        const Combined& c = combined_[index];
        similarities_ = c.similarities;
        neighbours_ = c.neighbours;
        if (!fly) return;
        float reach = 0;
        for (const int w : c.words) reach = std::max(reach, glm::distance(target(w), c.places[mainDirections_]));
        // For a point its closest words matter most, which may be far from those of the formula.
        const bool plane = c.formula.kind == Formula::Kind::Plane;
        if (plane) // it is drawn as a volume that reaches to its closest words
            for (const int w : c.neighbours) reach = std::max(reach, 0.9f * glm::distance(target(w), c.places[mainDirections_]));
        flyTo(c.places[mainDirections_], std::clamp(2.4f * reach, 3.f, c.isPoint() ? 5.f : kOverview));
        if (plane) lookOnto(c);
    }

    /// Turns the camera as little as needed to look onto a plane and not along it.
    void lookOnto(const Combined& plane) {
        const glm::vec3 a = target(plane.words[0]);
        const glm::vec3 across = glm::cross(target(plane.words[1]) - a, target(plane.words[2]) - a);
        if (glm::length(across) < 1e-4f) return; // no plane in this arrangement
        glm::vec3 normal = glm::normalize(across);
        const glm::vec3 view = glm::normalize(camera_.eye() - camera_.center());
        if (glm::dot(normal, view) < 0) normal = -normal;
        glm::vec3 wanted = glm::normalize(normal + 0.7f * view); // from the side, how far words are from it can be seen
        wanted.z = std::clamp(wanted.z, -0.9f, 0.9f); // not from the poles, where the camera would spin
        flight_->direction = glm::normalize(wanted);
    }

    void calculateAgain() {
        const std::string chosen = chosen_ >= 0 ? combined_[chosen_].text : "";
        if (chosen_ >= 0) select(-1);
        std::erase_if(combined_, [&](Combined& c) { return !calculate(c).empty(); });
        for (size_t i = 0; i < combined_.size(); ++i)
            if (combined_[i].text == chosen) choose(int(i), /*fly=*/false);
    }

    void remove(int index) {
        if (chosen_ == index) select(-1);
        else if (chosen_ > index) --chosen_;
        combined_.erase(combined_.begin() + index);
    }

    /// All words are coloured by their similarity to a word or point.
    bool comparing() const { return selected_ >= 0 || chosen_ >= 0; }
    /// What that is, in the current arrangement.
    glm::vec3 focus() const { return selected_ >= 0 ? target(selected_) : combined_[chosen_].places[mainDirections_]; }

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
        if (chosen_ >= 0) choose(chosen_);
        else if (selected_ >= 0) flyTo(target(selected_), glm::distance(camera_.eye(), camera_.center()));
        else flyTo(glm::vec3(0), kOverview);
    }

    /// Where the word belongs in the current arrangement.
    glm::vec3 target(int word) const { return place(word, mainDirections_); }
    glm::vec3 place(int word, bool mainDirections) const {
        return mainDirections ? words_.mainDirections(word) : words_.position(word);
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
            if (comparing()) { // stays in the middle, see below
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
            glm::vec3 direction = (eye - center) / distance;
            if (flight_->direction) direction = glm::normalize(glm::mix(direction, *flight_->direction, t));
            center = glm::mix(center, flight_->center, t);
            distance = glm::mix(distance, flight_->distance, t);
            eye = center + direction * distance;
            if (glm::distance(center, flight_->center) < 0.002f * distance &&
                std::abs(distance - flight_->distance) < 0.002f * distance &&
                (!flight_->direction || glm::distance(direction, *flight_->direction) < 0.005f))
                flight_.reset();
        } else if (comparing()) { // the camera turns and zooms around the selected word or point
            const glm::vec3 shift = (focus() - center) * (1 - std::exp(-5 * dt));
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
        if (dragging && flight_) flight_->direction.reset();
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
        return word == selected_ || std::find(neighbours_.begin(), neighbours_.end(), word) != neighbours_.end() ||
               inFormula(word);
    }
    bool inFormula(int word) const {
        if (chosen_ < 0) return false;
        const std::vector<int>& words = combined_[chosen_].words;
        return std::find(words.begin(), words.end(), word) != words.end();
    }
    glm::vec3 formulaColor(int word) const {
        const Formula& f = combined_[chosen_].formula;
        for (const Formula::Term& t : f.terms)
            if (t.word == word && t.weight < 0) return kSubtracted;
        return kAdded;
    }

    /// Pixels on screen per unit at a distance of 1.
    float focalLength() const {
        return 0.5f * sceneSize_.y / std::tan(glm::radians(camera_.fovDegrees()) / 2);
    }

    /// Splits and merges the orbs for the current distance, and moves everything smoothly to where
    /// it should be.
    void updateWords(float dt) {
        if (chosen_ >= 0 && combined_[chosen_].formula.kind == Formula::Kind::Plane) combined_[chosen_].volume.update(words_, dt);
        const float fast = 1 - std::exp(-10 * dt), t = 1 - std::exp(-7 * dt);
        const float focal = focalLength(), mergeBelow = properties_.get<float>("mergeDistance");
        const int n = clusters_.words();
        apart_.resize(n);
        light_.resize(n);
        // Any word is closer to a whole plane than to a single word.
        const float unrelated = chosen_ >= 0 && combined_[chosen_].formula.kind == Formula::Kind::Plane ? 0.2f : 0.f;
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
            if (inFormula(i)) color = formulaColor(i);
            else if (comparing()) color = similarityColor(i < int(similarities_.size()) ? similarities_[i] - unrelated : 0.f);
            else if (colorClusters_ && c >= 0) color = kHues[clusters_[c].hue];
            if (only_ >= 0 && c != only_) opacity = 0.1f;
            p.color += (color - p.color) * t;
            p.opacity += (opacity - p.opacity) * t;
            light_[i] = p.color;
        }
        for (Combined& c : combined_) {
            c.position += (c.places[mainDirections_] - c.position) * (1 - std::exp(-4 * dt));
            c.arrangement += (float(mainDirections_) - c.arrangement) * fast;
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
        for (size_t k = 0; k < combined_.size(); ++k)
            if (combined_[k].isPoint())
                order_.push_back({-glm::distance(combined_[k].position, camera_.eye()), words_.size() + int(k)});
        std::sort(order_.begin(), order_.end());
        const float middle = glm::distance(camera_.eye(), camera_.center());
        // Sizes are given for a picture as large as on screen.
        const float scale = sceneSize_.y > 0 ? float(viewport_.y) / sceneSize_.y : 1.f;
        orbs_.clear();
        for (const auto& [distance, i] : order_) {
            const float far = std::clamp((-distance - middle) / fogDepth(middle), 0.f, 1.f);
            if (i >= words_.size()) {
                const int k = i - words_.size();
                orbs_.push_back({combined_[k].position, scale * combinedRadius(k, -distance), kAdded, 0.85f, 1 - 0.5f * far});
                continue;
            }
            const Point& p = points_[i];
            // Its own colour for the word that names it, and the mixture for the ones inside.
            const glm::vec3 inside = light_[i] / std::max(count_[i], 1e-3f);
            orbs_.push_back({p.position, scale * radius(i, -distance), glm::mix(inside, p.color, 0.6f), emittance(i),
                             std::min(p.apart * 1.5f, 1.f) * p.opacity * (1 - 0.7f * far)});
        }
    }

    /// Of the core of an orb, in pixels on screen.
    float radius(int word, float distance) const {
        const float emphasis = word == selected_ ? 1.6f : highlighted(word) ? 1.3f : 1.f;
        return properties_.get<float>("pointSize") * (1 + 2.4f * emittance(word)) * emphasis * perspective(distance);
    }
    float combinedRadius(int index, float distance) const {
        return properties_.get<float>("pointSize") * (index == chosen_ ? 2.6f : 2.f) * perspective(distance);
    }
    /// Weaker than real perspective, so that near orbs do not cover the picture.
    float perspective(float distance) const {
        const float middle = glm::distance(camera_.center(), camera_.eye());
        return std::clamp(std::pow(middle / std::max(distance, 1e-3f), 0.5f), 0.5f, 2.2f);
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

        projectedCombined_.assign(combined_.size(), {});
        for (size_t k = 0; k < combined_.size(); ++k) {
            if (!combined_[k].isPoint()) continue;
            projectedCombined_[k] = project(matrix, combined_[k].position);
            projectedCombined_[k].radius = combinedRadius(int(k), projectedCombined_[k].distance);
        }

        ImDrawList& draw = *ImGui::GetWindowDrawList();
        draw.PushClipRect(min, {min.x + size.x, min.y + size.y}, true);
        if (chosen_ >= 0 && combined_[chosen_].formula.kind == Formula::Kind::Plane)
            drawPlane(draw, matrix, combined_[chosen_]);
        else drawLinks(draw);
        boxes_.clear();
        drawLabels(draw);
        drawAxes(draw);
        draw.PopClipRect();
        pick();
    }

    void drawLinks(ImDrawList& draw) {
        auto link = [&](const Projected& a, const Projected& b, ImU32 ink, float width) {
            if (a.visible > 0 && b.visible > 0) draw.AddLine({a.at.x, a.at.y}, {b.at.x, b.at.y}, ink, width);
        };
        if (!comparing()) return;
        if (chosen_ >= 0 && combined_[chosen_].formula.kind == Formula::Kind::Path) {
            const std::vector<int>& path = combined_[chosen_].words;
            for (size_t k = 1; k < path.size(); ++k) link(projected_[path[k - 1]], projected_[path[k]], color(kAdded, 0.9f), 2.5f);
            return;
        }
        const Projected& from = selected_ >= 0 ? projected_[selected_] : projectedCombined_[chosen_];
        for (const int n : neighbours_)
            link(from, projected_[n],
                 color(similarityColor(similarities_[n]), std::clamp(similarities_[n] * 1.2f, 0.25f, 0.9f)), 1.5f);
        if (chosen_ >= 0)
            for (const int w : combined_[chosen_].words) link(from, projected_[w], color(formulaColor(w), 0.9f), 2.5f);
        if (from.visible > 0) draw.AddCircle({from.at.x, from.at.y}, from.radius + 4, IM_COL32_WHITE, 0, 2.f);
    }

    /// The plane as a volume that reaches from its three words to the ones closest to it, and leaves out all
    /// others, which only the projection to three dimensions brings near.
    void drawPlane(ImDrawList& draw, const glm::mat4& matrix, const Combined& plane) const {
        std::array<glm::vec3, 3> corners;
        for (int k = 0; k < 3; ++k) corners[k] = points_[plane.words[k]].position;

        // Corners of a surface or line, without what is behind the camera.
        auto onScreen = [&](std::initializer_list<glm::vec3> shape) {
            std::vector<ImVec2> points;
            const float nearest = camera_.nearPlane();
            glm::vec4 last = matrix * glm::vec4(*(shape.end() - 1), 1);
            auto add = [&](glm::vec4 p) {
                points.push_back({sceneMin_.x + sceneSize_.x * (0.5f + 0.5f * p.x / p.w),
                                  sceneMin_.y + sceneSize_.y * (0.5f - 0.5f * p.y / p.w)});
            };
            for (const glm::vec3& corner : shape) {
                const glm::vec4 p = matrix * glm::vec4(corner, 1);
                if ((p.w > nearest) != (last.w > nearest))
                    add(glm::mix(last, p, (nearest * 1.01f - last.w) / (p.w - last.w)));
                if (p.w > nearest) add(p);
                last = p;
            }
            return points;
        };
        auto line = [&](glm::vec3 a, glm::vec3 b, ImU32 ink, float width) {
            const std::vector<ImVec2> ends = onScreen({a, b});
            if (ends.size() >= 2) draw.AddLine(ends[0], ends[1], ink, width);
        };

        const ImDrawListFlags flags = draw.Flags;
        draw.Flags &= ~ImDrawListFlags_AntiAliasedFill; // it would leave seams between the faces
        // Like glass, denser where it is seen from the side. That shows the shape. Many arms lie on top of
        // each other, so then each is thinner.
        const float glass = std::min(std::sqrt(float(kNearPlane) / float(std::max<size_t>(plane.neighbours.size(), 1))), 1.f);
        constexpr int kCorners = (Arm::kRings + 1) * Arm::kSides, kFaces = Arm::kRings * Arm::kSides;
        for (const PlaneVolume::Branch& branch : plane.volume.branches()) {
            if (!branch.visible) continue;
            std::array<glm::vec3, kCorners> corner;
            std::array<ImVec2, kCorners> at;
            std::array<ImU32, kCorners> ink;
            bool behind = false; // a part of it is behind the camera
            for (int i = 0; i < kCorners; ++i) {
                const int r = i / Arm::kSides, s = i % Arm::kSides;
                corner[i] = glm::mix(branch.shown[0].rings[r][s], branch.shown[1].rings[r][s], plane.arrangement);
                const glm::vec4 p = matrix * glm::vec4(corner[i], 1);
                behind |= p.w <= camera_.nearPlane();
                at[i] = {sceneMin_.x + sceneSize_.x * (0.5f + 0.5f * p.x / p.w), sceneMin_.y + sceneSize_.y * (0.5f - 0.5f * p.y / p.w)};
            }
            for (int i = 0; i < kCorners; ++i) {
                const int r = i / Arm::kSides, s = i % Arm::kSides;
                auto next = [&](int ring, int side) { return corner[ring * Arm::kSides + (side + Arm::kSides) % Arm::kSides]; };
                const glm::vec3 across = glm::cross(next(std::min(r + 1, Arm::kRings), s) - next(std::max(r - 1, 0), s),
                                                    next(r, s + 1) - next(r, s - 1));
                const float size = glm::length(across);
                const float facing = size < 1e-9f ? 1.f : std::abs(glm::dot(across / size, glm::normalize(camera_.eye() - corner[i])));
                ink[i] = color(kVolume, glass * (0.04f + 0.16f * (1 - facing)));
            }
            auto face = [](int i) {
                const int r = i / Arm::kSides, s = i % Arm::kSides, t = (s + 1) % Arm::kSides, n = Arm::kSides;
                return std::array{r * n + s, r * n + t, (r + 1) * n + t, (r + 1) * n + s};
            };
            if (behind) {
                for (int i = 0; i < kFaces; ++i) {
                    const auto [a, b, c, d] = face(i);
                    const std::vector<ImVec2> area = onScreen({corner[a], corner[b], corner[c], corner[d]});
                    if (area.size() >= 3) draw.AddConvexPolyFilled(area.data(), int(area.size()), ink[a]);
                }
                continue;
            }
            draw.PrimReserve(kFaces * 6, kCorners);
            const unsigned first = draw._VtxCurrentIdx;
            for (int i = 0; i < kFaces; ++i) {
                const std::array<int, 4> f = face(i);
                for (const int k : {0, 1, 2, 0, 2, 3}) draw.PrimWriteIdx(ImDrawIdx(first + unsigned(f[k])));
            }
            const ImVec2 white = ImGui::GetFontTexUvWhitePixel();
            for (int i = 0; i < kCorners; ++i) draw.PrimWriteVtx(at[i], white, ink[i]);
        }
        const std::vector<ImVec2> middle = onScreen({corners[0], corners[1], corners[2]});
        if (middle.size() >= 3) draw.AddConvexPolyFilled(middle.data(), int(middle.size()), color(kAdded, 0.14f));
        draw.Flags = flags;
        for (int k = 0; k < 3; ++k) line(corners[k], corners[(k + 1) % 3], color(kAdded, 0.9f), 2.5f);
    }

    struct Box {
        glm::vec2 min, max;
        int word; // or words_.size() + the number of a combined point
    };
    bool isFree(const Box& box) const {
        return std::none_of(boxes_.begin(), boxes_.end(), [&](const Box& o) {
            return box.min.x < o.max.x && o.min.x < box.max.x && box.min.y < o.max.y && o.min.y < box.max.y;
        });
    }

    std::string clusterName(int c) const {
        int words = 3;
        std::string name;
        for (const int w : clusters_[c].typical)
            if (words-- > 0) name += (name.empty() ? "" : ", ") + words_.text(w);
        return name.empty() ? "empty" : name;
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
            if (comparing() && !always) strength *= 0.45f; // the comparison comes first
            const int a = int(235 * strength);
            draw.AddText(ImGui::GetFont(), font, {at.x + 1, at.y + 1}, color(kBackground, strength), text.c_str());
            draw.AddText(ImGui::GetFont(), font, {at.x, at.y}, IM_COL32(236, 238, 242, a), text.c_str());
        };
        drawCombinedLabels(draw);
        if (selected_ >= 0) label(selected_, true);
        // The closest word is the answer to a sum, but a plane is nothing without its three words.
        const bool answerFirst = chosen_ < 0 || combined_[chosen_].isPoint();
        if (answerFirst && !neighbours_.empty()) label(neighbours_[0], true);
        if (chosen_ >= 0)
            for (const int w : combined_[chosen_].words) label(w, true);
        if (!answerFirst && !neighbours_.empty()) label(neighbours_[0], true);
        for (const int n : neighbours_)
            if (!inFormula(n) && n != neighbours_[0]) label(n, true);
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

    /// The formulas above their points, the chosen one first.
    void drawCombinedLabels(ImDrawList& draw) {
        auto label = [&](int k) {
            const Projected& p = projectedCombined_[k];
            if (!p.inside) return;
            const char* text = combined_[k].text.c_str();
            const ImVec2 size = ImGui::CalcTextSize(text);
            const glm::vec2 at = glm::round(p.at + glm::vec2(-size.x / 2, -p.radius - 8 - size.y));
            const Box box{at - glm::vec2(2, 0), at + glm::vec2(size.x + 2, size.y), words_.size() + k};
            if (!isFree(box)) return;
            boxes_.push_back(box);
            draw.AddText({at.x + 1, at.y + 1}, color(kBackground), text);
            draw.AddText({at.x, at.y}, color(kAdded), text);
        };
        if (chosen_ >= 0) label(chosen_);
        for (int k = 0; k < int(combined_.size()); ++k)
            if (k != chosen_) label(k);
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
        int point = -1; // a combined one
        const ImGuiIO& io = ImGui::GetIO();
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) pressedInScene_ = pointer_.has_value();
        if (!pointer_) return;
        for (const Box& b : boxes_)
            if (b.word >= 0 && pointer_->x >= b.min.x && pointer_->x <= b.max.x && pointer_->y >= b.min.y &&
                pointer_->y <= b.max.y)
                (b.word < words_.size() ? hovered_ : point) = b.word;
        if (point >= 0) point -= words_.size();
        if (hovered_ < 0 && point < 0) {
            float best = 10; // pixels from the edge of the point
            for (int k = 0; k < int(projectedCombined_.size()); ++k) {
                const Projected& p = projectedCombined_[k];
                if (!p.inside) continue;
                const float d = glm::distance(p.at, *pointer_) - p.radius;
                if (d < best) best = d, point = k;
            }
            for (int i = 0; i < clusters_.words(); ++i) {
                const Projected& p = projected_[i];
                if (!p.inside || p.visible < 0.3f) continue;
                const float d = glm::distance(p.at, *pointer_) - p.radius;
                if (d < best) best = d, hovered_ = i, point = -1;
            }
        }
        const float moved = io.MouseDragMaxDistanceSqr[ImGuiMouseButton_Left];
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && pressedInScene_ && moved < 25) {
            if (point >= 0) choose(point), openTab_ = Tab::Combine;
            else if (hovered_ >= 0) select(hovered_), openTab_ = Tab::Similar;
            else select(-1);
        } else if (hovered_ >= 0 && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            ImGui::BeginTooltip();
            ImGui::TextUnformatted(words_.text(hovered_).c_str());
            ImGui::TextDisabled("Number %d by frequency", hovered_ + 1);
            if (const int inside = int(std::lround(count_[hovered_])) - 1; inside > 0)
                ImGui::TextDisabled("Stands for %d more around it", inside);
            if (chosen_ >= 0 && combined_[chosen_].formula.kind == Formula::Kind::Plane)
                ImGui::TextDisabled("%.2f close to the plane", similarities_[hovered_]);
            else if (comparing() && hovered_ != selected_)
                ImGui::TextDisabled("%.2f similar to %s", similarities_[hovered_],
                                    (selected_ >= 0 ? words_.text(selected_) : combined_[chosen_].text).c_str());
            if (const int c = clusters_.of(hovered_); c >= 0 && clusters_.iterations() > 0)
                ImGui::TextDisabled("Cluster: %s", clusterName(c).c_str());
            ImGui::EndTooltip();
        }
    }

    // ---- Panels -------------------------------------------------------------------------------

    enum class Tab { None, Similar, Combine };

    void wordPanel(glm::vec2 at, glm::vec2 size) {
        if (ui::beginPanel("Words", at, size) && ImGui::BeginTabBar("words")) {
            const Tab open = std::exchange(openTab_, Tab::None);
            auto tab = [&](const char* name, Tab which) {
                return ImGui::BeginTabItem(name, nullptr, open == which ? ImGuiTabItemFlags_SetSelected : 0);
            };
            if (tab("Similar", Tab::Similar)) {
                similarTab();
                ImGui::EndTabItem();
            }
            if (tab("Combine", Tab::Combine)) {
                combineTab();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
        ui::endPanel();
    }

    void similarTab() {
        if (selected_ < 0) {
            ImGui::TextWrapped("Click a word to see which others are used in similar contexts. Or try:");
            ui::Flow row;
            for (const char* example : {"music", "london", "python", "happy", "coffee", "einstein"})
                if (const int word = words_.find(example); word >= 0 && word < clusters_.words())
                    if (row.button(example)) select(word);
            return;
        }
        ImGui::AlignTextToFramePadding();
        ImGui::Text("%s", words_.text(selected_).c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("number %d", selected_ + 1);
        ImGui::SameLine();
        const bool clear = ImGui::Button("Clear");
        const int clicked = similarList();
        if (clicked >= 0) select(clicked);
        else if (clear) select(-1);
    }

    /// The neighbours and how similar they are. Returns the one that was clicked, or -1.
    int similarList() {
        int clicked = -1;
        for (const int n : neighbours_) {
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
        return clicked;
    }

    /// Where the user writes a formula, with the words that fit, and finds the points made so far.
    void combineTab() {
        const float button = ui::Flow::buttonWidth("Show");
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - button - ImGui::GetStyle().ItemSpacing.x);
        const ui::TextFieldResult field =
            ui::textField("##formula", "Type a word, like king", formula_, std::exchange(typeAt_, std::nullopt),
                          /*completes=*/canComplete_);
        if (field.active) cursor_ = field.cursor;
        if (field.changed) formulaError_.clear(), note_.clear();
        ImGui::SameLine();
        if (ImGui::Button("Show") || field.entered) combine();
        if (!formulaError_.empty()) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.f, 0.72f, 0.35f, 1.f));
            ImGui::TextWrapped("%s", formulaError_.c_str());
            ImGui::PopStyleColor();
        }
        if (!note_.empty()) ImGui::TextWrapped("%s", note_.c_str());

        suggestions(field.completed);
        if (formula_.empty() && combined_.empty()) {
            examples();
        }
        if (combined_.empty()) return;
        // While another formula is written, the last result would be in the way.
        if (chosen_ >= 0 && (formula_.empty() || formula_ == combined_[chosen_].text) && result()) return;

        ImGui::SeparatorText("Your points");
        int chosen = -1, removed = -1;
        ui::Flow row;
        for (int k = int(combined_.size()) - 1; k >= 0; --k) {
            const bool on = k == chosen_;
            const std::string& text = combined_[k].text;
            ImGui::PushID(text.c_str());
            row.next(ui::Flow::buttonWidth(text.c_str()) + 1 + ui::Flow::buttonWidth("x"));
            if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
            if (ImGui::Button(text.c_str())) chosen = k;
            ImGui::SameLine(0, 1);
            if (ImGui::Button("x")) removed = k;
            if (on) ImGui::PopStyleColor();
            ImGui::PopID();
        }
        // Before anything changes, everything is drawn, or the panel would scroll.
        if (ImGui::CollapsingHeader("Examples") && examples()) return;
        if (removed >= 0) {
            if (formula_ == combined_[removed].text) formula_.clear();
            remove(removed);
        } else if (chosen >= 0) {
            formula_ = combined_[chosen].text;
            formulaError_.clear(), note_.clear();
            choose(chosen);
        }
    }

    /// The words that the chosen point, path or plane leads to. Returns whether one was clicked.
    bool result() {
        const Formula::Kind kind = combined_[chosen_].formula.kind;
        const bool path = kind == Formula::Kind::Path, plane = kind == Formula::Kind::Plane;
        const size_t near = neighbours_.size();
        const std::string closest = near == 1 ? "Closest word to the plane" : "Closest " + std::to_string(near) + " words to the plane";
        ImGui::SeparatorText(path ? "On the way" : plane ? closest.c_str() : "Closest words");
        int clicked = -1;
        if (path) {
            ui::Flow words;
            for (const int w : combined_[chosen_].words)
                if (words.button(words_.text(w).c_str())) clicked = w;
        } else {
            if (plane) reachSlider(combined_[chosen_]);
            // A long list scrolls by itself, so that what follows it stays close.
            const float height = float(std::min<size_t>(near, 8)) * ImGui::GetTextLineHeightWithSpacing();
            if (plane) ImGui::BeginChild("words", {0, height});
            clicked = similarList();
            if (plane) ImGui::EndChild();
        }
        if (clicked < 0) return false;
        select(clicked), openTab_ = Tab::Similar;
        return true;
    }

    /// How far from the plane words may be. To the right it reaches out to more of them.
    void reachSlider(Combined& plane) {
        if (plane.ranked.size() < 2) return;
        float reach = plane.reach.value_or(plane.similarities[plane.neighbours.back()]);
        char lowest[24];
        std::snprintf(lowest, sizeof lowest, "%.2f###reach", reach);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Reach");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("0.00").x - ImGui::GetStyle().ItemInnerSpacing.x);
        if (ImGui::SliderFloat(lowest, &reach, plane.similarities[plane.ranked.front()], plane.similarities[plane.ranked.back()], "",
                               ImGuiSliderFlags_NoRoundToFormat | ImGuiSliderFlags_AlwaysClamp)) {
            reachOut(plane, reach);
            neighbours_ = plane.neighbours;
        }
    }

    /// Formulas to try, as far as their words are shown. Returns whether one was clicked.
    bool examples() {
        const char* clicked = nullptr;
        for (const Examples& group : kExamples) {
            ImGui::TextWrapped("%s", group.title);
            ui::Flow row;
            for (const char* text : group.formulas) {
                const std::vector<Formula::Term> terms = Formula::parse(words_, text).terms;
                if (std::all_of(terms.begin(), terms.end(), [&](const auto& t) { return t.word < shownWords(); }) &&
                    row.button(text))
                    clicked = text;
            }
        }
        if (clicked) formula_ = clicked, combine();
        return clicked;
    }

    /// Words that begin like the one at the cursor, or are spelled almost like it, or else the signs that
    /// can follow. `complete` takes the first word.
    void suggestions(bool complete) {
        canComplete_ = false;
        if (chosen_ >= 0 && formula_ == combined_[chosen_].text) return; // already shown
        cursor_ = std::min(cursor_, formula_.size());
        const WordAt at = wordAt(formula_, cursor_);
        const size_t end = formula_.find_last_not_of(' ');
        ui::Flow row;
        if (at.from < at.to) {
            const std::string typed = formula_.substr(at.from, (cursor_ > at.from ? cursor_ : at.to) - at.from);
            if (typed != suggestedFor_) {
                suggestedFor_ = typed;
                suggested_ = suggest(words_, typed, 8);
                misspelled_ = suggested_.empty();
                if (misspelled_ || (suggested_.size() < 3 && words_.text(suggested_[0]) != Formula::lower(typed)))
                    for (const int w : correct(words_, typed, 5))
                        if (suggested_.size() < 8 && std::find(suggested_.begin(), suggested_.end(), w) == suggested_.end())
                            suggested_.push_back(w);
            }
            canComplete_ = !suggested_.empty();
            if (suggested_.empty() && typed.size() > 2) ImGui::TextDisabled("No word like this. Try another one.");
            if (misspelled_ && !suggested_.empty()) ImGui::TextUnformatted("Did you mean");
            for (const int w : suggested_)
                if (row.button(words_.text(w).c_str()) || complete) {
                    const bool last = formula_.find_first_not_of(' ', at.to) == std::string::npos;
                    formula_.replace(at.from, last ? std::string::npos : at.to - at.from, words_.text(w) + (last ? " " : ""));
                    goOnAt(at.from + words_.text(w).size() + last);
                    // After Tab the field is still active, and has a copy of the text.
                    if (complete) ui::typeText(formula_, cursor_), typeAt_.reset();
                    return;
                }
        } else if (end != std::string::npos && cursor_ > end && Formula::isLetter(formula_[end])) {
            for (const char sign : nextSigns(formula_))
                if (row.button(sign == '+' ? "+ add" : sign == '-' ? "- take away" : sign == '>' ? "> path to" : ", plane")) {
                    if (sign == ',') formula_.resize(end + 1);
                    formula_ += {sign, ' '};
                    goOnAt(formula_.size());
                    return;
                }
        }
    }

    bool lastIsKnown() const {
        const WordAt at = wordAt(formula_, formula_.size());
        return at.from < at.to && words_.find(Formula::lower(formula_.substr(at.from))) >= 0;
    }

    /// Back to the text field after a button has changed the formula.
    void goOnAt(size_t cursor) {
        formulaError_.clear();
        note_.clear();
        typeAt_ = cursor_ = cursor;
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
                draw.AddText({from.x + 18, from.y}, ImGui::GetColorU32(ImGuiCol_Text), clusterName(c).c_str());
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%d words", clusters_[c].count);
                ImGui::PopID();
            }
            ImGui::Separator();
            ImGui::TextUnformatted("Arrange by");
            if (ImGui::RadioButton("Main directions (PCA)", mainDirections_)) arrange(true);
            if (ImGui::RadioButton("Similar contexts (UMAP)", !mainDirections_)) arrange(false);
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
    bool colorClusters_ = true, mainDirections_ = true;
    int only_ = -1; // the one cluster to show

    int selected_ = -1, hovered_ = -1;
    std::vector<float> similarities_; // of all words to the selected one, or to the chosen point
    std::vector<int> neighbours_;

    std::vector<Combined> combined_;
    int chosen_ = -1; // one of them; never together with selected_
    std::string formula_, formulaError_, note_;
    size_t cursor_ = 0;            // in formula_
    std::optional<size_t> typeAt_; // go back to the text field, with the cursor there
    std::string suggestedFor_;     // what suggested_ and misspelled_ belong to
    std::vector<int> suggested_;
    bool misspelled_ = false, canComplete_ = false;
    Tab openTab_ = Tab::None;

    struct Flight {
        glm::vec3 center;
        float distance;
        std::optional<glm::vec3> direction{}; // from the center to the camera, if it changes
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

    std::vector<Projected> projected_, projectedCombined_;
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
