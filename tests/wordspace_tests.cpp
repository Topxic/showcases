// Word Space without a window: the word file, the similarity search, the clustering, the merging of
// close words, the formulas and the movement of the camera.
#include "Arm.h"
#include "PlaneVolume.h"
#include "Clusters.h"
#include "Combine.h"
#include "Merging.h"
#include "Motion.h"
#include "WordSet.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>

using namespace wordspace;

namespace {
int failures = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::printf("FAILED line %d: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

void wordFile(const WordSet& set) {
    CHECK(set.size() == 20000);
    CHECK(set.text(0) == "the");
    CHECK(set.find("music") > 0);
    CHECK(set.find("notaword") == -1);
    for (int i = 0; i < set.size(); ++i) {
        const float length = dot(set.vector(i), set.vector(i), set.dimensions());
        if (std::abs(length - 1) > 1e-3f || !(glm::length(set.position(i)) < 60)) {
            CHECK(!"every word has a unit vector and a place in the cloud");
            break;
        }
    }
    bool refused = false;
    try {
        WordSet::load(__FILE__);
    } catch (const std::exception&) {
        refused = true;
    }
    CHECK(refused);
}

void similarWords(const WordSet& set) {
    const int music = set.find("music");
    const auto similarity = set.similarities(music, set.size());
    CHECK(std::abs(similarity[music] - 1) < 1e-3f);
    const auto best = nearest(similarity, music, 12);
    CHECK(best.size() == 12);
    std::set<std::string> words;
    for (size_t i = 0; i < best.size(); ++i) {
        words.insert(set.text(best[i]));
        if (i > 0) CHECK(similarity[best[i - 1]] >= similarity[best[i]]);
    }
    CHECK(words.count("song") == 1);
    CHECK(words.count("music") == 0);
    CHECK(nearest(set.similarities(0, 5), 0, 12).size() == 4); // fewer words than asked for
}

void clustering(const WordSet& set) {
    Clusters whole, parts;
    whole.start(set, 5000, 12, 1);
    parts.start(set, 5000, 12, 1);
    CHECK(whole.of(0) == -1);
    while (!whole.settled()) whole.step(5000);
    while (!parts.settled()) parts.step(777);
    CHECK(whole.iterations() < 100);

    int total = 0;
    std::set<int> hues;
    for (int c = 0; c < whole.count(); ++c) {
        total += whole[c].count;
        if (c < Clusters::kHues) hues.insert(whole[c].hue);
        for (const int w : whole[c].typical) CHECK(whole.of(w) == c);
    }
    CHECK(total == 5000);
    CHECK(hues.size() == Clusters::kHues);
    bool same = true;
    for (int i = 0; i < 5000; ++i) same &= whole.of(i) == parts.of(i);
    CHECK(same); // the size of the steps does not matter
    CHECK(whole.of(5000) == -1);

    // Groups that anyone would make.
    auto of = [&](const char* word) { return whole.of(set.find(word)); };
    CHECK(of("monday") == of("friday"));
    CHECK(of("brother") == of("sister"));
    CHECK(of("monday") != of("sister"));

    Clusters more; // than words
    more.start(set, 3, 24, 1);
    while (!more.settled()) more.step(100);
    CHECK(more.count() == 3);
}

void merging(const WordSet& set) {
    std::vector<glm::vec3> places;
    for (int i = 0; i < set.size(); ++i) places.push_back(set.position(i));
    Merging merging;
    merging.build(places);

    CHECK(merging.parent(0) == -1);
    for (int i : {1, 2, 50, 1234, 19999}) { // compared with looking at every more frequent word
        float best = 1e9f;
        for (int k = 0; k < i; ++k) best = std::min(best, glm::distance(places[i], places[k]));
        CHECK(merging.parent(i) >= 0 && merging.parent(i) < i);
        CHECK(std::abs(merging.gap(i) - best) < 1e-4f);
        CHECK(std::abs(glm::distance(places[i], places[merging.parent(i)]) - best) < 1e-4f);
    }

    std::vector<float> apart(set.size()), count;
    // Points at a distance, for a picture 850 pixels high. Every word is in exactly one of them.
    auto points = [&](float distance) {
        int n = 0;
        for (int i = 0; i < set.size(); ++i) {
            apart[i] = Merging::apart(merging.gap(i) * 920 / distance, 45);
            n += apart[i] > 0;
        }
        merging.count(apart, count);
        double sum = 0;
        for (float c : count) sum += c;
        CHECK(std::abs(sum - set.size()) < 1);
        return n;
    };
    const int fromAfar = points(14);
    CHECK(fromAfar > 100 && fromAfar < 1000);
    CHECK(points(7) > 3 * fromAfar);
    CHECK(points(0.01f) > 19000);

    std::vector<uint8_t> groups;
    for (int i = 0; i < set.size(); ++i) groups.push_back(i % 3 == 0);
    merging.build(places, groups);
    int mixed = 0;
    for (int i = 0; i < set.size(); ++i)
        if (merging.parent(i) >= 0) mixed += groups[i] != groups[merging.parent(i)];
    CHECK(mixed == 0);
}

void motion() {
    // Drags 300 pixels in 0.3 s, holds or lets go, and waits.
    auto turn = [](float fps, bool letGo) {
        Motion motion;
        const float dt = 1 / fps;
        float way = 0, first = 0;
        for (int i = 0; i < int(0.3f * fps + 0.5f); ++i) {
            const float by = motion.turn({1000 * dt, 0}, true, dt).x;
            if (i == 0) first = by / (1000 * dt);
            way += by;
        }
        CHECK(first < 1); // starts gently
        for (int i = 0; i < int(fps / 2); ++i) way += motion.turn({}, !letGo, dt).x;
        if (!letGo) CHECK(std::abs(motion.turn({}, false, dt).x) < 0.1f); // no glide after holding still
        for (int i = 0; i < int(3 * fps); ++i) way += motion.turn({}, false, dt).x;
        CHECK(motion.turn({}, false, dt).x == 0); // stops
        return way;
    };
    CHECK(std::abs(turn(60, false) - 300) < 30);
    CHECK(turn(60, true) > 450);
    CHECK(std::abs(turn(30, true) - turn(120, true)) < 30);

    Motion motion;
    const float first = motion.zoom(1, 1 / 60.f);
    CHECK(first > 0 && first < 0.3f);
    float zoomed = first;
    for (int i = 0; i < 120; ++i) zoomed += motion.zoom(0, 1 / 60.f);
    CHECK(std::abs(zoomed - 1) < 1e-3f);
}

void formulas(const WordSet& set) {
    auto normal = [&](const char* text) {
        const Formula f = Formula::parse(set, text);
        return f.error.empty() ? f.text(set) : "error";
    };
    CHECK(normal("cake + chocolate") == "cake + chocolate");
    CHECK(normal(" King-man+  WOMAN ") == "king - man + woman");
    CHECK(normal("2*cake + chocolate*0,5") == "2*cake + 0.5*chocolate");
    CHECK(normal("2 cake chocolate") == "2*cake + chocolate");
    CHECK(normal("-man + king") == "-man + king");
    CHECK(normal("cold>hot") == "cold > hot");
    CHECK(normal("cake,Coffee , music") == "cake, coffee, music");
    for (const char* wrong : {"", "cake", "cake +", "cake + notaword", "cake / tea", "cake *", "cake + 3", "> hot",
                              "cold > hot > cold", "cold > 2*hot", "hot > hot",
                              "cake, tea", "cake, tea, cake", "cake, tea, 2*milk", "cake, tea, milk, music"})
        CHECK(normal(wrong) == "error");

    // What is wrong comes with the place to go on typing.
    auto errorAt = [&](const char* text) { return Formula::parse(set, text).errorAt; };
    CHECK(errorAt("king - man + wmoan") == 18);
    CHECK(errorAt("cofee + cake") == 5);
    CHECK(errorAt("king -") == 6);
    CHECK(normal("cake & chocolate") == "cake + chocolate");
    for (const char* mixed : {"cold > hot, warm", "cake, coffee + music", "cake + coffee > music"})
        CHECK(normal(mixed) == "error");

    auto word = [](std::string_view text, size_t cursor) {
        const WordAt at = wordAt(text, cursor);
        return text.substr(at.from, at.to - at.from);
    };
    CHECK(word("cake + choc", 11) == "choc");
    CHECK(word("cake + choc", 2) == "cake");
    CHECK(word("cake + choc", 7) == "choc");
    CHECK(word("cake + choc", 5).empty());
    CHECK(word("cake + ", 7).empty());
    CHECK(nextSigns("cake ") == "+->,");
    CHECK(nextSigns("cake + tea ") == "+-");
    CHECK(nextSigns("cake, tea ") == ",");
    CHECK(nextSigns("cake, tea, sun ").empty());
    CHECK(nextSigns("cold > hot ").empty());
    for (const auto& [wrong, right] : {std::pair("wmoan", "woman"), {"cofee", "coffee"}, {"choclate", "chocolate"}, {"teh", "the"}}) {
        const std::vector<int> meant = correct(set, wrong, 5);
        CHECK(std::any_of(meant.begin(), meant.end(), [&, r = right](int w) { return set.text(w) == r; }));
    }
    CHECK(correct(set, "xqzxqzxqz", 5).empty());
    const std::vector<int> words = suggest(set, "Choc", 5);
    CHECK(!words.empty() && set.text(words[0]) == "chocolate");
    CHECK(set.text(suggest(set, "cake", 5)[0]) == "cake");
    CHECK(suggest(set, "", 5).empty() && suggest(set, "xqz", 5).empty());

    // The closest words to a sum, without the ones it is made of.
    auto closest = [&](const char* text) {
        const Formula f = Formula::parse(set, text);
        std::vector<float> similarities = set.similarities(sum(set, f.terms).data(), set.size());
        for (const auto& t : f.terms) similarities[t.word] = -1;
        return set.text(nearest(similarities, -1, 1)[0]);
    };
    CHECK(closest("king - man + woman") == "queen");
    CHECK(closest("paris - france + germany") == "berlin");
    CHECK(closest("paris - france + italy") == "rome");
    CHECK(closest("nurse - hospital + school") == "teacher");
    for (const Examples& group : kExamples)
        for (const char* example : group.formulas) CHECK(normal(example) == example);
    CHECK(closest("bigger - big + small") == "smaller");
    CHECK(sum(set, Formula::parse(set, "cake - cake").terms).empty());

    const std::vector<int> way = wordPath(set, set.find("paris"), set.find("tokyo"), set.size());
    CHECK(way.size() == 7 && way.front() == set.find("paris") && way.back() == set.find("tokyo"));
    CHECK(std::set<int>(way.begin(), way.end()).size() == way.size());
    CHECK(std::find(way.begin(), way.end(), set.find("japan")) != way.end());
    const std::vector<int> few = wordPath(set, set.find("man"), set.find("woman"), 300);
    CHECK(few.size() >= 2 && *std::max_element(few.begin(), few.end()) < 300 + set.find("woman"));
}

void planes(const WordSet& set) {
    const std::array<int, 3> corners{set.find("cake"), set.find("coffee"), set.find("music")};
    const std::vector<ToPlane> words = compareWithPlane(set, corners, set.size());
    for (int k = 0; k < 3; ++k) {
        const ToPlane& w = words[corners[k]];
        CHECK(std::abs(w.similarity - 1) < 1e-4f && std::abs(w.weights[k] - 1) < 1e-3f);
    }

    // The same distance, measured to the point that the weights give. No other point is closer.
    const int n = set.dimensions();
    auto distance = [&](int word, glm::vec3 weights) {
        float squared = 0;
        for (int d = 0; d < n; ++d) {
            float v = set.vector(word)[d];
            for (int k = 0; k < 3; ++k) v -= weights[k] * set.vector(corners[k])[d];
            squared += v * v;
        }
        return squared;
    };
    for (const char* text : {"chocolate", "song", "jazz", "winter", "the"}) {
        const int word = set.find(text);
        const ToPlane& w = words[word];
        const float squared = distance(word, w.weights);
        CHECK(std::abs(w.weights.x + w.weights.y + w.weights.z - 1) < 1e-4f);
        CHECK(std::abs(1 - squared / 2 - w.similarity) < 1e-3f);
        for (const glm::vec3 step : {glm::vec3(0.1f, -0.1f, 0), glm::vec3(0, 0.1f, -0.1f), glm::vec3(-0.1f, 0, 0.1f)})
            CHECK(distance(word, w.weights + step) > squared && distance(word, w.weights - step) > squared);
    }
    CHECK(words[set.find("chocolate")].similarity > words[set.find("winter")].similarity + 0.2f);
}

/// Whether a point is between the rings of an arm.
bool isInside(const Arm& arm, glm::vec3 from, glm::vec3 to, glm::vec3 point) {
    const float t = glm::dot(point - from, to - from) / glm::dot(to - from, to - from) * Arm::kRings;
    if (t < 0 || t > Arm::kRings) return false;
    const int ring = std::min(int(t), Arm::kRings - 1);
    // Every ring goes around the middle of the arm, and so does its cut through the point. Inside is where
    // the same side of all edges is.
    const glm::vec3 axis = glm::normalize(to - from);
    auto corner = [&](int side) {
        side %= Arm::kSides;
        return glm::mix(arm.rings[ring][side], arm.rings[ring + 1][side], t - float(ring));
    };
    const glm::vec3 middle = from + (to - from) * (t / Arm::kRings);
    for (int s = 0; s < Arm::kSides; ++s) { // the triangles from the middle to each edge
        const glm::vec3 a = corner(s), b = corner(s + 1);
        const float u = glm::dot(glm::cross(a - middle, point - middle), axis);
        const float v = glm::dot(glm::cross(b - a, point - a), axis);
        const float w = glm::dot(glm::cross(middle - b, point - b), axis);
        if (u >= 0 && v >= 0 && w >= 0) return true;
    }
    return false;
}

void arms(const WordSet& set) {
    const glm::vec3 from = (set.mainDirections(set.find("cake")) + set.mainDirections(set.find("music"))) / 2.f;
    for (const char* text : {"chocolate", "songs", "espresso", "the"}) {
        const int word = set.find(text);
        const glm::vec3 to = set.mainDirections(word);
        std::vector<glm::vec3> others;
        for (int i = 0; i < set.size(); ++i)
            if (i != word) others.push_back(set.mainDirections(i));
        const Arm arm = Arm::make(from, to, others), whole = Arm::make(from, to, {});
        auto inside = [&](const Arm& a) {
            return std::count_if(others.begin(), others.end(), [&](glm::vec3 p) { return isInside(a, from, to, p); });
        };
        CHECK(inside(whole) > 10); // so there is something to leave out
        CHECK(inside(arm) == 0);
        CHECK(isInside(arm, from, to, glm::mix(from, to, 0.999f)));
    }
}

/// A volume that has grown and shrunk is like one that was made at that size.
void planeVolume(const WordSet& set) {
    const std::vector<int> corners{set.find("cake"), set.find("coffee"), set.find("music")};
    std::vector<float> similarities(set.size());
    const std::vector<ToPlane> all = compareWithPlane(set, {corners[0], corners[1], corners[2]}, set.size());
    for (int w = 0; w < set.size(); ++w) similarities[w] = all[w].similarity;
    for (const int w : corners) similarities[w] = -1;
    std::vector<PlaneVolume::Goal> goals;
    for (const int w : nearest(similarities, -1, 100))
        goals.push_back({w, {set.position(corners[0]), set.mainDirections(corners[0])}, {set.position(w), set.mainDirections(w)}});

    auto settle = [&](PlaneVolume& v) {
        for (int i = 0; i < 100; ++i) v.update(set, 0.1f);
    };
    auto visible = [](const PlaneVolume& v) {
        return std::count_if(v.branches().begin(), v.branches().end(), [](const auto& b) { return b.visible; });
    };
    PlaneVolume volume(goals, corners, set.size());
    volume.reach(20);
    volume.update(set, 0.016f);
    CHECK(visible(volume) == 10); // the rest follows, a few at a time
    const auto& first = volume.branches()[0];
    CHECK(glm::distance(first.shown[1].rings[Arm::kRings][0], first.goal.from[1]) <
          0.2f * glm::distance(first.goal.to[1], first.goal.from[1])); // it grows
    settle(volume);
    for (const int n : {100, 35, 36, 1, 20}) {
        volume.reach(n);
        settle(volume);
        CHECK(visible(volume) == n);
        PlaneVolume fresh(goals, corners, set.size());
        fresh.reach(n);
        settle(fresh);
        float difference = 0;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 2; ++k)
                for (int r = 0; r <= Arm::kRings; ++r)
                    for (int s = 0; s < Arm::kSides; ++s)
                        difference = std::max(difference, glm::distance(volume.branches()[i].shown[k].rings[r][s],
                                                                        fresh.branches()[i].shown[k].rings[r][s]));
        CHECK(difference < 1e-3f);
    }
}
} // namespace

int main() {
    const WordSet set = WordSet::load(WORDS_FILE);
    wordFile(set);
    similarWords(set);
    clustering(set);
    merging(set);
    motion();
    formulas(set);
    planes(set);
    arms(set);
    planeVolume(set);
    std::printf("%s\n", failures ? "failed" : "all passed");
    return failures ? 1 : 0;
}
