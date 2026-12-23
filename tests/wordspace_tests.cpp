// Word Space without a window: the word file, the similarity search, the clustering, the merging of
// close words, the formulas and the movement of the camera.
#include "Clusters.h"
#include "Combine.h"
#include "Hull.h"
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

    CHECK(lastWord("cake + choc") == "choc");
    CHECK(lastWord("cake + ").empty());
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
    const std::vector<float> similarities = similaritiesToPlane(set, corners, set.size());
    for (const int corner : corners) CHECK(std::abs(similarities[corner] - 1) < 1e-4f);

    // The same with vectors: two directions at right angles span the plane.
    const int n = set.dimensions();
    auto from = [&](int word) { // the first corner
        std::vector<float> v(n);
        for (int d = 0; d < n; ++d) v[d] = set.vector(word)[d] - set.vector(corners[0])[d];
        return v;
    };
    auto remove = [&](std::vector<float>& v, const std::vector<float>& direction) {
        const float along = dot(v.data(), direction.data(), n);
        for (int d = 0; d < n; ++d) v[d] -= along * direction[d];
    };
    std::vector<float> x = from(corners[1]), y = from(corners[2]);
    normalize(x);
    remove(y, x);
    normalize(y);
    for (const char* text : {"chocolate", "song", "jazz", "winter", "the"}) {
        std::vector<float> v = from(set.find(text));
        remove(v, x);
        remove(v, y);
        CHECK(std::abs(1 - dot(v.data(), v.data(), n) / 2 - similarities[set.find(text)]) < 1e-3f);
    }
    CHECK(similarities[set.find("chocolate")] > similarities[set.find("winter")] + 0.2f);
}

void hulls() {
    std::vector<glm::vec3> points{{0.5f, 0.5f, 0.5f}, {0.2f, 0.4f, 0.7f}}; // inside
    CHECK(convexHull(points).empty());
    for (const glm::vec3 p : {glm::vec3(0, 0, 0), glm::vec3(3, 0, 0), glm::vec3(0, 3, 0), glm::vec3(0, 0, 3)})
        points.push_back(p);
    const auto faces = convexHull(points);
    CHECK(faces.size() == 4);
    for (const auto& [a, b, c] : faces) {
        CHECK(a > 1 && b > 1 && c > 1);
        const glm::vec3 normal = glm::cross(points[b] - points[a], points[c] - points[a]);
        CHECK(glm::dot(points[0] - points[a], normal) < 0); // away from the inside
    }
    CHECK(convexHull({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}).empty());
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
    hulls();
    std::printf("%s\n", failures ? "failed" : "all passed");
    return failures ? 1 : 0;
}
