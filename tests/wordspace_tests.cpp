// Word Space without a window: the word file, the similarity search, the clustering and the zoom.
#include "Clusters.h"
#include "WordSet.h"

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

void zoom() {
    const Reveal reveal;
    auto shown = [&](float distance) {
        int n = 0;
        for (int i = 0; i < 20000; ++i) n += Reveal::visibility(distance, reveal.distance(i)) > 0;
        return n;
    };
    CHECK(std::abs(shown(reveal.overview) - int(reveal.fromAfar)) <= 1);
    CHECK(shown(reveal.overview / 2) > 4 * shown(reveal.overview));
    CHECK(shown(reveal.overview / 5) == 20000);
    CHECK(Reveal::visibility(0.1f, reveal.distance(19999)) == 1);
}
} // namespace

int main() {
    const WordSet set = WordSet::load(WORDS_FILE);
    wordFile(set);
    similarWords(set);
    clustering(set);
    zoom();
    std::printf("%s\n", failures ? "failed" : "all passed");
    return failures ? 1 : 0;
}
