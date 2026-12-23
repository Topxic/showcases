#pragma once

#include "WordSet.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace wordspace {

/// Words combined like numbers, on their embeddings:
///   cake + chocolate       what both have in common
///   king - man + woman     what `king` would be for a woman (analogy)
///   2*cake + chocolate     closer to cake
///   cold > hot             the way from one word to the other
struct Formula {
    struct Term {
        int word;
        float weight; ///< negative = subtracted
    };
    std::vector<Term> terms;
    bool path = false;
    std::string error; ///< what is wrong with it, for the user; empty if it can be used

    static Formula parse(const WordSet& set, std::string_view text) {
        Formula f;
        size_t at = 0;
        auto skipSpace = [&] {
            while (at < text.size() && std::isspace(uint8_t(text[at]))) ++at;
        };
        auto take = [&](char c) {
            skipSpace();
            if (at >= text.size() || text[at] != c) return false;
            ++at;
            return true;
        };
        auto number = [&]() -> std::optional<float> {
            skipSpace();
            std::string digits;
            size_t end = at;
            for (; end < text.size() && (std::isdigit(uint8_t(text[end])) || text[end] == '.' || text[end] == ',');
                 ++end)
                digits += text[end] == ',' ? '.' : text[end];
            if (digits.empty()) return {};
            at = end;
            return float(std::atof(digits.c_str()));
        };
        auto failed = [&](std::string why) {
            f.error = std::move(why);
            return f;
        };

        while (skipSpace(), at < text.size()) {
            float weight = 1;
            // Two words in a row are added.
            for (bool sign = true; sign;) {
                if (take('-')) weight = -weight;
                else if (!take('+')) sign = false;
            }
            if (!f.terms.empty() && take('>')) f.path = true;
            if (const auto factor = number()) {
                weight *= *factor;
                take('*');
            }
            skipSpace();
            const size_t from = at;
            while (at < text.size() && isLetter(text[at])) ++at;
            if (at == from)
                return failed(at == text.size() ? "A word is missing at the end"
                                                : "\"" + std::string(1, text[at]) + "\" has no meaning here");
            const std::string name = lower(text.substr(from, at - from));
            const int word = set.find(name);
            if (word < 0) return failed("\"" + name + "\" is not in the vocabulary");
            if (take('*')) {
                const auto factor = number();
                if (!factor) return failed("A number is missing behind *");
                weight *= *factor;
            }
            f.terms.push_back({word, weight});
        }
        if (f.terms.size() < 2) return failed("Combine it with another word");
        if (f.path && (f.terms.size() != 2 || f.terms[0].weight != 1 || f.terms[1].weight != 1 ||
                       f.terms[0].word == f.terms[1].word))
            return failed("A path leads from one word to another");
        return f;
    }

    std::string text(const WordSet& set) const {
        std::string s;
        for (const Term& t : terms) {
            if (!s.empty()) s += path ? " > " : t.weight < 0 ? " - " : " + ";
            else if (t.weight < 0) s += "-";
            if (std::abs(t.weight) != 1) {
                char factor[24];
                std::snprintf(factor, sizeof factor, "%g*", std::abs(t.weight));
                s += factor;
            }
            s += set.text(t.word);
        }
        return s;
    }

    static bool isLetter(char c) { return std::isalpha(uint8_t(c)) || uint8_t(c) >= 128; }
    static std::string lower(std::string_view text) {
        std::string s(text);
        for (char& c : s) c = char(std::tolower(uint8_t(c)));
        return s;
    }
};

/// The word at the end of `text`, which is still being typed. Empty behind a space or a sign.
inline std::string_view lastWord(std::string_view text) {
    size_t from = text.size();
    while (from > 0 && Formula::isLetter(text[from - 1])) --from;
    return text.substr(from);
}

/// Words that begin like that: `start` itself, then the most frequent ones.
inline std::vector<int> suggest(const WordSet& set, std::string_view start, int n) {
    std::vector<int> words;
    if (start.empty()) return words;
    const std::string begin = Formula::lower(start);
    if (const int exact = set.find(begin); exact >= 0) words.push_back(exact);
    for (int i = 0; i < set.size() && int(words.size()) < n; ++i)
        if (set.text(i).size() > begin.size() && set.text(i).compare(0, begin.size(), begin) == 0) words.push_back(i);
    return words;
}

/// The point a sum leads to, with unit length like the words. Empty if nothing is left of it.
inline std::vector<float> sum(const WordSet& set, const std::vector<Formula::Term>& terms) {
    std::vector<float> v(set.dimensions(), 0.f);
    for (const auto& [word, weight] : terms)
        for (int d = 0; d < set.dimensions(); ++d) v[d] += weight * set.vector(word)[d];
    if (dot(v.data(), v.data(), set.dimensions()) < 1e-6f) return {};
    normalize(v);
    return v;
}

/// Words on the way from one to another, both included, out of the first `count`: each step gets closer
/// to the target, and the steps are as small and even as possible.
inline std::vector<int> wordPath(const WordSet& set, int from, int to, int count) {
    constexpr int kSteps = 5;       // words in between
    constexpr size_t kChoice = 100; // near each point of the straight line, to choose from
    const int n = set.dimensions();
    // How far a word is on the way.
    auto progress = [&](int w) { return dot(set.vector(w), set.vector(to), n) - dot(set.vector(w), set.vector(from), n); };
    for (int steps = kSteps; steps > 0; --steps) {
        std::vector<std::vector<int>> layers{{from}};
        for (int k = 1; k <= steps; ++k) {
            const float t = float(k) / float(steps + 1);
            const std::vector<float> point = sum(set, {{from, 1 - t}, {to, t}});
            if (point.empty()) return {from, to};
            const std::vector<float> similarities = set.similarities(point.data(), count);
            layers.push_back(nearest(similarities, -1, int(kChoice) + 2));
            std::erase_if(layers.back(), [&](int w) { return w == from || w == to; });
        }
        layers.push_back({to});

        // The cheapest way through the layers, one after the other.
        constexpr float kNever = std::numeric_limits<float>::infinity();
        std::vector<float> cost{0.f};
        std::vector<std::vector<int>> before;
        for (size_t k = 1; k < layers.size(); ++k) {
            std::vector<float> next(layers[k].size(), kNever);
            before.emplace_back(layers[k].size(), 0);
            std::vector<float> reached;
            for (const int w : layers[k - 1]) reached.push_back(progress(w));
            for (size_t b = 0; b < layers[k].size(); ++b) {
                const float at = progress(layers[k][b]);
                for (size_t a = 0; a < layers[k - 1].size(); ++a) {
                    if (reached[a] >= at || cost[a] == kNever) continue;
                    const float step = 1 - dot(set.vector(layers[k - 1][a]), set.vector(layers[k][b]), n);
                    // The third power avoids large steps.
                    if (const float c = cost[a] + step * step * step; c < next[b]) next[b] = c, before.back()[b] = int(a);
                }
            }
            cost = std::move(next);
        }
        if (cost[0] == kNever) continue; // too close together for so many
        std::vector<int> path{to};
        for (size_t k = layers.size() - 1, at = 0; k > 0; --k) {
            at = size_t(before[k - 1][at]);
            path.push_back(layers[k - 1][at]);
        }
        std::reverse(path.begin(), path.end());
        return path;
    }
    return {from, to};
}

/// The UMAP layout is not a formula, so a new point goes to its most similar words (best first).
inline glm::vec3 placeAmong(const WordSet& set, const std::vector<int>& words, const std::vector<float>& similarities) {
    glm::vec3 place(0);
    float total = 0;
    for (size_t i = 0; i < std::min<size_t>(words.size(), 8); ++i) {
        const float weight = std::exp(20 * (similarities[words[i]] - similarities[words[0]]));
        place += weight * set.position(words[i]);
        total += weight;
    }
    return total > 0 ? place / total : place;
}

} // namespace wordspace
