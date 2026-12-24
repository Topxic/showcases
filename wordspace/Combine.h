#pragma once

#include "WordSet.h"

#include <algorithm>
#include <array>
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
///   cake, coffee, music    the plane through three words
struct Formula {
    enum class Kind { Sum, Path, Plane };
    struct Term {
        int word;
        float weight; ///< negative = subtracted
    };
    std::vector<Term> terms;
    Kind kind = Kind::Sum;
    std::string error;  ///< what is wrong with it, for the user; empty if it can be used
    size_t errorAt = 0; ///< where to go on typing to correct it, in bytes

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
        auto failed = [&](std::string why, size_t where = std::string_view::npos) {
            f.error = std::move(why);
            f.errorAt = std::min(where, text.size());
            return f;
        };
        bool signs = false; // + or -, which don't go together with the others
        bool mixed = false;

        while (skipSpace(), at < text.size()) {
            float weight = 1;
            // Two words in a row are added.
            for (bool sign = true; sign;) {
                if (take('-')) weight = -weight;
                else if (!take('+') && !take('&')) sign = false;
                signs |= sign && !f.terms.empty();
            }
            if (!f.terms.empty()) {
                const Kind before = f.kind;
                if (take('>')) f.kind = Kind::Path;
                else if (take(',')) f.kind = Kind::Plane;
                mixed |= before != Kind::Sum && f.kind != before;
            }
            if (const auto factor = number()) {
                weight *= *factor;
                take('*');
            }
            skipSpace();
            const size_t from = at;
            while (at < text.size() && isLetter(text[at])) ++at;
            if (at == from)
                return failed(at == text.size() ? "A word is missing at the end"
                                                : "\"" + std::string(1, text[at]) +
                                                      "\" has no meaning here. Write + - > or , between words",
                              at == text.size() ? at : at + 1);
            const std::string name = lower(text.substr(from, at - from));
            const int word = set.find(name);
            if (word < 0) return failed("\"" + name + "\" is not in the vocabulary", at);
            if (take('*')) {
                const auto factor = number();
                if (!factor) return failed("A number is missing behind *");
                weight *= *factor;
            }
            f.terms.push_back({word, weight});
        }
        if (f.terms.size() < 2) return failed("Add another word, as in cake + chocolate");
        if (mixed || (signs && f.kind != Kind::Sum)) return failed("Use only one kind of sign: + and -, or >, or commas");
        if (f.kind == Kind::Sum) return f;
        const size_t needed = f.kind == Kind::Path ? 2 : 3;
        bool valid = f.terms.size() == needed;
        for (size_t i = 0; i < f.terms.size(); ++i) {
            valid &= f.terms[i].weight == 1;
            for (size_t j = 0; j < i; ++j) valid &= f.terms[i].word != f.terms[j].word;
        }
        if (!valid)
            return failed(f.kind == Kind::Path ? "A path has two different words, as in cold > hot"
                                               : "A plane needs three different words, as in cake, coffee, music");
        return f;
    }

    std::string text(const WordSet& set) const {
        std::string s;
        for (const Term& t : terms) {
            if (kind == Kind::Plane) s += s.empty() ? "" : ", ";
            else if (!s.empty()) s += kind == Kind::Path ? " > " : t.weight < 0 ? " - " : " + ";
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

/// Formulas with a telling result, to try out. The comments say what they lead to.
struct Examples {
    const char* title;
    std::vector<const char*> formulas;
};
inline const std::array<Examples, 3> kExamples{{
    {"Arithmetic: + blends words, - takes a meaning away, 2* counts double",
     {"cake + chocolate",           // cupcakes, dessert
      "king - man + woman",         // queen
      "paris - france + italy",     // rome
      "apple - fruit",              // ipad, macbook
      "python - snake",             // compile, java
      "nurse - hospital + school",  // teacher
      "mozart - music + physics"}}, // relativity, einstein
    {"Paths: > goes from word to word",
     {"paris > tokyo",              // france, italy, europe, asia, japan
      "bicycle > rocket",           // bikes, motorcycles, vehicles, helicopters, rockets
      "dog > robot",                // dogs, cats, animals, humans, robots
      "coffee > sleep",             // drinks, drink, drank, slept, asleep
      "student > president",        // undergraduate, graduate, professor, associate, vice
      "war > peace"}},              // army, soldiers, troops, rebels, truce
    {"Planes: commas between three words",
     {"cake, coffee, music",        // chocolate, songs, espresso
      "earth, water, fire",         // planet, ocean, flames, heat
      "mother, father, child",      // daughter, grandfather, husband
      "science, religion, art",     // beliefs, painting, philosophy
      "rock, jazz, opera",          // blues, orchestra, punk
      "gold, silver, bronze"}},     // sterling, platinum, medal
}};

/// The word that `cursor` is in or right behind, which is being typed. Empty behind a space or a sign.
struct WordAt {
    size_t from, to;
};
inline WordAt wordAt(std::string_view text, size_t cursor) {
    size_t from = std::min(cursor, text.size()), to = from;
    while (from > 0 && Formula::isLetter(text[from - 1])) --from;
    if (from == to) return {from, from};
    while (to < text.size() && Formula::isLetter(text[to])) ++to;
    return {from, to};
}

/// The signs that can follow a word at the end of `text`.
inline std::string nextSigns(std::string_view text) {
    if (text.find('>') != text.npos) return "";
    if (const auto commas = std::count(text.begin(), text.end(), ','); commas > 0) return commas < 2 ? "," : "";
    return text.find_first_of("+-&*") != text.npos ? "+-" : "+->,";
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

/// Words that are spelled almost like `word`: the fewest mistakes first, then the most frequent ones.
inline std::vector<int> correct(const WordSet& set, std::string_view word, int n) {
    const std::string typed = Formula::lower(word);
    const int length = int(typed.size()), most = length < 5 ? 1 : 2;
    std::vector<std::pair<int, int>> found; // mistakes, word
    std::vector<int> before, last, row;
    for (int w = 0; w < set.size() && length > 1; ++w) {
        const std::string& other = set.text(w);
        if (std::abs(int(other.size()) - length) > most) continue;
        // Letters that are wrong, missing, too many or swapped with the next one count as one mistake.
        last.resize(other.size() + 1);
        for (size_t j = 0; j < last.size(); ++j) last[j] = int(j);
        for (int i = 1; i <= length; ++i) {
            row.assign(other.size() + 1, i);
            for (size_t j = 1; j < row.size(); ++j) {
                row[j] = std::min({last[j] + 1, row[j - 1] + 1, last[j - 1] + (typed[i - 1] != other[j - 1])});
                if (i > 1 && j > 1 && typed[i - 1] == other[j - 2] && typed[i - 2] == other[j - 1])
                    row[j] = std::min(row[j], before[j - 2] + 1);
            }
            before = std::move(last);
            last = std::move(row);
        }
        if (last.back() <= most) found.emplace_back(last.back(), w);
    }
    std::sort(found.begin(), found.end());
    std::vector<int> words;
    for (size_t i = 0; i < found.size() && int(i) < n; ++i) words.push_back(found[i].second);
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

/// How a word lies to the plane through three words.
struct ToPlane {
    glm::vec3 weights; ///< the nearest point of the plane is this mixture of the three; they add up to 1
    float similarity;  ///< 1 on the plane; at any distance what the cosine similarity of two words that far apart is
};

/// The first `count` words and the plane through `corners`, three different words, in the space of the
/// embeddings. All of them have unit length, so their similarities say everything about their distances.
inline std::vector<ToPlane> compareWithPlane(const WordSet& set, const std::array<int, 3>& corners, int count) {
    const int n = set.dimensions();
    auto between = [&](int i, int j) { return dot(set.vector(corners[i]), set.vector(corners[j]), n); };
    const float ab = between(0, 1), ac = between(0, 2), bc = between(1, 2);
    // From the first corner, u and v lead to the others.
    const float uu = 2 - 2 * ab, vv = 2 - 2 * ac, uv = bc - ab - ac + 1, determinant = uu * vv - uv * uv;
    std::array<std::vector<float>, 3> to;
    for (int k = 0; k < 3; ++k) to[k] = set.similarities(corners[k], count);
    std::vector<ToPlane> words(count);
    for (int w = 0; w < count; ++w) {
        const float a = to[0][w], pu = to[1][w] - a - ab + 1, pv = to[2][w] - a - ac + 1;
        const float x = (pu * vv - pv * uv) / determinant, y = (pv * uu - pu * uv) / determinant;
        const float squaredDistance = std::max(2 - 2 * a - x * pu - y * pv, 0.f);
        words[w] = {{1 - x - y, x, y}, 1 - squaredDistance / 2};
    }
    return words;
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
