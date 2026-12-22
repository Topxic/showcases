#pragma once

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wordspace {

inline float dot(const float* a, const float* b, int n) {
    // Four sums, so that the compiler can use vector instructions without -ffast-math.
    float s[4] = {};
    int i = 0;
    for (; i + 4 <= n; i += 4)
        for (int k = 0; k < 4; ++k) s[k] += a[i + k] * b[i + k];
    for (; i < n; ++i) s[0] += a[i] * b[i];
    return s[0] + s[1] + s[2] + s[3];
}

inline void normalize(std::span<float> v) {
    const float length = std::sqrt(dot(v.data(), v.data(), int(v.size())));
    if (length > 0)
        for (float& x : v) x /= length;
}

/// The vocabulary, most frequent word first: text, embedding and 3D layout. The file format is
/// described in tools/build_words.py.
class WordSet {
public:
    static WordSet load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t at = 0;
        auto read = [&](void* to, size_t size) {
            if (at + size > bytes.size()) throw std::runtime_error(path + " is cut short");
            std::memcpy(to, bytes.data() + at, size);
            at += size;
        };
        char magic[4];
        uint32_t header[3];
        read(magic, sizeof magic);
        read(header, sizeof header);
        if (std::memcmp(magic, "PLRW", 4) != 0 || header[0] != 1)
            throw std::runtime_error(path + " is not a word file of version 1");

        WordSet w;
        const size_t count = header[1];
        w.dimensions_ = int(header[2]);
        w.layout_.resize(count);
        w.frequency_.resize(count);
        read(w.layout_.data(), count * sizeof(glm::vec3));
        read(w.frequency_.data(), count * sizeof(float));
        std::vector<int8_t> quantized(count * w.dimensions_);
        read(quantized.data(), quantized.size());
        w.vectors_.assign(quantized.begin(), quantized.end());
        for (size_t i = 0; i < count; ++i)
            normalize({w.vectors_.data() + i * w.dimensions_, size_t(w.dimensions_)});

        w.text_.reserve(count);
        for (auto from = bytes.begin() + std::ptrdiff_t(at); from != bytes.end();) {
            const auto to = std::find(from, bytes.end(), '\n');
            w.text_.emplace_back(from, to);
            from = to == bytes.end() ? to : to + 1;
        }
        if (w.text_.size() != count) throw std::runtime_error(path + ": wrong number of words");
        return w;
    }

    int size() const { return int(text_.size()); }
    int dimensions() const { return dimensions_; }
    const std::string& text(int word) const { return text_[word]; }
    /// Unit length, so the dot product of two words is their cosine similarity.
    const float* vector(int word) const { return vectors_.data() + size_t(word) * dimensions_; }
    /// Zipf scale: log10 of the uses per billion words.
    float frequency(int word) const { return frequency_[word]; }
    /// UMAP layout: words used in similar contexts are close together.
    glm::vec3 position(int word) const { return layout_[word]; }
    /// The three directions in which the embeddings differ most (PCA), scaled to a similar size.
    glm::vec3 mainDirections(int word) const {
        const float* v = vector(word);
        return 11.f * glm::vec3(v[0], v[1], v[2]);
    }

    int find(const std::string& text) const {
        const auto at = std::find(text_.begin(), text_.end(), text);
        return at == text_.end() ? -1 : int(at - text_.begin());
    }

    /// Cosine similarity of `word` to each of the first `count` words.
    std::vector<float> similarities(int word, int count) const {
        std::vector<float> s(count);
        for (int i = 0; i < count; ++i) s[i] = dot(vector(word), vector(i), dimensions_);
        return s;
    }

private:
    int dimensions_ = 0;
    std::vector<std::string> text_;
    std::vector<glm::vec3> layout_;
    std::vector<float> frequency_, vectors_;
};

/// The `n` words with the highest `similarities`, without `word` itself, best first.
inline std::vector<int> nearest(const std::vector<float>& similarities, int word, int n) {
    std::vector<int> order(similarities.size());
    std::iota(order.begin(), order.end(), 0);
    if (word >= 0 && word < int(order.size())) order.erase(order.begin() + word);
    n = std::min(n, int(order.size()));
    std::partial_sort(order.begin(), order.begin() + n, order.end(),
                      [&](int a, int b) { return similarities[a] > similarities[b]; });
    order.resize(n);
    return order;
}

/// Which words can be seen from where: `fromAfar` words from the distance `overview`, and more of
/// the less frequent ones the closer the camera gets.
struct Reveal {
    float overview = 14;
    float fromAfar = 900;

    /// The distance within which the word with this frequency rank (0 = most frequent) is drawn.
    float distance(int rank) const { return overview * std::pow(fromAfar / float(rank + 1), 1.f / kGrowth); }
    /// 0 = hidden, 1 = full size; words grow in over the last fifth. The shader does the same.
    static float visibility(float distanceToCamera, float reveal) {
        const float t = std::clamp((reveal - distanceToCamera) / (0.2f * reveal), 0.f, 1.f);
        return t * t * (3 - 2 * t);
    }

private:
    /// Half the distance shows 2^kGrowth times as many words. A bit less than 3, by which the
    /// space in view shrinks, so that the picture gets calmer towards single words.
    static constexpr float kGrowth = 2.4f;
};

} // namespace wordspace
