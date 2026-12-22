#pragma once

#include "WordSet.h"

#include <array>
#include <random>

namespace wordspace {

/// Spherical k-means on the embeddings (not on the 3D layout), in small steps so that an app can
/// show it at work: every word joins the cluster whose centre is most similar, then each centre
/// moves to the mean of its words, until (almost) nothing changes.
class Clusters {
public:
    static constexpr int kHues = 8;

    struct Cluster {
        int count = 0;
        int hue = 0;              ///< 0 to kHues - 1; clusters that are neighbours in 3D differ
        glm::vec3 middle{0};      ///< of its words in the layout
        std::vector<int> typical; ///< frequent words near its centre
    };

    /// Starts over with `k` clusters of the first `words` words. The same seed gives the same result.
    void start(const WordSet& set, int words, int k, uint32_t seed) {
        set_ = &set;
        words_ = std::min(words, set.size());
        k_ = std::clamp(k, 1, std::max(words_, 1));
        next_ = changed_ = iterations_ = 0;
        settled_ = false;
        assignment_.assign(words_, -1);
        similarity_.assign(words_, 0.f);
        clusters_.assign(k_, {});
        chooseCentres(seed);
        sums_.assign(centres_.size(), 0.f);
        counts_.assign(k_, 0);
    }

    /// Assigns the next `count` words. Returns true when that completed an iteration.
    bool step(int count) {
        if (settled_ || !set_) return false;
        const int d = set_->dimensions();
        for (const int end = std::min(next_ + count, words_); next_ < end; ++next_) {
            const float* v = set_->vector(next_);
            int best = 0;
            float bestSimilarity = -2;
            for (int c = 0; c < k_; ++c) {
                const float s = dot(v, centre(c), d);
                if (s > bestSimilarity) best = c, bestSimilarity = s;
            }
            changed_ += best != assignment_[next_];
            assignment_[next_] = best;
            similarity_[next_] = bestSimilarity;
            float* sum = sums_.data() + size_t(best) * d;
            for (int i = 0; i < d; ++i) sum[i] += v[i];
            ++counts_[best];
        }
        if (next_ < words_) return false;
        finishIteration();
        return true;
    }

    bool settled() const { return settled_; }
    int iterations() const { return iterations_; }
    int changed() const { return lastChanged_; } ///< words that moved in the last iteration
    int count() const { return k_; }
    int words() const { return words_; }
    const Cluster& operator[](int cluster) const { return clusters_[cluster]; }
    /// -1 before the word was looked at for the first time.
    int of(int word) const { return word < words_ ? assignment_[word] : -1; }

private:
    const float* centre(int c) const { return centres_.data() + size_t(c) * set_->dimensions(); }

    /// k-means++: each further centre is a word that is unlike the ones so far, by chance. Only
    /// frequent words, whose embeddings are the most reliable.
    void chooseCentres(uint32_t seed) {
        const int d = set_->dimensions(), candidates = std::min(words_, std::max(4000, k_));
        std::mt19937 random(seed); // the distributions of <random> differ between platforms
        auto chance = [&] { return double(random()) / 4294967296.0; };
        centres_.clear();
        std::vector<int> seeds;
        std::vector<double> distance(candidates, 1.0);
        for (int c = 0; c < k_; ++c) {
            double total = 0;
            for (const double x : distance) total += x * x;
            double left = chance() * total;
            int pick = 0;
            for (int i = 0; i < candidates; ++i) {
                if (distance[i] <= 0) continue;
                pick = i;
                if ((left -= distance[i] * distance[i]) <= 0) break;
            }
            seeds.push_back(pick);
            const float* v = set_->vector(pick);
            centres_.insert(centres_.end(), v, v + d);
            for (int i = 0; i < candidates; ++i)
                distance[i] = std::min(distance[i], std::max(0.0, 1.0 - dot(v, set_->vector(i), d)));
            distance[pick] = 0;
        }
        // Hues stay for the whole run, so that a cluster is not repainted while it settles. Each is
        // used once before any repeats, and then as far away from its other use as possible.
        for (int c = 0; c < k_; ++c) {
            clusters_[c].hue = c % kHues;
            if (c < kHues) continue;
            std::array<float, kHues> gap;
            gap.fill(1e9f);
            std::array<int, kHues> uses{};
            for (int o = 0; o < c; ++o) {
                const int hue = clusters_[o].hue;
                gap[hue] = std::min(gap[hue], glm::distance(set_->position(seeds[c]), set_->position(seeds[o])));
                ++uses[hue];
            }
            int best = -1;
            for (int h = 0; h < kHues; ++h)
                if (uses[h] == c / kHues && (best < 0 || gap[h] > gap[best])) best = h;
            if (best >= 0) clusters_[c].hue = best;
        }
    }

    void finishIteration() {
        const int d = set_->dimensions();
        for (int c = 0; c < k_; ++c) {
            clusters_[c].count = counts_[c];
            if (counts_[c] == 0) continue; // keeps its centre and may win words back
            const std::span<float> sum(sums_.data() + size_t(c) * d, size_t(d));
            normalize(sum);
            std::copy(sum.begin(), sum.end(), centres_.begin() + std::ptrdiff_t(c) * d);
        }
        describe();
        ++iterations_;
        lastChanged_ = changed_;
        // The last few words can go back and forth for long without a visible difference.
        settled_ = changed_ <= words_ / 400 || iterations_ >= 100;
        next_ = changed_ = 0;
        std::fill(sums_.begin(), sums_.end(), 0.f);
        std::fill(counts_.begin(), counts_.end(), 0);
    }

    void describe() {
        constexpr int kTypical = 3;
        std::vector<std::array<float, kTypical>> scores(k_);
        for (int c = 0; c < k_; ++c) {
            clusters_[c].typical.clear();
            clusters_[c].middle = glm::vec3(0);
            scores[c].fill(-1e9f);
        }
        std::vector<std::array<int, kTypical>> best(k_);
        for (auto& b : best) b.fill(-1);
        for (int w = 0; w < words_; ++w) {
            const int c = assignment_[w];
            clusters_[c].middle += set_->position(w) / float(clusters_[c].count);
            // Near the centre and well known: rare words can be more typical, but say less.
            float score = similarity_[w] + 0.12f * set_->frequency(w);
            int word = w;
            for (int i = 0; i < kTypical; ++i)
                if (score > scores[c][i]) std::swap(score, scores[c][i]), std::swap(word, best[c][i]);
        }
        for (int c = 0; c < k_; ++c)
            for (const int w : best[c])
                if (w >= 0) clusters_[c].typical.push_back(w);
    }

    const WordSet* set_ = nullptr;
    int words_ = 0, k_ = 0, next_ = 0, changed_ = 0, lastChanged_ = 0, iterations_ = 0;
    bool settled_ = false;
    std::vector<int> assignment_, counts_;
    std::vector<float> similarity_, centres_, sums_;
    std::vector<Cluster> clusters_;
};

} // namespace wordspace
