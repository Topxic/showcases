#pragma once

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace wordspace {

/// Lets one point stand for all words around it, so that a picture from afar is not covered by
/// points. Every word has a parent, the nearest one that is more frequent. Where the two are too close
/// on screen, the word joins its parent, so the most frequent word of a region represents it, and
/// coming closer takes the groups apart again, down to single words.
class Merging {
public:
    /// `positions` in order of frequency. Words only join others with the same `groups` entry
    /// (0 or 1); no groups = all may join.
    void build(std::span<const glm::vec3> positions, std::span<const uint8_t> groups = {}) {
        const int n = int(positions.size());
        positions_ = positions;
        parent_.assign(n, -1);
        gap_.assign(n, std::numeric_limits<float>::infinity());
        children_.assign(n, {-1, -1});
        std::array<int, 2> roots{-1, -1};
        // A k-d tree that grows with each word holds exactly the more frequent ones when it is asked.
        for (int i = 0; i < n; ++i) {
            int& root = roots[groups.empty() ? 0 : groups[i] != 0];
            if (root < 0) {
                root = i;
                continue;
            }
            float best = std::numeric_limits<float>::infinity();
            search(root, 0, positions[i], best, parent_[i]);
            gap_[i] = std::sqrt(best);
            insert(root, i);
        }
        positions_ = {};
    }

    int size() const { return int(parent_.size()); }
    /// Always a smaller number than `word`; -1 for the most frequent word of all (or of its group).
    int parent(int word) const { return parent_[word]; }
    float gap(int word) const { return gap_[word]; }

    /// 0 = part of its parent, 1 = on its own. `pixels` is the size of the gap to the parent on screen.
    static float apart(float pixels, float mergeBelow) {
        const float t = std::clamp((pixels - mergeBelow) / (0.35f * mergeBelow), 0.f, 1.f);
        return t * t * (3 - 2 * t);
    }

    /// How many words each point stands for, given how far each has split off (see apart). Points in
    /// between two states share their words with the parent, so the sum is always size().
    void count(std::span<const float> apart, std::vector<float>& words) const {
        words.assign(size(), 1.f);
        for (int i = size() - 1; i >= 0; --i) { // children come after their parents
            if (parent_[i] < 0) continue;
            words[parent_[i]] += words[i] * (1 - apart[i]);
            words[i] *= apart[i];
        }
    }

private:
    void search(int node, int axis, glm::vec3 p, float& best, int& nearest) const {
        if (node < 0) return;
        const glm::vec3 d = p - positions_[node];
        if (const float squared = glm::dot(d, d); squared < best) best = squared, nearest = node;
        const int side = d[axis] >= 0, next = (axis + 1) % 3;
        search(children_[node][side], next, p, best, nearest);
        if (d[axis] * d[axis] < best) search(children_[node][1 - side], next, p, best, nearest);
    }
    void insert(int node, int added) {
        for (int axis = 0;; axis = (axis + 1) % 3) {
            int& child = children_[node][positions_[added][axis] >= positions_[node][axis]];
            if (child < 0) {
                child = added;
                return;
            }
            node = child;
        }
    }

    std::span<const glm::vec3> positions_; // during build only
    std::vector<int> parent_;
    std::vector<float> gap_;
    std::vector<std::array<int, 2>> children_;
};

} // namespace wordspace
