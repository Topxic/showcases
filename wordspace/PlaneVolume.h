#pragma once

#include "Arm.h"
#include "WordSet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace wordspace {

/// The volume between three words and the ones closest to their plane: an Arm to each of these, in both
/// arrangements (0 = UMAP, 1 = PCA). When it reaches out to more words or fewer, it grows and shrinks.
class PlaneVolume {
public:
    /// A word that the volume can reach, and the point of the triangle where its arm begins.
    struct Goal {
        int word;
        std::array<glm::vec3, 2> from, to;
    };
    struct Branch {
        Goal goal;
        std::array<Arm, 2> arm, shown; ///< how it should be, and is on its way there
        bool wanted = false;           ///< the volume reaches to it
        bool stale = false;            ///< `arm` has to be made again
        bool visible = false;
    };

    PlaneVolume() = default;
    /// `goals` has the closest word first. All of the first `count` words that the volume does not reach are
    /// left out of it.
    PlaneVolume(const std::vector<Goal>& goals, const std::vector<int>& corners, int count)
        : corners_(corners), count_(count) {
        for (const Goal& g : goals) {
            branches_.push_back({g, {}, {}});
            for (int k = 0; k < 2; ++k)
                for (auto& ring : branches_.back().shown[k].rings) ring.fill(g.from[k]);
        }
    }

    /// Reaches out to the first `n` words.
    void reach(int n) {
        n = std::clamp(n, 0, int(branches_.size()));
        for (int i = std::min(n, reached_); i < std::max(n, reached_); ++i) {
            branches_[i].wanted = branches_[i].stale = i < n;
            // The others leave out a word only as long as it is not reached.
            for (int j = 0; j < std::min(n, reached_); ++j)
                for (int k = 0; k < 2; ++k)
                    branches_[j].stale |= Arm::isNear(branches_[j].goal.from[k], branches_[j].goal.to[k], branches_[i].goal.to[k]);
        }
        reached_ = n;
    }

    /// Grows for `dt` seconds. Making an arm takes a while, so only up to `most` are made at a time.
    void update(const WordSet& set, float dt, int most = 10) {
        if (std::any_of(branches_.begin(), branches_.end(), [](const Branch& b) { return b.stale; })) {
            std::vector<bool> inside(count_, false);
            for (const int w : corners_) inside[w] = true;
            for (int i = 0; i < reached_; ++i) inside[branches_[i].goal.word] = true;
            std::array<std::vector<glm::vec3>, 2> others;
            for (int w = 0; w < count_; ++w)
                if (!inside[w]) others[0].push_back(set.position(w)), others[1].push_back(set.mainDirections(w));
            for (Branch& b : branches_) {
                if (!b.stale || most-- <= 0) continue;
                for (int k = 0; k < 2; ++k) b.arm[k] = Arm::make(b.goal.from[k], b.goal.to[k], others[k]);
                b.stale = false;
                b.visible = true;
            }
        }
        const float t = 1 - std::exp(-6 * dt);
        for (Branch& b : branches_) {
            if (!b.visible) continue;
            float left = 0; // of an arm that is drawn in
            for (int k = 0; k < 2; ++k)
                for (int r = 0; r <= Arm::kRings; ++r)
                    for (int s = 0; s < Arm::kSides; ++s) {
                        glm::vec3& at = b.shown[k].rings[r][s];
                        at += ((b.wanted ? b.arm[k].rings[r][s] : b.goal.from[k]) - at) * t;
                        if (!b.wanted) left = std::max(left, glm::distance(at, b.goal.from[k]));
                    }
            if (!b.wanted && left < 0.01f) b.visible = false;
        }
    }

    const std::vector<Branch>& branches() const { return branches_; }

private:
    std::vector<Branch> branches_;
    std::vector<int> corners_;
    int count_ = 0, reached_ = 0;
};

} // namespace wordspace
