#pragma once

#include "Trainer.h"

#include <chrono>
#include <optional>
#include <utility>

namespace splat {

/// Training while the app goes on drawing: every frame it gives the GPU as many steps as it can take without
/// holding up the picture, and now and then it hands out the Gaussians to look at.
class LiveTraining {
public:
    LiveTraining(plr::rhi::Device& device, const std::string& shaders, Scene scene, const Training& training)
        : device_(device), scene_(std::move(scene)), goal_(training.steps), trainer_(device, shaders, scene_, training) {}

    /// Once per frame.
    void update() {
        if (stopped_) return;
        // Two pieces of work, so that the GPU has the next one when it is done with the first.
        while (running_ < 2 && !trainer_.waiting() && trainer_.steps() < goal_) begin();
        const bool last = trainer_.steps() >= goal_ && running_ == 0;
        const double wait = std::min(5.0, 0.5 + 0.1 * seconds(began_));
        if (reading_ || trainer_.waiting() || lastShown_ || (!last && seconds(shown_) < wait)) return;
        reading_ = true;
        lastShown_ = last;
        trainer_.read([this](Cloud cloud) {
            reading_ = false;
            shown_ = Clock::now();
            if (!stopped_) cloud_ = std::move(cloud);
        });
    }

    /// The Gaussians, if there are newer ones than last time.
    std::optional<Cloud> take() { return std::exchange(cloud_, std::nullopt); }

    int steps() const { return trainer_.steps(); }
    uint32_t count() const { return trainer_.count(); }
    int goal() const { return goal_; }
    /// The final Gaussians have been handed out.
    bool finished() const { return lastShown_ && !reading_ && !cloud_; }

    /// Ends the training early; the Gaussians as they are now become the final ones.
    void finishNow() { goal_ = trainer_.steps(); }
    /// Stops all work. The object can be destroyed as soon as idle() is true.
    void stop() { stopped_ = true; }
    bool idle() const { return running_ == 0 && !reading_ && !trainer_.waiting(); }

    /// Finds out how long the parts of a step take. Only after finished().
    void measure() {
        if (partSeconds_.empty()) rehearse(0);
    }
    /// Seconds for the work up to a part, or 0 if that is not known yet.
    double secondsUpTo(Trainer::Part part) const {
        return size_t(part) < partSeconds_.size() ? partSeconds_[size_t(part)] : 0;
    }

    const Scene& scene() const { return scene_; }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr double kPiece = 0.04; // seconds; longer pieces make the page stutter

    static double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

    void rehearse(int part) {
        constexpr int kTimes = 6;
        for (int i = 0; i < kTimes; ++i) trainer_.rehearse(Trainer::Part(part));
        ++running_;
        device_.readBufferAsync(trainer_.pairCount(), 0, 4, [this, part, start = Clock::now()](std::span<const std::byte>) {
            --running_;
            partSeconds_.push_back(seconds(start) / kTimes);
            if (part < int(Trainer::Part::Update) && !stopped_) rehearse(part + 1);
        });
    }

    void begin() {
        int done = 0;
        while (done < pieceSize_ && trainer_.steps() < goal_ && trainer_.step()) ++done;
        if (done == 0) return;
        ++running_;
        // Reading a number back tells when the GPU is through.
        device_.readBufferAsync(trainer_.pairCount(), 0, 4, [this, done, start = Clock::now()](std::span<const std::byte>) {
            // A piece waits for the one before it, which is not its own time.
            const double took = std::max(seconds(std::max(start, ended_)), 1e-3) / done;
            ended_ = Clock::now();
            --running_;
            if (++pieces_ > 2) pieceSize_ = std::clamp(int(kPiece / took), 1, std::min(2 * pieceSize_, 50));
        });
    }

    plr::rhi::Device& device_;
    Scene scene_; // before the trainer, which refers to it
    int goal_;
    Trainer trainer_;
    std::optional<Cloud> cloud_;
    std::vector<double> partSeconds_;
    int running_ = 0, pieceSize_ = 1, pieces_ = 0;
    bool reading_ = false, lastShown_ = false, stopped_ = false;
    Clock::time_point began_ = Clock::now(), shown_ = began_, ended_ = began_;
};

} // namespace splat
