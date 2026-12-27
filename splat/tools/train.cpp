// Trains Gaussians from the command line: photos and a COLMAP folder in, an SPZ file out.
//   splat_train <folder> [--images images] [--out splat.spz] [--steps 7000] [--gaussians 200000] [--degree 2] [--hold 8]
//   splat_train <folder> --evaluate splat.spz --hold 8     measures a splat made from the same folder
// <folder> holds sparse/0 and the photos. With --hold n every n-th photo is kept back and used to measure the quality.
#include "HiddenWindow.h"
#include "Trainer.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <chrono>
#include <cstdio>
#include <map>
#include <sstream>

using namespace splat;

namespace {

double psnr(const Photo& photo, std::span<const glm::vec4> picture) {
    double sum = 0;
    for (size_t i = 0; i < photo.pixels.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            const double d = double((photo.pixels[i] >> (8 * k)) & 255u) / 255 - double(picture[i][k]);
            sum += d * d;
        }
    return -10 * std::log10(sum / double(3 * photo.pixels.size()));
}

double average(plr::rhi::Device& device, Trainer& trainer, const std::vector<Photo>& photos) {
    double sum = 0;
    for (const Photo& p : photos) {
        trainer.draw(p, [&](std::span<const glm::vec4> picture) { sum += psnr(p, picture); });
        device.poll();
    }
    return sum / double(photos.size());
}

int train(int argc, char** argv) {
    std::map<std::string, std::string> options{{"images", "images"}, {"out", "splat.spz"}, {"hold", "0"}, {"report", "500"}};
    std::string folder;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.starts_with("--") && i + 1 < argc) options[a.substr(2)] = argv[++i];
        else folder = a;
    }
    if (folder.empty()) {
        std::printf("usage: splat_train <folder> [--images images] [--out splat.spz] [--steps 7000] [--gaussians 200000] "
                    "[--degree 2] [--hold 8]\n");
        return 2;
    }
    Training training;
    if (options.contains("steps")) training.steps = std::stoi(options["steps"]);
    if (options.contains("gaussians")) training.gaussians = uint32_t(std::stoul(options["gaussians"]));
    if (options.contains("degree")) training.shDegree = std::clamp(std::stoi(options["degree"]), 0, 3);
    if (options.contains("half")) training.half = std::clamp(std::stof(options["half"]), 0.f, 1.f);
    const int hold = std::stoi(options["hold"]), report = std::max(1, std::stoi(options["report"]));

    std::vector<Colmap::Lens> lenses;
    Scene all = Colmap::read(std::filesystem::path(folder) / "sparse/0", lenses);
    std::vector<size_t> byName(all.photos.size());
    std::iota(byName.begin(), byName.end(), size_t(0));
    std::sort(byName.begin(), byName.end(), [&](size_t a, size_t b) { return all.photos[a].name < all.photos[b].name; });
    for (size_t i = 0; i < all.photos.size(); ++i) {
        const std::string path = (std::filesystem::path(folder) / options["images"] / all.photos[i].name).string();
        int w, h, channels;
        stbi_uc* bytes = stbi_load(path.c_str(), &w, &h, &channels, 4);
        if (!bytes) throw std::runtime_error("Cannot read " + path);
        std::vector<uint32_t> pixels(size_t(w) * size_t(h));
        std::memcpy(pixels.data(), bytes, pixels.size() * 4);
        stbi_image_free(bytes);
        Colmap::setPicture(all.photos[i], lenses[i], {w, h}, pixels);
    }
    settle(all);
    Scene scene;
    std::vector<Photo> held;
    for (size_t k = 0; k < byName.size(); ++k)
        (hold > 0 && k % size_t(hold) == 0 ? held : scene.photos).push_back(std::move(all.photos[byName[k]]));
    scene.points = std::move(all.points);
    scene.colors = std::move(all.colors);
    std::printf("%zu photos to train on, %zu held back, %zu points\n", scene.photos.size(), held.size(), scene.points.size());

    HiddenWindow window;
    plr::rhi::Device& device = window.device();
    Trainer trainer(device, SPLAT_SHADERS, scene, training);
    if (options.contains("evaluate")) { // files, separated by commas, against the photos held back
        std::stringstream files(options["evaluate"]);
        for (std::string file; std::getline(files, file, ',');) {
            const std::vector<uint8_t> bytes = readFile(file);
            const Cloud cloud = unpack(readSpz(bytes));
            trainer.write(cloud);
            std::printf("%s: %zu gaussians, %.2f MB, %.2f dB\n", file.c_str(), cloud.size(), double(bytes.size()) / 1e6,
                        average(device, trainer, held));
        }
        return 0;
    }
    const auto begin = std::chrono::steady_clock::now();
    while (!trainer.finished()) {
        trainer.step();
        device.poll();
        if (trainer.steps() % report != 0 && !trainer.finished()) continue;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        uint32_t pairs = 0;
        std::printf("step %d, %.0f s, %u gaussians", trainer.steps(), seconds, trainer.count());
        if (!held.empty()) std::printf(", %.2f dB", average(device, trainer, held));
        device.readBufferAsync(trainer.pairCount(), 0, 4, [&](std::span<const std::byte> b) { std::memcpy(&pairs, b.data(), 4); });
        device.poll();
        std::printf(", %u pairs\n", pairs);
        std::fflush(stdout);
    }
    trainer.read([&](Cloud cloud) {
        const std::vector<uint8_t> file = writeSpz(tidy(pack(cloud)));
        std::ofstream(options["out"], std::ios::binary).write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
        std::printf("%s: %zu gaussians, %.1f MB\n", options["out"].c_str(), readSpz(file).size(), double(file.size()) / 1e6);
    });
    device.poll();
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return train(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
