#pragma once

#include <glm/glm.hpp>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splat {

/// Coefficients per colour channel for view-dependent colour of a degree, without the constant one.
constexpr int shCoefficients(int degree) { return degree * (degree + 2); }
constexpr float kC0 = 0.28209479177387814f; // the constant spherical harmonic

/// Gaussians as numbers to calculate with. Right-handed, y up (what SPZ calls RUB).
struct Cloud {
    int shDegree = 0;
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> logScales; // natural logarithm of the standard deviation along each axis
    std::vector<glm::vec4> rotations; // unit quaternions, x y z w
    std::vector<float> opacities;     // 0 to 1
    std::vector<glm::vec3> colors;    // constant harmonic: shown is 0.5 + kC0 * color
    std::vector<glm::vec3> sh;        // shCoefficients(shDegree) for each Gaussian

    size_t size() const { return positions.size(); }
};

/// Gaussians the way an SPZ file stores them, which is also how the GPU reads them: 20 bytes each and one
/// more for every coefficient of the view-dependent colour.
/// https://github.com/nianticlabs/spz, version 3 (gzip), which every SPZ reader knows.
struct Packed {
    int shDegree = 0;
    int fractionalBits = 12;
    /// Bits 0 to 23 of x, y, z: position in fixed point; 24 to 31: scale. w: rotation.
    std::vector<glm::uvec4> geometry;
    std::vector<uint32_t> colors; // r, g, b, opacity from the lowest byte up
    std::vector<uint8_t> sh;      // by Gaussian, coefficient, channel

    size_t size() const { return geometry.size(); }
    int shBytes() const { return 3 * shCoefficients(shDegree); }

    glm::vec3 position(size_t i) const {
        const glm::uvec4& g = geometry[i];
        const auto fixed = [](uint32_t v) { return float(int32_t(v << 8) >> 8); };
        return glm::vec3(fixed(g.x), fixed(g.y), fixed(g.z)) / float(1 << fractionalBits);
    }
    glm::vec3 logScale(size_t i) const {
        const glm::uvec4& g = geometry[i];
        return glm::vec3(g.x >> 24, g.y >> 24, g.z >> 24) / 16.f - 10.f;
    }
    glm::vec4 rotation(size_t i) const {
        uint32_t bits = geometry[i].w;
        const int largest = int(bits >> 30);
        glm::vec4 q(0);
        float squares = 0;
        for (int k = 3; k >= 0; --k) {
            if (k == largest) continue;
            q[k] = float(bits & 511u) * float(M_SQRT1_2) / 511.f * ((bits & 512u) ? -1.f : 1.f);
            squares += q[k] * q[k];
            bits >>= 10;
        }
        q[largest] = std::sqrt(std::max(0.f, 1.f - squares));
        return q;
    }
    glm::vec4 color(size_t i) const { // as shown, without the view-dependent part
        const uint32_t c = colors[i];
        const glm::vec3 stored = glm::vec3(c & 255, (c >> 8) & 255, (c >> 16) & 255) / 255.f;
        return glm::vec4((stored - 0.5f) / 0.15f * kC0 + 0.5f, float(c >> 24) / 255.f);
    }
};

namespace detail {

inline uint32_t toByte(float v) { return uint32_t(std::clamp(std::round(v), 0.f, 255.f)); }

inline uint32_t packRotation(glm::vec4 q) {
    q = glm::length(q) > 1e-12f ? glm::normalize(q) : glm::vec4(0, 0, 0, 1);
    int largest = 0;
    for (int k = 1; k < 4; ++k)
        if (std::abs(q[k]) > std::abs(q[largest])) largest = k;
    const bool flip = q[largest] < 0; // q and -q are the same rotation; the largest is stored without sign
    uint32_t bits = uint32_t(largest);
    for (int k = 0; k < 4; ++k) {
        if (k == largest) continue;
        const uint32_t magnitude = std::min(uint32_t(511.f * std::abs(q[k]) / float(M_SQRT1_2) + 0.5f), 511u);
        bits = (bits << 10) | (uint32_t((q[k] < 0) != flip) << 9) | magnitude;
    }
    return bits;
}

/// Spherical harmonics need few steps; fewer different bytes compress better.
inline uint8_t packHarmonic(float v, int bits) {
    const int step = 1 << (8 - bits);
    const int value = int(std::round(v * 128.f)) + 128;
    return uint8_t(std::clamp((value + step / 2) / step * step, 0, 255));
}

inline std::vector<uint8_t> gunzip(const std::vector<uint8_t>& in) {
    z_stream z{};
    if (inflateInit2(&z, 16 + MAX_WBITS) != Z_OK) throw std::runtime_error("SPZ: zlib failed");
    std::vector<uint8_t> out;
    std::vector<uint8_t> chunk(1 << 18);
    z.next_in = const_cast<Bytef*>(in.data());
    z.avail_in = uInt(in.size());
    int status = Z_OK;
    while (status == Z_OK) {
        z.next_out = chunk.data();
        z.avail_out = uInt(chunk.size());
        status = inflate(&z, Z_NO_FLUSH);
        out.insert(out.end(), chunk.begin(), chunk.end() - z.avail_out);
    }
    inflateEnd(&z);
    if (status != Z_STREAM_END) throw std::runtime_error("SPZ: the file is damaged or incomplete");
    return out;
}

inline std::vector<uint8_t> gzip(const std::vector<uint8_t>& in) {
    z_stream z{};
    if (deflateInit2(&z, Z_BEST_COMPRESSION, Z_DEFLATED, 16 + MAX_WBITS, 9, Z_DEFAULT_STRATEGY) != Z_OK)
        throw std::runtime_error("SPZ: zlib failed");
    std::vector<uint8_t> out(deflateBound(&z, uLong(in.size())) + 32);
    z.next_in = const_cast<Bytef*>(in.data());
    z.avail_in = uInt(in.size());
    z.next_out = out.data();
    z.avail_out = uInt(out.size());
    const int status = deflate(&z, Z_FINISH);
    out.resize(z.total_out);
    deflateEnd(&z);
    if (status != Z_STREAM_END) throw std::runtime_error("SPZ: zlib failed");
    return out;
}

constexpr uint32_t kMagic = 0x5053474e; // "NGSP"
struct Header {
    uint32_t magic = kMagic, version = 3, count = 0;
    uint8_t shDegree = 0, fractionalBits = 12, flags = 0, reserved = 0;
};
static_assert(sizeof(Header) == 16);

} // namespace detail

/// Rounds to what a file can hold.
inline Packed pack(const Cloud& cloud) {
    Packed p;
    p.shDegree = cloud.shDegree;
    // As fine as the largest coordinate leaves room for in 24 bits with sign.
    float largest = 0;
    for (const glm::vec3& v : cloud.positions)
        for (int k = 0; k < 3; ++k) largest = std::max(largest, std::abs(v[k]));
    p.fractionalBits = 16;
    while (p.fractionalBits > 0 && largest * float(1 << p.fractionalBits) > 8388607.f) --p.fractionalBits;

    const int coefficients = shCoefficients(cloud.shDegree);
    p.geometry.resize(cloud.size());
    p.colors.resize(cloud.size());
    p.sh.resize(cloud.size() * size_t(3 * coefficients));
    for (size_t i = 0; i < cloud.size(); ++i) {
        glm::uvec4& g = p.geometry[i];
        for (int k = 0; k < 3; ++k) {
            const float fixed = std::round(cloud.positions[i][k] * float(1 << p.fractionalBits));
            g[k] = (uint32_t(int32_t(std::clamp(fixed, -8388608.f, 8388607.f))) & 0xffffffu) |
                   (detail::toByte((cloud.logScales[i][k] + 10.f) * 16.f) << 24);
        }
        g.w = detail::packRotation(cloud.rotations[i]);
        const glm::vec3 c = (cloud.colors[i] * 0.15f + 0.5f) * 255.f;
        p.colors[i] = detail::toByte(c.x) | (detail::toByte(c.y) << 8) | (detail::toByte(c.z) << 16) |
                      (detail::toByte(cloud.opacities[i] * 255.f) << 24);
        for (int s = 0; s < coefficients; ++s)
            for (int k = 0; k < 3; ++k)
                p.sh[(i * coefficients + s) * 3 + k] =
                    detail::packHarmonic(cloud.sh[i * coefficients + s][k], s < 3 ? 5 : 4);
    }
    return p;
}

/// Leaves out what is too faint to notice, and puts neighbours in space next to each other, which compresses better.
/// On the bonsai photos the limit costs less than 0.01 dB and saves a third of the Gaussians.
inline Packed tidy(const Packed& p, float faintest = 0.05f) {
    std::vector<std::pair<uint64_t, uint32_t>> order;
    for (size_t i = 0; i < p.size(); ++i) {
        if (float(p.colors[i] >> 24) < faintest * 255) continue;
        uint64_t place = 0; // the bits of x, y and z in turn (Morton order)
        for (int k = 0; k < 3; ++k) {
            const uint32_t v = (p.geometry[i][k] + 0x800000u) & 0xffffffu; // from the smallest, not from 0
            for (int bit = 4; bit < 24; ++bit) place |= uint64_t((v >> bit) & 1u) << (3 * (bit - 4) + k);
        }
        order.push_back({place, uint32_t(i)});
    }
    std::sort(order.begin(), order.end());
    Packed result;
    result.shDegree = p.shDegree;
    result.fractionalBits = p.fractionalBits;
    const auto bytes = std::ptrdiff_t(p.shBytes());
    for (const auto& [place, i] : order) {
        result.geometry.push_back(p.geometry[i]);
        result.colors.push_back(p.colors[i]);
        result.sh.insert(result.sh.end(), p.sh.begin() + i * bytes, p.sh.begin() + (i + 1) * bytes);
    }
    return result;
}

inline Cloud unpack(const Packed& p) {
    Cloud cloud;
    cloud.shDegree = p.shDegree;
    for (size_t i = 0; i < p.size(); ++i) {
        const glm::vec4 color = p.color(i);
        cloud.positions.push_back(p.position(i));
        cloud.logScales.push_back(p.logScale(i));
        cloud.rotations.push_back(p.rotation(i));
        cloud.opacities.push_back(color.w);
        cloud.colors.push_back((glm::vec3(color) - 0.5f) / kC0);
    }
    for (size_t k = 0; k + 2 < p.sh.size(); k += 3)
        cloud.sh.push_back((glm::vec3(p.sh[k], p.sh[k + 1], p.sh[k + 2]) - 128.f) / 128.f);
    return cloud;
}

/// The bytes of an .spz file.
inline std::vector<uint8_t> writeSpz(const Packed& p) {
    detail::Header header;
    header.count = uint32_t(p.size());
    header.shDegree = uint8_t(p.shDegree);
    header.fractionalBits = uint8_t(p.fractionalBits);
    std::vector<uint8_t> bytes(sizeof(header));
    std::memcpy(bytes.data(), &header, sizeof(header));
    bytes.reserve(bytes.size() + p.size() * size_t(20 + p.shBytes()));
    // One kind of value after the other: neighbours are alike then, which compresses better.
    for (const glm::uvec4& g : p.geometry)
        for (int k = 0; k < 3; ++k)
            for (int b = 0; b < 3; ++b) bytes.push_back(uint8_t(g[k] >> (8 * b)));
    for (const uint32_t c : p.colors) bytes.push_back(uint8_t(c >> 24));
    for (const uint32_t c : p.colors)
        for (int k = 0; k < 3; ++k) bytes.push_back(uint8_t(c >> (8 * k)));
    for (const glm::uvec4& g : p.geometry)
        for (int k = 0; k < 3; ++k) bytes.push_back(uint8_t(g[k] >> 24));
    for (const glm::uvec4& g : p.geometry)
        for (int b = 0; b < 4; ++b) bytes.push_back(uint8_t(g.w >> (8 * b)));
    bytes.insert(bytes.end(), p.sh.begin(), p.sh.end());
    return detail::gzip(bytes);
}

/// Reads versions 2 and 3. Throws std::runtime_error with a reason for people.
inline Packed readSpz(const std::vector<uint8_t>& file) {
    if (file.size() >= 4 && std::memcmp(file.data(), "NGSP", 4) == 0)
        throw std::runtime_error("SPZ version 4 files are not supported yet, only versions 2 and 3");
    if (file.size() < 18 || file[0] != 0x1f || file[1] != 0x8b) throw std::runtime_error("This is not an SPZ file");
    const std::vector<uint8_t> bytes = detail::gunzip(file);
    detail::Header header;
    if (bytes.size() < sizeof(header)) throw std::runtime_error("This is not an SPZ file");
    std::memcpy(&header, bytes.data(), sizeof(header));
    if (header.magic != detail::kMagic) throw std::runtime_error("This is not an SPZ file");
    if (header.version < 2 || header.version > 3)
        throw std::runtime_error("SPZ version " + std::to_string(header.version) + " is not supported");
    if (header.shDegree > 3 || header.fractionalBits > 23) throw std::runtime_error("SPZ: the file is damaged");

    Packed p;
    p.shDegree = header.shDegree;
    p.fractionalBits = header.fractionalBits;
    const size_t n = header.count, rotationBytes = header.version == 3 ? 4 : 3;
    if (bytes.size() != sizeof(header) + n * (16 + rotationBytes + size_t(p.shBytes())))
        throw std::runtime_error("SPZ: the file is damaged or incomplete");
    const uint8_t* positions = bytes.data() + sizeof(header);
    const uint8_t* opacities = positions + 9 * n;
    const uint8_t* colors = opacities + n;
    const uint8_t* scales = colors + 3 * n;
    const uint8_t* rotations = scales + 3 * n;
    const uint8_t* sh = rotations + rotationBytes * n;
    p.geometry.resize(n);
    p.colors.resize(n);
    for (size_t i = 0; i < n; ++i) {
        glm::uvec4& g = p.geometry[i];
        for (int k = 0; k < 3; ++k) {
            const uint8_t* v = positions + 9 * i + 3 * k;
            g[k] = v[0] | uint32_t(v[1]) << 8 | uint32_t(v[2]) << 16 | uint32_t(scales[3 * i + k]) << 24;
        }
        const uint8_t* r = rotations + rotationBytes * i;
        if (header.version == 3) {
            g.w = r[0] | uint32_t(r[1]) << 8 | uint32_t(r[2]) << 16 | uint32_t(r[3]) << 24;
        } else {
            const glm::vec3 q = glm::vec3(r[0], r[1], r[2]) / 127.5f - 1.f;
            g.w = detail::packRotation(glm::vec4(q, std::sqrt(std::max(0.f, 1.f - glm::dot(q, q)))));
        }
        p.colors[i] = colors[3 * i] | uint32_t(colors[3 * i + 1]) << 8 | uint32_t(colors[3 * i + 2]) << 16 |
                      uint32_t(opacities[i]) << 24;
    }
    p.sh.assign(sh, sh + n * size_t(p.shBytes()));
    return p;
}

inline std::vector<uint8_t> readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

} // namespace splat
