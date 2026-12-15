#pragma once
// HDR reflection environment + copy of the opaque scene for refraction.
#include "render.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace playback {

// Reads a Radiance .hdr (equirectangular) into linear RGB floats.
inline std::vector<float> loadHdr(const fs::path &path, int &w, int &h) {
    std::ifstream f(path, std::ios::binary);
    std::string line;
    while (std::getline(f, line) && !line.empty()) {}
    if (!std::getline(f, line) || std::sscanf(line.c_str(), "-Y %d +X %d", &h, &w) != 2 ||
        w < 8 || w > 32767 || h < 1 || h > 16384)
        throw std::runtime_error("Unsupported HDR file: " + path.string());
    std::vector<float> rgb(size_t(w) * h * 3);
    std::vector<unsigned char> row(size_t(w) * 4);
    auto get = [&] {
        const int c = f.get();
        if (c < 0) throw std::runtime_error("Truncated HDR file");
        return static_cast<unsigned char>(c);
    };
    for (int y = 0; y < h; ++y) {
        if (get() != 2 || get() != 2 || ((get() << 8) | get()) != w)
            throw std::runtime_error("HDR must use the standard run-length encoding");
        for (int c = 0; c < 4; ++c)
            for (int x = 0; x < w;) {
                int n = get();
                const bool run = n > 128;
                if (run) n -= 128;
                if (!n || x + n > w) throw std::runtime_error("Corrupt HDR file");
                const unsigned char value = run ? get() : 0;
                while (n--) row[size_t(x++) * 4 + c] = run ? value : get();
            }
        for (int x = 0; x < w; ++x) {
            const float s = row[x * 4 + 3] ? std::ldexp(1.f, row[x * 4 + 3] - 136) : 0.f;
            for (int c = 0; c < 3; ++c) rgb[(size_t(y) * w + x) * 3 + c] = row[x * 4 + c] * s;
        }
    }
    return rgb;
}

// Built-in studio: grey sky, dark horizon band, a few bright softboxes.
inline std::vector<float> studioHdr(int w, int h) {
    std::vector<float> rgb(size_t(w) * h * 3);
    const float pi = 3.14159265f;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float u = (x + .5f) / w, elev = (.5f - (y + .5f) / h) * pi;
            const float up = std::sin(elev);
            auto step = [](float a, float b, float t) {
                t = std::clamp((t - a) / (b - a), 0.f, 1.f);
                return t * t * (3 - 2 * t);
            };
            float v = .22f + .5f * step(-.3f, .1f, up) - .42f * step(.12f, .3f, up)
                    + .55f * step(.35f, .8f, up);
            // softboxes: {azimuth 0..1, elevation, half width, half height, power}
            const float box[][5] = {{.10f, .75f, .07f, .20f, 5.f}, {.42f, .45f, .025f, .30f, 3.f},
                                    {.68f, .95f, .12f, .14f, 4.f}, {.88f, .35f, .05f, .10f, 2.f}};
            for (const auto &b : box) {
                float du = std::abs(u - b[0]);
                du = std::min(du, 1 - du);
                v += b[4] * (1 - step(b[2] * .6f, b[2], du)) * (1 - step(b[3] * .6f, b[3], std::abs(elev - b[1])));
            }
            float *p = &rgb[(size_t(y) * w + x) * 3];
            p[0] = v * .94f; p[1] = v; p[2] = v * 1.05f;
        }
    return rgb;
}

struct WaterTextures {
    GLuint env, color, depth;
    int width = 0, height = 0;

    static GLuint make(GLenum unit, GLint filter, GLint wrapS) {
        GLuint id;
        glGenTextures(1, &id);
        glActiveTexture(unit);
        glBindTexture(GL_TEXTURE_2D, id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrapS);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return id;
    }
    // An empty path selects the built-in studio.
    explicit WaterTextures(const fs::path &hdr) {
        int w = 1024, h = 512;
        const auto pixels = hdr.empty() ? studioHdr(w, h) : loadHdr(hdr, w, h);
        env = make(GL_TEXTURE0, GL_LINEAR, GL_REPEAT);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB16F, w, h, 0, GL_RGB, GL_FLOAT, pixels.data());
        color = make(GL_TEXTURE1, GL_LINEAR, GL_CLAMP_TO_EDGE);
        depth = make(GL_TEXTURE2, GL_NEAREST, GL_CLAMP_TO_EDGE);
    }
    ~WaterTextures() {
        const GLuint ids[] = {env, color, depth};
        glDeleteTextures(3, ids);
    }
    // Call after drawing the opaque scene and before the water.
    void capture(int w, int h) {
        const bool resized = w != width || h != height;
        width = w;
        height = h;
        glActiveTexture(GL_TEXTURE1);
        if (resized) glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, 0, 0, w, h, 0);
        else glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
        glActiveTexture(GL_TEXTURE2);
        if (resized) glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 0, 0, w, h, 0);
        else glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
    }
};
} // namespace playback