#pragma once
#include "playback.h"
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace playback {
namespace fs = std::filesystem;

// Scan only the small header and draw ranges at startup.
struct Frame {
    fs::path path;
    Header h;
    std::vector<GLsizei> counts;
    std::vector<const void *> offsets;
    std::vector<GLint> bases;

    explicit Frame(const fs::path &p) : path(p) {
        std::ifstream f(p, std::ios::binary);
        if (!f.read(reinterpret_cast<char *>(&h), sizeof(h)) || !h.valid(fs::file_size(p)))
            throw std::runtime_error("Invalid or truncated playback file: " + p.string());
        size_t first = 0;
        for (u32 i = 0; i < h.batches; ++i) {
            Batch b;
            f.read(reinterpret_cast<char *>(&b), sizeof(b));
            if (!f || !b.count || b.count % 3 || b.base >= h.vertices || first + b.count > h.indices)
                throw std::runtime_error("invalid range in " + p.string());
            counts.push_back(b.count);
            offsets.push_back(reinterpret_cast<const void *>(h.vertexBytes() + first * (h.wide ? 4 : 2)));
            bases.push_back(b.base);
            first += b.count;
        }
        if (first != h.indices) throw std::runtime_error("Invalid index count in " + p.string());
    }

    // A worker reads one frame in exactly the layout expected by the GPU.
    std::vector<char> read() const {
        std::vector<char> data(h.bytes());
        std::ifstream file(path, std::ios::binary);
        file.seekg(h.offset());
        if (!file.read(data.data(), data.size()))
            throw std::runtime_error("Cannot read " + path.string());
        return data;
    }
};

inline GLuint shader(GLenum type, const char *source) {
    GLuint id = glCreateShader(type);
    glShaderSource(id, 1, &source, nullptr);
    glCompileShader(id);
    GLint ok;
    glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char msg[1024];
        glGetShaderInfoLog(id, sizeof(msg), nullptr, msg);
        throw std::runtime_error(msg);
    }
    return id;
}

struct Program {
    GLuint id = glCreateProgram();
    GLint low, extent, surface, mvp, eye, invMvp, depthScale;
    Program() {
        auto vs = shader(GL_VERTEX_SHADER, R"(
#version 330 core
layout(location=0) in vec3 p;
layout(location=1) in vec2 oct;
uniform mat4 mvp;
uniform vec3 low, extent;
out vec3 world, normal;
void main() {
    world = low + p * extent;
    gl_Position = mvp * vec4(world, 1.);
    vec3 n = vec3(oct, 1. - abs(oct.x) - abs(oct.y));
    n.xy -= clamp(-n.z, 0., 1.) * mix(vec2(-1.), vec2(1.), greaterThanEqual(n.xy, vec2(0.)));
    normal = normalize(n);
})");
        auto fs = shader(GL_FRAGMENT_SHADER, R"(
#version 330 core
in vec3 world, normal;
uniform vec3 eye;
uniform bool surface;
uniform mat4 mvp, invMvp;
uniform sampler2D envMap, sceneColor, sceneDepth;
uniform float depthScale; // length over which water tints noticeably
out vec4 color;

const float exposure = 1.0;                    // brightness of reflections
const float ior = 1.333;
const vec3 absorb = vec3(.55, .36, .30);       // per depthScale, red fades first
const vec3 body = vec3(.29, .34, .37);         // colour of very deep water

vec3 environment(vec3 d) {
    vec2 uv = vec2(atan(d.z, d.x) / 6.2831853 + .5, acos(clamp(d.y, -1., 1.)) / 3.1415927);
    return vec3(1.) - exp(-exposure * texture(envMap, uv).rgb);
}
// World position of the opaque scene seen at screen position uv.
vec3 behind(vec2 uv, float z) {
    vec4 p = invMvp * vec4(vec3(uv, z) * 2. - 1., 1.);
    return p.xyz / p.w;
}
void main() {
    vec3 v = normalize(eye - world);
    vec3 n = normalize(normal);
    if (dot(n, v) < 0.) n = -n;
    if (!surface) {
        vec3 sun = normalize(vec3(-.5, .8, -.25));
        vec3 face = normalize(cross(dFdx(world), dFdy(world)));
        float light = max(dot(face, sun), 0.);
        color = vec4(vec3(.84, .87, .90) * (.62 + .38 * light), 1.);
        return;
    }
    vec2 uv = gl_FragCoord.xy / vec2(textureSize(sceneColor, 0));
    float z = texture(sceneDepth, uv).r;
    // Water thickness along the view ray; empty background counts as deep.
    float thick = z < 1. ? length(behind(uv, z) - world) : 2. * depthScale;

    // Refraction: follow the bent ray and look up the scene where it ends.
    vec3 t = refract(-v, n, 1. / ior);
    vec4 q = mvp * vec4(world + t * min(thick, 1.5 * depthScale), 1.);
    vec2 bent = q.w > 0. ? q.xy / q.w * .5 + .5 : uv;
    // never pick up something that is in front of the water
    if (texture(sceneDepth, bent).r < gl_FragCoord.z) bent = uv;
    vec3 through = texture(sceneColor, bent).rgb;

    vec3 keep = exp(-absorb * min(thick / depthScale, 4.));
    vec3 transmitted = mix(body, through, keep);

    vec3 r = reflect(-v, n);
    r.y = abs(r.y); // rays that dip below the surface would see the sky again
    float fresnel = .02 + .98 * pow(1. - clamp(dot(v, n), 0., 1.), 5.);
    // boost over physical Fresnel so ripples stay readable from above
    float refl = clamp(.12 + .88 * fresnel, 0., 1.);
    color = vec4(mix(transmitted, environment(r), refl), 1.);
})");
        glAttachShader(id, vs);
        glAttachShader(id, fs);
        glLinkProgram(id);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok;
        glGetProgramiv(id, GL_LINK_STATUS, &ok);
        if (!ok) throw std::runtime_error("shader link failed");
        low = glGetUniformLocation(id, "low");
        extent = glGetUniformLocation(id, "extent");
        surface = glGetUniformLocation(id, "surface");
        mvp = glGetUniformLocation(id, "mvp");
        eye = glGetUniformLocation(id, "eye");
        invMvp = glGetUniformLocation(id, "invMvp");
        depthScale = glGetUniformLocation(id, "depthScale");
        glUseProgram(id);
        glUniform1i(glGetUniformLocation(id, "envMap"), 0);
        glUniform1i(glGetUniformLocation(id, "sceneColor"), 1);
        glUniform1i(glGetUniformLocation(id, "sceneDepth"), 2);
    }
    ~Program() { glDeleteProgram(id); }
};

struct Buffer {
    GLuint vao, data;
    const Frame *frame = nullptr;
    Buffer(size_t capacity) {
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &data);
        glBindBuffer(GL_ARRAY_BUFFER, data);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, data);
        glBufferData(GL_ARRAY_BUFFER, capacity, nullptr, GL_STREAM_DRAW);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
    }
    ~Buffer() {
        glDeleteBuffers(1, &data);
        glDeleteVertexArrays(1, &vao);
    }
    void upload(const Frame &source, const std::vector<char> &bytes) {
        frame = &source;
        const auto &h = frame->h;
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, data);
        // On this driver a mapped streaming buffer is substantially faster than
        // glBufferSubData. Keep synchronization enabled when reusing a slot.
        void *dst = glMapBufferRange(GL_ARRAY_BUFFER, 0, h.bytes(), GL_MAP_WRITE_BIT);
        if (!dst) throw std::runtime_error("could not map streaming buffer");
        std::memcpy(dst, bytes.data(), h.bytes());
        if (!glUnmapBuffer(GL_ARRAY_BUFFER)) throw std::runtime_error("upload failed");
        // The GPU converts packed coordinates and normals to normalized floats.
        const GLsizei stride = h.wide ? sizeof(WideVertex) : sizeof(Vertex);
        const auto normal = h.wide ? offsetof(WideVertex, nx) : offsetof(Vertex, nx);
        glVertexAttribPointer(0, 3, h.wide ? GL_FLOAT : GL_UNSIGNED_SHORT, GL_TRUE, stride, nullptr);
        glVertexAttribPointer(1, 2, GL_BYTE, GL_TRUE, stride, reinterpret_cast<void *>(normal));
    }
    void draw(const Program &s, bool water) {
        const auto &h = frame->h;
        glBindVertexArray(vao);
        glUniform1i(s.surface, water);
        glUniform3fv(s.low, 1, value_ptr(h.wide ? vec3(0) : h.lo));
        glUniform3fv(s.extent, 1, value_ptr(h.wide ? vec3(1) : h.extent));
        glMultiDrawElementsBaseVertex(GL_TRIANGLES, frame->counts.data(),
                                      h.wide ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT,
                                      frame->offsets.data(), h.batches, frame->bases.data());
    }
};
} // namespace playback