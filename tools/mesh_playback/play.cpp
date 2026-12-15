// Playback of indexed surfaces. Only the frame payload changes during animation.
#include "water.h"
#include <algorithm>
#include <chrono>
#include <deque>
#include <future>
#include <iostream>
#include <map>
#include <optional>
 
using namespace playback;
using namespace glm;
using Clock = std::chrono::steady_clock;
 
struct Camera {
    vec3 center;
    float distance, yaw, pitch;
    vec3 dir() const {
        return {cos(pitch)*sin(yaw), sin(pitch), cos(pitch)*cos(yaw)};
    }
    void apply(const Program &s, int w, int h, float span) const {
        vec3 eye = center + dir()*distance;
        auto view = lookAt(eye, center, vec3(0,1,0));
        auto proj = perspective(radians(45.f), float(w)/h, distance*.001f, distance + span*4);
        glUseProgram(s.id);
        glUniform3fv(s.eye, 1, value_ptr(eye));
        const mat4 mvp = proj * view;
        glUniformMatrix4fv(s.mvp, 1, GL_FALSE, value_ptr(mvp));
        glUniformMatrix4fv(s.invMvp, 1, GL_FALSE, value_ptr(inverse(mvp)));
        glUniform1f(s.depthScale, span * .02f);
    }
};
 
struct Controls {
    int index = 0, count;
    bool playing = false, scene = true, redraw = true, xray = false;
    Camera camera, initial;
    double x = 0, y = 0;
    explicit Controls(GLFWwindow *window, int n, Camera view) : count(n), camera(view), initial(view) {
        glfwSetWindowUserPointer(window, this);
        glfwSetKeyCallback(window, [](GLFWwindow *w, int key, int, int action, int) {
            if (action == GLFW_RELEASE) return;
            auto &s = *static_cast<Controls *>(glfwGetWindowUserPointer(w));
            s.redraw = true;
            if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, GLFW_TRUE);
            if (key == GLFW_KEY_SPACE && action == GLFW_PRESS) s.playing = !s.playing;
            if (key == GLFW_KEY_C && action == GLFW_PRESS) s.scene = !s.scene;
            if (key == GLFW_KEY_X && action == GLFW_PRESS) s.xray = !s.xray;
            if (key == GLFW_KEY_R) s.camera = s.initial;
            if (key == GLFW_KEY_LEFT) s.index = (s.index + s.count - 1) % s.count;
            if (key == GLFW_KEY_RIGHT) s.index = (s.index + 1) % s.count;
            if (key == GLFW_KEY_HOME) s.index = 0;
            if (key == GLFW_KEY_END) s.index = s.count - 1;
        });
        glfwSetScrollCallback(window, [](GLFWwindow *w, double, double dy) {
            auto &s = *static_cast<Controls *>(glfwGetWindowUserPointer(w));
            s.camera.distance = clamp(s.camera.distance * exp(-.12f*float(dy)), .02f, 10000.f);
            s.redraw = true;
        });
        glfwSetCursorPosCallback(window, [](GLFWwindow *w, double x, double y) {
            auto &s = *static_cast<Controls *>(glfwGetWindowUserPointer(w));
            auto &c = s.camera;
            float dx = x - s.x, dy = y - s.y;
            s.x = x;
            s.y = y;
            if (glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT)) {
                c.yaw -= .005f * dx;
                c.pitch = clamp(c.pitch + .005f * dy, -1.55f, 1.55f);
            } else if (glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT)) {
                vec3 right(cos(c.yaw), 0, -sin(c.yaw));
                c.center += .001f * c.distance * (dy * cross(c.dir(), right) - dx * right);
            } else return;
            s.redraw = true;
        });
        glfwSetWindowRefreshCallback(window, [](GLFWwindow *w) {
            static_cast<Controls *>(glfwGetWindowUserPointer(w))->redraw = true;
        });
    }
};
 
// Filenames carry simulation frame numbers. A series may start after zero.
std::vector<Frame> loadSeries(const fs::path &folder) {
    std::map<int, fs::path> sorted;
    const std::string prefix = "ParticleData_Fluid_";
    for (const auto &entry : fs::directory_iterator(folder)) {
        const std::string name = entry.path().stem().string();
        if (entry.path().extension() != ".swm" || !name.starts_with(prefix)) continue;
        const auto number = name.substr(prefix.size());
        if (number.empty() || number.find_first_not_of("0123456789") != std::string::npos ||
            !sorted.emplace(std::stoi(number), entry.path()).second)
            throw std::runtime_error("Invalid or duplicate frame number in " + name);
    }
    if (sorted.empty()) throw std::runtime_error("No ParticleData_Fluid_*.swm files in " + folder.string());
    if (size_t(sorted.rbegin()->first - sorted.begin()->first) + 1 != sorted.size())
        throw std::runtime_error("Missing frame in the playback sequence");
    std::vector<Frame> frames;
    for (const auto &[number, path] : sorted) frames.emplace_back(path);
    return frames;
}
 
void run(GLFWwindow *window, const fs::path &folder, const fs::path &hdr) {
    const auto frames = loadSeries(folder);
    const int count = static_cast<int>(frames.size());
    size_t capacity = 0;
    vec3 lo(INFINITY), hi(-INFINITY);
    for (const auto &frame : frames) {
        capacity = std::max(capacity, frame.h.bytes());
        lo = min(lo, frame.h.lo);
        hi = max(hi, frame.h.lo + frame.h.extent);
    }
 
    // The collider never moves. Upload it once and fit the camera to the whole run.
    std::optional<Frame> scene;
    std::optional<Buffer> bed;
    for (auto name : {"wave_channel.swm", "scene.swm"}) {
        if (!fs::exists(folder / name)) continue;
        const auto &h = scene.emplace(folder / name).h;
        bed.emplace(h.bytes()).upload(*scene, scene->read());
        lo = min(lo, h.lo);
        hi = max(hi, h.lo + h.extent);
        break;
    }
    const float span = std::max(.01f, length(hi - lo));
    // Look down into a tall container. A long, low channel fits a shallower view.
    const bool tall = hi.y - lo.y > span * .25f;
    const Camera home{(lo + hi) * .5f, span * (tall ? 1.32f : .9f), .4f, tall ? 1.12f : .59f};
    Controls control(window, count, home);
    Program program;
    WaterTextures water(hdr);
    Buffer ring[] = {Buffer(capacity), Buffer(capacity), Buffer(capacity)};
    int slot = 0;
    glEnable(GL_DEPTH_TEST);
    glClearColor(.943f, .959f, .968f, 1.f);
 
    // Only the render thread touches OpenGL. The queue holds the current
    // frame and up to six more, regardless of the length of the simulation.
    std::deque<std::future<std::vector<char>>> loading;
    int next = 0;
    constexpr auto period = std::chrono::milliseconds(20);
    auto tick = Clock::now();
    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        if (!control.playing) tick = Clock::now();
        if (control.playing && Clock::now() >= tick + period) {
            control.index = (control.index + 1) % count;
            tick = std::max(tick + period, Clock::now() - period / 2);
            control.redraw = true;
        }
        int w, h;
        glfwGetFramebufferSize(window, &w, &h);
        if (!control.redraw || !w || !h) {
            glfwWaitEventsTimeout(control.playing ? .001 : .05);
            continue;
        }
        control.redraw = false;
 
        const int i = control.index;
        if (ring[slot].frame != &frames[i]) {
            if (i != next) loading.clear(); // seek
            next = (i + 1) % count;
            const int depth = std::min(7, count);
            while (int(loading.size()) < depth) {
                const auto &frame = frames[(i + loading.size()) % count];
                loading.push_back(std::async(std::launch::async, &Frame::read, &frame));
            }
            slot = (slot + 1) % 3;
            ring[slot].upload(frames[i], loading.front().get());
            loading.pop_front();
            glfwSetWindowTitle(window, frames[i].path.stem().string().c_str());
        }
 
        glViewport(0, 0, w, h);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        control.camera.apply(program, w, h, span);
        if (bed && control.scene) {
            bed->draw(program, false);
        }
        water.capture(w, h); // what the water refracts
        if (bed && control.scene && control.xray) glClear(GL_DEPTH_BUFFER_BIT);
        // Pass 1: depth only, to find the nearest water surface
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        ring[slot].draw(program, true);
 
        // Pass 2: shade just that surface; it composites the scene itself
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthFunc(GL_LEQUAL);
        ring[slot].draw(program, true);
        glDepthFunc(GL_LESS);
        glfwSwapBuffers(window);
        if (glGetError() != GL_NO_ERROR) throw std::runtime_error("OpenGL error");
    }
}
 
int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) {
        std::cerr << "Usage: surface_viewer <mesh_dir> [environment.hdr]\n";
        return 1;
    }
    try {
        if (!glfwInit()) throw std::runtime_error("GLFW initialization failed. Check the display.");
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        auto window = glfwCreateWindow(1408, 876, "Mesh playback", nullptr, nullptr);
        if (!window) throw std::runtime_error("OpenGL window creation failed");
        glfwMakeContextCurrent(window);
        glfwSwapInterval(0);
        if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
            throw std::runtime_error("OpenGL loader failed");
        run(window, argv[1], argc == 3 ? argv[2] : "");
        glfwTerminate();
    } catch (const std::exception &ex) {
        glfwTerminate();
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
 