// record.cpp
#define main viewer_main      // hide the viewer's main()
#include "play.cpp"         // change to your viewer's filename
#undef main
#include <cstdio>

void record(GLFWwindow *window, const fs::path &folder, const std::string &output,
            const fs::path &hdr) {
    const auto frames = loadSeries(folder);
    const int count = static_cast<int>(frames.size());
    size_t capacity = 0;
    vec3 lo(INFINITY), hi(-INFINITY);
    for (const auto &f : frames) {
        capacity = std::max(capacity, f.h.bytes());
        lo = min(lo, f.h.lo);
        hi = max(hi, f.h.lo + f.h.extent);
    }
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
    const bool tall = hi.y - lo.y > span * .25f;
    const Camera home{(lo + hi) * .5f, span * (tall ? 1.32f : .9f), .4f, tall ? 1.12f : .59f};

    Controls control(window, count, home);
    Program program;
    Buffer surface(capacity);
    WaterTextures textures(hdr);
    glEnable(GL_DEPTH_TEST);
    glClearColor(.943f, .959f, .968f, 1.f);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    FILE *video = nullptr;
    int rw = 0, rh = 0, recorded = 0;
    std::vector<unsigned char> pixels;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int w, h;
        glfwGetFramebufferSize(window, &w, &h);
        if (!w || !h || (!video && !control.playing && !control.redraw)) {
            glfwWaitEventsTimeout(.05);
            continue;
        }
        if (!video && control.playing) {   // Space pressed: start recording
            rw = w;
            rh = h;
            pixels.resize(size_t(w) * h * 3);
            const std::string cmd = "ffmpeg -y -loglevel error -f rawvideo -pixel_format rgb24 -video_size " +
                std::to_string(w) + "x" + std::to_string(h) +
                " -framerate 50 -i - -vf \"vflip,crop=trunc(iw/2)*2:trunc(ih/2)*2\""
                " -c:v libx264 -crf 18 -pix_fmt yuv420p \"" + output + "\"";
            video = popen(cmd.c_str(), "w");
            if (!video) throw std::runtime_error("Could not start ffmpeg");
        }
        control.redraw = false;

        const int i = video ? recorded : control.index;
        if (surface.frame != &frames[i]) surface.upload(frames[i], frames[i].read());

        glViewport(0, 0, w, h);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        control.camera.apply(program, w, h, span);
        if (bed && control.scene) bed->draw(program, false);
        textures.capture(w, h); // what the water refracts
        if (bed && control.scene && control.xray) glClear(GL_DEPTH_BUFFER_BIT);
        // depth pass, then shade just the nearest water surface
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        surface.draw(program, true);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthFunc(GL_LEQUAL);
        surface.draw(program, true);
        glDepthFunc(GL_LESS);

        if (video) {
            if (w != rw || h != rh) throw std::runtime_error("Window was resized while recording");
            glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
            if (fwrite(pixels.data(), 1, pixels.size(), video) != pixels.size())
                throw std::runtime_error("ffmpeg stopped accepting frames");
            ++recorded;
        }
        glfwSwapBuffers(window);
        if (video && recorded == count) break;
    }
    if (video && pclose(video) != 0) throw std::runtime_error("ffmpeg failed");
}

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: surface_recorder <mesh_dir> <out.mp4> [environment.hdr]\n";
        return 1;
    }
    try {
        if (!glfwInit()) throw std::runtime_error("GLFW initialization failed");
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
        auto window = glfwCreateWindow(1408, 876, "Recorder: Space to start", nullptr, nullptr);
        if (!window) throw std::runtime_error("OpenGL window creation failed");
        glfwMakeContextCurrent(window);
        if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
            throw std::runtime_error("OpenGL loader failed");
        record(window, argv[1], argv[2], argc == 4 ? argv[3] : "");
        glfwTerminate();
    } catch (const std::exception &ex) {
        glfwTerminate();
        std::cerr << ex.what() << "\n";
        return 1;
    }
}