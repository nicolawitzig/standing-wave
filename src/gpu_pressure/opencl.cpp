// Load the GPU driver at runtime so the same executable also works on CPU-only machines.
#include "device.h"
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <array>
#include <stdexcept>
#include <vector>

namespace {
constexpr const char *source =
#include "kernels.inc"
    ;
void check(cl_int err, const char *operation) {
    if (err != CL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " (OpenCL " + std::to_string(err) + ")");
}

class Library {
#ifdef _WIN32
    HMODULE handle = LoadLibraryExW(L"OpenCL.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
#ifdef __APPLE__
    void *handle = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_NOW | RTLD_LOCAL);
#else
    void *handle = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
#endif
  public:
    Library() {
        if (!handle)
            throw std::runtime_error("OpenCL runtime unavailable");
    }
    ~Library() {
#ifdef _WIN32
        FreeLibrary(handle);
#else
        dlclose(handle);
#endif
    }
    template <class T>
    T symbol(const char *name) {
#ifdef _WIN32
        auto address = GetProcAddress(handle, name);
#else
        auto address = dlsym(handle, name);
#endif
        if (!address)
            throw std::runtime_error(std::string("missing OpenCL entry point ") + name);
        return reinterpret_cast<T>(address);
    }
};

struct Api {
    Library lib;
#define ENTRY(fn) decltype(&::cl##fn) fn = lib.symbol<decltype(&::cl##fn)>("cl" #fn)
    ENTRY(GetPlatformIDs);
    ENTRY(GetDeviceIDs);
    ENTRY(GetDeviceInfo);
    ENTRY(CreateContext);
    ENTRY(ReleaseContext);
    ENTRY(CreateCommandQueue);
    ENTRY(ReleaseCommandQueue);
    ENTRY(CreateProgramWithSource);
    ENTRY(BuildProgram);
    ENTRY(GetProgramBuildInfo);
    ENTRY(ReleaseProgram);
    ENTRY(CreateKernel);
    ENTRY(ReleaseKernel);
    ENTRY(SetKernelArg);
    ENTRY(EnqueueNDRangeKernel);
    ENTRY(CreateBuffer);
    ENTRY(ReleaseMemObject);
    ENTRY(EnqueueWriteBuffer);
    ENTRY(EnqueueReadBuffer);
#undef ENTRY
};

class OpenCLDevice final : public ComputeDevice {
    std::shared_ptr<Api> api;
    cl_context context{};
    cl_command_queue queue{};
    cl_program program{};
    std::array<cl_kernel, KernelCount> pipelines{};
    std::array<cl_mem, BufferCount> buffers{};
    std::array<size_t, BufferCount> capacities{};

  public:
    explicit OpenCLDevice(std::shared_ptr<Api> driver) : api(std::move(driver)) {
    }
    ~OpenCLDevice() override {
        for (auto k : pipelines)
            if (k)
                api->ReleaseKernel(k);
        for (auto b : buffers)
            if (b)
                api->ReleaseMemObject(b);
        if (program)
            api->ReleaseProgram(program);
        if (queue)
            api->ReleaseCommandQueue(queue);
        if (context)
            api->ReleaseContext(context);
    }
    void initialize(cl_platform_id platform, cl_device_id gpu) {
        cl_int err;
        cl_context_properties props[] = {CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0};
        context = api->CreateContext(props, 1, &gpu, nullptr, nullptr, &err);
        check(err, "create context");
        queue = api->CreateCommandQueue(context, gpu, 0, &err);
        check(err, "create in-order queue");
        const char *shader = source;
        program = api->CreateProgramWithSource(context, 1, &shader, nullptr, &err);
        check(err, "create program");
        err = api->BuildProgram(program, 1, &gpu, "-cl-std=CL1.2", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t size = 0;
            api->GetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
            std::vector<char> log(size + 1);
            api->GetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
            throw std::runtime_error(std::string("OpenCL program build failed: ") + log.data());
        }
        for (int k = 0; k < KernelCount; ++k) {
            pipelines[k] = api->CreateKernel(program, kernelNames[k], &err);
            check(err, kernelNames[k]);
        }
        size_t size;
        check(api->GetDeviceInfo(gpu, CL_DEVICE_NAME, 0, nullptr, &size), "device name");
        std::vector<char> text(size + 1);
        check(api->GetDeviceInfo(gpu, CL_DEVICE_NAME, size, text.data(), nullptr), "device name");
        name = std::string("OpenCL / ") + text.data();
    }
    void reserve(Buffer slot, size_t bytes) override {
        if (buffers[slot] && capacities[slot] >= bytes)
            return;
        if (buffers[slot])
            api->ReleaseMemObject(buffers[slot]);
        capacities[slot] = bytes + bytes / 8 + 16;
        cl_int err;
        buffers[slot] = api->CreateBuffer(context, CL_MEM_READ_WRITE, capacities[slot], nullptr, &err);
        check(err, "allocate buffer");
        for (auto kernel : pipelines)
            check(api->SetKernelArg(kernel, slot, sizeof(cl_mem), &buffers[slot]), "bind buffer");
    }
    void write(Buffer slot, const void *data, size_t bytes) override {
        check(
            api->EnqueueWriteBuffer(queue, buffers[slot], CL_TRUE, 0, bytes, data, 0, nullptr, nullptr),
            "upload buffer"
        );
    }
    void dispatch(Kernel kernel, size_t groups) override {
        const size_t local = groupSize, global = groups * local;
        check(
            api->EnqueueNDRangeKernel(queue, pipelines[kernel], 1, nullptr, &global, &local, 0, nullptr, nullptr),
            kernelNames[kernel]
        );
    }
    void read(Buffer slot, void *data, size_t bytes) override {
        check(
            api->EnqueueReadBuffer(queue, buffers[slot], CL_TRUE, 0, bytes, data, 0, nullptr, nullptr),
            "read buffer"
        );
    }
};
} // namespace

std::unique_ptr<ComputeDevice> openPressureDevice() {
    auto api = std::make_shared<Api>();
    cl_uint count = 0;
    check(api->GetPlatformIDs(0, nullptr, &count), "enumerate platforms");
    std::vector<cl_platform_id> platforms(count);
    if (count)
        check(api->GetPlatformIDs(count, platforms.data(), nullptr), "enumerate platforms");
    std::string reason = "no OpenCL GPU available";
    for (auto platform : platforms) {
        if (api->GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &count) != CL_SUCCESS || !count)
            continue;
        std::vector<cl_device_id> devices(count);
        if (api->GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, count, devices.data(), nullptr) != CL_SUCCESS)
            continue;
        for (auto gpu : devices) {
            auto device = std::make_unique<OpenCLDevice>(api);
            try {
                device->initialize(platform, gpu);
                return device;
            } catch (const std::exception &e) {
                reason = e.what();
            }
        }
    }
    throw std::runtime_error(reason);
}
