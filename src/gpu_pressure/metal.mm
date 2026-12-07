#import <Metal/Metal.h>
#include "device.h"
#include <cstring>
#include <stdexcept>

namespace {
constexpr const char* source =
#include "kernels.inc"
;
class MetalDevice final : public ComputeDevice {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLBuffer> buffers[BufferCount]{};
    id<MTLComputePipelineState> pipelines[KernelCount]{};

public:
    MetalDevice() {
        @autoreleasepool {
            gpu = MTLCreateSystemDefaultDevice();
            if (!gpu) throw std::runtime_error("no Metal GPU");
            queue = [gpu newCommandQueue];
            if (!queue) throw std::runtime_error("could not create Metal queue");
            MTLCompileOptions* options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
            options.mathMode = MTLMathModeSafe;
#else
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
            else
#endif
                options.fastMathEnabled = NO;
#endif
            NSError* err = nil;
            id<MTLLibrary> library = [gpu newLibraryWithSource:@(source) options:options error:&err];
            if (!library) throw std::runtime_error(err.localizedDescription.UTF8String);
            for (int k = 0; k < KernelCount; ++k) {
                id<MTLFunction> fn = [library newFunctionWithName:@(kernelNames[k])];
                pipelines[k] = [gpu newComputePipelineStateWithFunction:fn error:&err];
                if (!pipelines[k]) throw std::runtime_error(err.localizedDescription.UTF8String);
            }
            name = std::string("Metal / ") + gpu.name.UTF8String;
        }
    }
    void reserve(Buffer slot, size_t bytes) override {
        if (buffers[slot] && buffers[slot].length >= bytes) return;
        buffers[slot] = [gpu newBufferWithLength:bytes + bytes/8 + 16 options:MTLResourceStorageModeShared];
        if (!buffers[slot]) throw std::runtime_error("Metal buffer allocation failed");
    }
    void write(Buffer slot, const void* data, size_t bytes) override {
        std::memcpy(buffers[slot].contents, data, bytes);
    }
    void dispatch(Kernel kernel, size_t groups) override {
        @autoreleasepool {
            if (!encoder) {
                command = [queue commandBuffer];
                encoder = [command computeCommandEncoder];
                if (!encoder) throw std::runtime_error("could not create Metal command encoder");
                for (int b=0; b<BufferCount; ++b) [encoder setBuffer:buffers[b] offset:0 atIndex:b];
            }
            [encoder setComputePipelineState:pipelines[kernel]];
            [encoder dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(groupSize,1,1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    void read(Buffer slot, void* data, size_t bytes) override {
        @autoreleasepool {
            if (encoder) {
                [encoder endEncoding];
                [command commit];
                [command waitUntilCompleted];
                if (command.status == MTLCommandBufferStatusError)
                    throw std::runtime_error(command.error.localizedDescription.UTF8String);
                encoder = nil;
                command = nil;
            }
            std::memcpy(data, buffers[slot].contents, bytes);
        }
    }
};
}
std::unique_ptr<ComputeDevice> openPressureDevice() { return std::make_unique<MetalDevice>(); }
