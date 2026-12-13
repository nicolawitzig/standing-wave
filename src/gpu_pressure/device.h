#pragma once

#include <cstddef>
#include <memory>
#include <string>

// Buffer order is the argument order in kernels.inc.
enum Buffer {
    Positions,
    Material,
    Offsets,
    Indices,
    Gradients,
    Velocities,
    Coefficients,
    GroupErrors,
    Parameters,
    Status,
    Boundary,
    BufferCount
};
enum Kernel {
    BuildGradients,
    Estimate,
    CheckError,
    Correct,
    KernelCount
};
inline constexpr const char *kernelNames[] = {"buildGradients", "estimate", "checkError", "correct"};
inline constexpr unsigned groupSize = 64;

class ComputeDevice {
  public:
    std::string name;
    virtual ~ComputeDevice() = default;
    virtual void reserve(Buffer slot, std::size_t bytes) = 0;
    virtual void write(Buffer slot, const void *data, std::size_t bytes) = 0;
    virtual void dispatch(Kernel kernel, std::size_t groups) = 0;
    // A read completes all preceding dispatches on the in-order queue.
    virtual void read(Buffer slot, void *data, std::size_t bytes) = 0;
};
std::unique_ptr<ComputeDevice> openPressureDevice();
