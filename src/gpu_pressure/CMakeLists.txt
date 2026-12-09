target_sources(standing_wave PRIVATE
    gpu.cpp
)

target_sources(standing_wave PUBLIC
    FILE_SET HEADERS
    FILES
    device.h
    gpu.h
    kernels.inc
)

# Use the native Apple GPU on macOS and a vendor OpenCL GPU on Windows/Linux.
if (NOT SPH_ENABLE_GPU)
    return()
endif ()
if (APPLE)
    target_sources(standing_wave PRIVATE metal.mm)
    set_target_properties(standing_wave PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
    set_source_files_properties(metal.mm TARGET_DIRECTORY standing_wave PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(standing_wave PRIVATE "-framework Metal" "-framework Foundation")
    target_compile_definitions(standing_wave PRIVATE SPH_GPU)
else ()
    find_path(SPH_OPENCL_INCLUDE_DIR CL/cl.h HINTS ENV OpenCL_ROOT ENV CUDA_PATH ENV AMDAPPSDKROOT PATH_SUFFIXES include)
    if (SPH_OPENCL_INCLUDE_DIR)
        target_sources(standing_wave PRIVATE opencl.cpp)
        target_include_directories(standing_wave PRIVATE ${SPH_OPENCL_INCLUDE_DIR})
        target_link_libraries(standing_wave PRIVATE ${CMAKE_DL_LIBS})
        target_compile_definitions(standing_wave PRIVATE SPH_GPU)
    else ()
        message(STATUS "OpenCL headers unavailable; building CPU pressure solvers")
    endif ()
endif ()
