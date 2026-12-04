cmake_minimum_required(VERSION 3.16)
project(understanding_sph LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED)

# SPH simulation
add_executable(sph main.cpp)
target_link_libraries(sph PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX)

# Use the native Apple GPU on macOS and a vendor OpenCL GPU on Windows/Linux.
option(SPH_ENABLE_GPU "Build GPU pressure solvers" ON)
if(SPH_ENABLE_GPU AND APPLE)
    enable_language(OBJCXX)
    target_sources(sph PRIVATE src/pressure/metal.mm)
    set_target_properties(sph PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
    set_source_files_properties(src/pressure/metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(sph PRIVATE "-framework Metal" "-framework Foundation")
    target_compile_definitions(sph PRIVATE SPH_GPU)
elseif(SPH_ENABLE_GPU)
    find_path(SPH_OPENCL_INCLUDE_DIR CL/cl.h HINTS ENV OpenCL_ROOT ENV CUDA_PATH ENV AMDAPPSDKROOT PATH_SUFFIXES include)
    if(SPH_OPENCL_INCLUDE_DIR)
        target_sources(sph PRIVATE src/pressure/opencl.cpp)
        target_include_directories(sph PRIVATE ${SPH_OPENCL_INCLUDE_DIR})
        target_link_libraries(sph PRIVATE ${CMAKE_DL_LIBS})
        target_compile_definitions(sph PRIVATE SPH_GPU)
    else()
        message(STATUS "OpenCL headers unavailable; building CPU pressure solvers")
    endif()
endif()
target_sources(sph PRIVATE src/pressure/gpu.cpp)

# Surface reconstruction
add_executable(surface_converter src/surface/main.cpp)
target_include_directories(surface_converter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/surface
)
target_link_libraries(surface_converter PRIVATE
    Eigen3::Eigen
    OpenMP::OpenMP_CXX
)
