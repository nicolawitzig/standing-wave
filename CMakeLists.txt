cmake_minimum_required(VERSION 3.16)

project(SurfaceReconstruction LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED)

add_executable(surface_converter
    src/surface/main.cpp
)

target_include_directories(surface_converter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/surface
)

target_link_libraries(surface_converter PRIVATE
    Eigen3::Eigen
    OpenMP::OpenMP_CXX
)