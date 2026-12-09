cmake_minimum_required(VERSION 3.28)

project(standing_wave CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

option(SPH_ENABLE_GPU "Build GPU pressure solvers" ON)
if (APPLE AND SPH_ENABLE_GPU)
    enable_language(OBJCXX)
endif ()

include(${CMAKE_CURRENT_LIST_DIR}/dependencies/Dependencies.cmake)

add_subdirectory(src)
