cmake_minimum_required(VERSION 3.28)

project(standing_wave CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

include(${CMAKE_CURRENT_LIST_DIR}/dependencies/Dependencies.cmake)

add_subdirectory(src)