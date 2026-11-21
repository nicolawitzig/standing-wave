cmake_minimum_required(VERSION 3.16)
project(understanding_sph LANGUAGES CXX)

find_package(Eigen3 REQUIRED NO_MODULE)

add_executable(sph main.cpp)
target_compile_features(sph PRIVATE cxx_std_17)
target_link_libraries(sph PRIVATE Eigen3::Eigen)
