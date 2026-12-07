find_package(OpenMP REQUIRED)
add_executable(surface_converter main.cpp)
target_link_libraries(surface_converter PRIVATE
    Eigen3::Eigen
    OpenMP::OpenMP_CXX
)