find_package(OpenMP REQUIRED)
add_executable(surface_converter
    main.cpp
    marching_cubes.cpp
    mesh_smoothing.cpp
    vtk_reader.cpp
)
target_link_libraries(surface_converter PRIVATE
    Eigen3::Eigen
    OpenMP::OpenMP_CXX
)
target_include_directories(surface_converter PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(surface_converter PRIVATE cxx_std_20)