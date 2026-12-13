find_package(OpenMP REQUIRED)
add_executable(surface_converter
    main.cpp
    playback.cpp
    marching_cubes.cpp
    mesh_smoothing.cpp
    vtk_reader.cpp
)
target_link_libraries(surface_converter PRIVATE
    igl::core
    glm::glm
    OpenMP::OpenMP_CXX
)
target_include_directories(surface_converter PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(surface_converter PRIVATE cxx_std_20)

# Reuse the OpenGL dependencies already provided by Polyscope.
if (TARGET glfw AND TARGET glad)
    find_package(Threads REQUIRED)
    add_executable(surface_viewer ${PROJECT_SOURCE_DIR}/tools/mesh_playback/play.cpp)
    target_include_directories(surface_viewer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(surface_viewer PRIVATE glfw glad glm::glm Threads::Threads ${CMAKE_DL_LIBS})
endif()
