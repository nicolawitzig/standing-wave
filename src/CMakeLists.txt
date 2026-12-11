add_executable(standing_wave
    main.cpp
    scene.cpp
    scene_preset.cpp
    simulation.cpp
    vtk.cpp
    visualizer.cpp
)

target_sources(standing_wave PUBLIC
    FILE_SET HEADERS
    FILES
    scene.h
    common.h
    scene_preset.h
    visualizer.h
    simulation.h
)
target_link_libraries(standing_wave PRIVATE igl::core polyscope CLI11::CLI11)


option(SPH_ENABLE_OMP "Use OpenMP for CPU solvers" ON)
if (SPH_ENABLE_OMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(standing_wave PRIVATE OpenMP::OpenMP_CXX)
endif ()

target_compile_definitions(standing_wave PRIVATE
    WINTIWELLE_CHANNEL_OBJ="${PROJECT_SOURCE_DIR}/models/wintiwelle/channel_mesh.obj"
)
target_include_directories(standing_wave PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_subdirectory(gpu_pressure)

add_subdirectory(surface)
