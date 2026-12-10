add_executable(standing_wave
    main.cpp
    scene.cpp
    scene_preset.cpp
    simulation.cpp
    visualizer.cpp
    vtk.cpp
)

target_sources(standing_wave PUBLIC
    FILE_SET HEADERS
    FILES
    common.h
    scene.h
    scene_preset.h
    simulation.h
    visualizer.h
    vtk.h
)
target_link_libraries(standing_wave igl::core polyscope CLI11::CLI11)


option(SPH_ENABLE_OMP "Use OpenMP for CPU solvers" ON)
if (SPH_ENABLE_GPU)
    find_package(OpenMP REQUIRED)
    target_link_libraries(standing_wave OpenMP::OpenMP_CXX)
endif ()

option(SPH_ENABLE_GPU "Build GPU pressure solvers" ON)
if (SPH_ENABLE_GPU)
    add_subdirectory(gpu_pressure)
endif ()

add_subdirectory(surface)