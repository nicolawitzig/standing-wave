add_executable(standing_wave
    main.cpp
    boundary.cpp
    mesh.cpp
    simulation.cpp
    vtk.cpp
)

target_sources(standing_wave PUBLIC
    FILE_SET HEADERS
    FILES
    boundary.h
    common.h
    mesh.h
    simulation.h
)
target_link_libraries(standing_wave igl::core polyscope)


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