add_executable(standing_wave
    main.cpp
    boundary.cpp
    mesh.cpp
    simulation.cpp
    vtk.cpp
    wintiwelle.cpp
)

target_sources(standing_wave PUBLIC
    FILE_SET HEADERS
    FILES
    boundary.h
    common.h
    mesh.h
    simulation.h
)
target_link_libraries(standing_wave PRIVATE igl::core polyscope)


option(SPH_ENABLE_OMP "Use OpenMP for CPU solvers" ON)
if (SPH_ENABLE_OMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(standing_wave PRIVATE OpenMP::OpenMP_CXX)
endif ()

target_include_directories(standing_wave PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_subdirectory(gpu_pressure)

add_subdirectory(surface)