add_executable(standing_wave main.cpp
    boundary.cpp)

target_sources(standing_wave PUBLIC
    FILE_SET HEADERS
    FILES
    boundary.h
    common.h
)

target_link_libraries(standing_wave igl::core polyscope)