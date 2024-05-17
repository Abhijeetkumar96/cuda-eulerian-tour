cmake_minimum_required(VERSION 3.18)
project(eulerian_tour LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_DEBUG "-g -Wall")
set(CMAKE_CUDA_FLAGS_DEBUG "-G")

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

include_directories(include)

file(GLOB_RECURSE CUDA_SRC
    "src/common/*.cu"
    "src/eulerian_tour/*.cu"
    "src/eulerian_tour/connected/*.cu"
    "src/eulerian_tour/disconnected/*.cu"
    "src/main.cu"
)

file(GLOB_RECURSE CPP_SRC
    "src/serial_rst/*.cpp"
    "src/common/*.cpp"
)

add_executable(${PROJECT_NAME}
    ${CUDA_SRC}
    ${CPP_SRC}
)

set_target_properties(${PROJECT_NAME} PROPERTIES
                      CXX_STANDARD 17)

set(CMAKE_CUDA_ARCHITECTURES 80)
