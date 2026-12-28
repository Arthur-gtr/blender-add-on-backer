cmake_minimum_required(VERSION 3.24)

project(TurboBake
    VERSION 0.1.0
    DESCRIPTION "High-performance Vulkan GPU texture baker for Blender"
    LANGUAGES C CXX
)

option(TB_BUILD_TESTS "Build C++ unit and headless integration tests" ON)
option(TB_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

find_package(VulkanHeaders CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)
find_package(VulkanMemoryAllocator CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(lodepng CONFIG REQUIRED)
find_package(mikktspace CONFIG REQUIRED)
find_package(tinyexr CONFIG REQUIRED)

find_program(GLSLC_EXECUTABLE
    NAMES glslc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)
message(STATUS "TurboBake: Using glslc at ${GLSLC_EXECUTABLE}")

set(TB_SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")

add_subdirectory(shaders)
add_subdirectory(core)

if(TB_BUILD_TESTS)
    include(CTest)
    add_subdirectory(tests)
endif()
