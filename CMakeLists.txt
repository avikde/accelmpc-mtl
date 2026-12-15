cmake_minimum_required(VERSION 3.22)

project(accelmpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8 /Zc:preprocessor)
endif()

option(ACCELMPC_BUILD_TESTS "Build the accelmpc tests" ${PROJECT_IS_TOP_LEVEL})

# Header-only MTL5 dependency. Co-develop against a local checkout with:
#   -DFETCHCONTENT_SOURCE_DIR_MTL5=/path/to/mtl5
include(FetchContent)
set(FETCHCONTENT_UPDATES_DISCONNECTED OFF)
set(ACCELMPC_MTL5_VERSION 5.20.0)

if(NOT TARGET MTL5::mtl5)
    find_package(MTL5 CONFIG QUIET)
    if(NOT MTL5_FOUND)
        FetchContent_Declare(
            mtl5
            GIT_REPOSITORY https://github.com/stillwater-sc/mtl5.git
            GIT_TAG        v${ACCELMPC_MTL5_VERSION}
            GIT_SHALLOW    TRUE
            SOURCE_SUBDIR  _header_only_no_build
        )
        FetchContent_MakeAvailable(mtl5)

        string(REPLACE "." ";" _mtl5_ver "${ACCELMPC_MTL5_VERSION}")
        list(GET _mtl5_ver 0 MTL5_VERSION_MAJOR)
        list(GET _mtl5_ver 1 MTL5_VERSION_MINOR)
        list(GET _mtl5_ver 2 MTL5_VERSION_PATCH)
        set(MTL5_VERSION "${ACCELMPC_MTL5_VERSION}")
        configure_file(
            ${mtl5_SOURCE_DIR}/include/mtl/version.hpp.in
            ${mtl5_BINARY_DIR}/include/mtl/version.hpp
            @ONLY)

        add_library(mtl5 INTERFACE)
        add_library(MTL5::mtl5 ALIAS mtl5)
        target_include_directories(mtl5 INTERFACE
            ${mtl5_SOURCE_DIR}/include
            ${mtl5_BINARY_DIR}/include)
        target_compile_features(mtl5 INTERFACE cxx_std_20)
    endif()
endif()

add_library(accelmpc INTERFACE)
add_library(accelmpc::accelmpc ALIAS accelmpc)
target_include_directories(accelmpc INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(accelmpc INTERFACE cxx_std_20)
target_link_libraries(accelmpc INTERFACE MTL5::mtl5)

if(ACCELMPC_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
