cmake_minimum_required(VERSION 3.22)

project(accelmpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/utf-8 /Zc:preprocessor)
endif()

option(ACCELMPC_BUILD_TESTS "Build the accelmpc tests" ${PROJECT_IS_TOP_LEVEL})

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/deps.cmake)

add_library(accelmpc INTERFACE)
add_library(accelmpc::accelmpc ALIAS accelmpc)
target_include_directories(accelmpc INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(accelmpc INTERFACE cxx_std_20)
target_link_libraries(accelmpc INTERFACE MTL5::mtl5 universal::universal)

if(ACCELMPC_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
