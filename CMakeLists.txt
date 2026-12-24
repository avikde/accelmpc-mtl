cmake_minimum_required(VERSION 3.22)

project(accelmpc LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ACCELMPC_BUILD_TESTS "Build the accelmpc tests" ${PROJECT_IS_TOP_LEVEL})
set(MTL5_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../mtl5" CACHE PATH
  "Path to the MTL5 checkout")

execute_process(
    COMMAND git -C ${MTL5_SOURCE_DIR} describe --tags --match
      "v[0-9]*" --abbrev=0
    OUTPUT_VARIABLE MTL5_GIT_TAG
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
string(REGEX REPLACE "^v" "" MTL5_VERSION "${MTL5_GIT_TAG}")
string(REPLACE "." ";" _mtl5_ver "${MTL5_VERSION}")
list(GET _mtl5_ver 0 MTL5_VERSION_MAJOR)
list(GET _mtl5_ver 1 MTL5_VERSION_MINOR)
list(GET _mtl5_ver 2 MTL5_VERSION_PATCH)
configure_file(
    ${MTL5_SOURCE_DIR}/include/mtl/version.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/mtl5/include/mtl/version.hpp
    @ONLY)

add_library(mtl5 INTERFACE)
add_library(MTL5::mtl5 ALIAS mtl5)
target_include_directories(mtl5 INTERFACE
    ${MTL5_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/mtl5/include)
target_compile_features(mtl5 INTERFACE cxx_std_20)

add_library(accelmpc INTERFACE)
add_library(accelmpc::accelmpc ALIAS accelmpc)
target_include_directories(accelmpc INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(accelmpc INTERFACE cxx_std_20)
target_link_libraries(accelmpc INTERFACE MTL5::mtl5)

option(ACCELMPC_BUILD_CTYPES "Build the C ABI shared library for Python ctypes" ON)
if(ACCELMPC_BUILD_CTYPES)
    add_library(accelmpc_c SHARED bindings/accelmpc_c.cpp)
    target_link_libraries(accelmpc_c PRIVATE accelmpc::accelmpc)
    set_target_properties(accelmpc_c PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME accelmpc_c)
endif()

if(ACCELMPC_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
