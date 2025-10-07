cmake_minimum_required(VERSION 3.31)
project(pybind11_example)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set default build type if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

# Set optimization flags for different build types
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O2 -g -DNDEBUG")
set(CMAKE_CXX_FLAGS_MINSIZEREL "-Os -DNDEBUG")

# Find required packages
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 REQUIRED)

set(OpenCV_DIR "/home/hendrik/libs/opencv/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# Create the pybind11 module
pybind11_add_module(cppKMeans
        src/kmeans.cpp
        src/kmeans_wrapper.cpp
)

# Link OpenCV libraries
target_link_libraries(cppKMeans PRIVATE ${OpenCV_LIBS})

# Include directories
target_include_directories(cppKMeans PRIVATE src)

# Compiler-specific options
target_compile_definitions(cppKMeans PRIVATE VERSION_INFO=${EXAMPLE_VERSION_INFO})