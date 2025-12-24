cmake_minimum_required(VERSION 3.18)
project(mivolo_plugin LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Set CUDA architectures (86 for Ampere/RTX 3090).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

set(TENSORRT_DIR "/usr/local/tensorrt/TensorRT-10.12.0.36")

include_directories(${TENSORRT_DIR}/include)
# Some environments don't auto-set this for CXX targets
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}) 

link_directories(${TENSORRT_DIR}/lib)

add_library(mivolo_plugin SHARED
    Col2ImPlugin.cu
    Col2ImPluginCreator.cpp
)

target_link_libraries(mivolo_plugin nvinfer)

# Ensure -fPIC
set_property(TARGET mivolo_plugin PROPERTY POSITION_INDEPENDENT_CODE ON)
