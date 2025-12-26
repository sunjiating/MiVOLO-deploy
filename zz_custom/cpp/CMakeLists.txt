cmake_minimum_required(VERSION 3.18)
project(mivolo_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(CUDAToolkit REQUIRED)

set(TENSORRT_ROOT /usr/local/tensorrt/TensorRT-10.12.0.36)
set(TENSORRT_INCLUDE_DIR ${TENSORRT_ROOT}/include)
set(TENSORRT_LIBRARY_DIR ${TENSORRT_ROOT}/lib)

find_library(TENSORRT_LIB nvinfer HINTS ${TENSORRT_LIBRARY_DIR} REQUIRED)
find_library(TENSORRT_PLUGIN_LIB nvinfer_plugin HINTS ${TENSORRT_LIBRARY_DIR} REQUIRED)

set(MIVOLO_COMMON_SRCS
    src/trt_runner.cpp
    src/preprocess.cpp
    src/postprocess.cpp
    src/dataset.cpp
)

# add_executable(mivolo_trt
#     src/main.cpp
#     ${MIVOLO_COMMON_SRCS}
# )

add_executable(mivolo_benchmark
    src/benchmark.cpp
    ${MIVOLO_COMMON_SRCS}
)

# target_include_directories(mivolo_trt PRIVATE
#     ${TENSORRT_INCLUDE_DIR}
#     ${OpenCV_INCLUDE_DIRS}
#     ${CUDAToolkit_INCLUDE_DIRS}
#     ${CMAKE_CURRENT_SOURCE_DIR}/include
# )

target_include_directories(mivolo_benchmark PRIVATE
    ${TENSORRT_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

set(MIVOLO_LINK_LIBS
    ${OpenCV_LIBS}
    ${TENSORRT_LIB}
    ${TENSORRT_PLUGIN_LIB}
    CUDA::cudart
)

# target_link_libraries(mivolo_trt PRIVATE ${MIVOLO_LINK_LIBS})
target_link_libraries(mivolo_benchmark PRIVATE ${MIVOLO_LINK_LIBS})
