# CMake 配置文件 - 用于构建 TensorRT 自定义插件
cmake_minimum_required(VERSION 3.18)
project(mivolo_plugin LANGUAGES CXX CUDA)

# 设置 C++ 和 CUDA 标准版本
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# 设置 CUDA 架构（86 对应 Ampere 架构，如 RTX 3090）
# 如果未定义，默认使用 86
# 可以根据实际 GPU 架构调整：
#   - 75: Turing (RTX 20 系列)
#   - 80: Ampere (RTX 30 系列, A100)
#   - 86: Ampere (RTX 3090)
#   - 89: Ada Lovelace (RTX 40 系列)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

# 设置 TensorRT 安装目录
# 注意：需要根据实际安装路径修改
set(TENSORRT_DIR "/usr/local/tensorrt/TensorRT-10.12.0.36")

# 添加 TensorRT 头文件目录
include_directories(${TENSORRT_DIR}/include)
# 添加 CUDA 工具包头文件目录（某些环境不会自动设置）
include_directories(${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}) 

# 添加 TensorRT 库文件目录
link_directories(${TENSORRT_DIR}/lib)

# 创建共享库（.so 文件）
# 共享库可以被 TensorRT 动态加载
add_library(mivolo_plugin SHARED
    Col2ImPlugin.cu          # CUDA 实现文件（包含 kernel 和插件方法）
    Col2ImPluginCreator.cpp  # 插件创建器实现
)

# 链接 TensorRT 核心库
target_link_libraries(mivolo_plugin nvinfer)

# 设置位置无关代码（Position Independent Code, PIC）
# 这是共享库所必需的，允许库在内存中的任意位置加载
set_property(TARGET mivolo_plugin PROPERTY POSITION_INDEPENDENT_CODE ON)
