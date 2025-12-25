#include "Col2ImPlugin.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>
#include <cstring>
#include <cassert>
#include <vector>

using namespace nvinfer1;
using namespace mivolo;

/**
 * @brief 自定义 half 类型的原子加法实现
 * 
 * 由于不同 CUDA 版本对 half 类型的 atomicAdd 支持不一致，这里实现了自定义版本。
 * 使用 compare-and-swap (CAS) 循环来保证原子性。
 * 
 * 实现原理：
 * 1. half 类型占 2 字节，但 CUDA 的原子操作通常针对 4 字节对齐
 * 2. 将 half 地址对齐到 4 字节边界，然后使用 32 位原子操作
 * 3. 通过位操作提取和更新对应的 half 值
 * 
 * @param address 目标 half 类型地址
 * @param val 要加上的 half 值
 */
__device__ __forceinline__ void atomicAdd_custom(half* address, half val) {
    // 将地址对齐到 4 字节边界（half 可能不是 4 字节对齐的）
    unsigned int* address_as_ui = (unsigned int*)((char*)address - ((size_t)address & 2));
    unsigned int old = *address_as_ui;
    unsigned int assumed;
    
    // CAS 循环：确保原子性更新
    do {
        assumed = old;
        // 根据地址偏移提取对应的 half 值（可能是低16位或高16位）
        half h_old = (size_t)address & 2 ? __ushort_as_half(old >> 16) : __ushort_as_half(old & 0xffff);
        
        // 执行加法运算
#if __CUDA_ARCH__ >= 530
        // SM 5.3+ 支持原生 half 运算
        half h_new = __hadd(h_old, val);
#else
        // 旧架构需要转换为 float 进行运算
        half h_new = __float2half(__half2float(h_old) + __half2float(val));
#endif
        
        // 将新值写回对应的位置（低16位或高16位）
        unsigned int new_val = (size_t)address & 2 ? (old & 0xffff) | (__half_as_ushort(h_new) << 16)
                                                   : (old & 0xffff0000) | __half_as_ushort(h_new);
        // 原子比较并交换
        old = atomicCAS(address_as_ui, assumed, new_val);
    } while (assumed != old);  // 如果 CAS 失败（其他线程已修改），重试
}

/**
 * @brief 通用原子加法模板函数
 * 
 * 对于 float 等类型，直接使用 CUDA 原生的 atomicAdd。
 * 
 * @tparam T 数据类型（float, int 等）
 * @param address 目标地址
 * @param val 要加上的值
 */
template <typename T>
__device__ __forceinline__ void atomic_add(T* address, T val) {
    atomicAdd(address, val);
}

/**
 * @brief half 类型的原子加法特化版本
 * 
 * 对于 half 类型，使用自定义实现以确保兼容性。
 * 虽然 SM 7.0+ 支持原生 half atomicAdd，但为了兼容性和稳定性，统一使用自定义实现。
 * 
 * @param address 目标 half 类型地址
 * @param val 要加上的 half 值
 */
template <>
__device__ __forceinline__ void atomic_add(half* address, half val) {
#if __CUDA_ARCH__ >= 700
   // SM 7.0+ 理论上支持原生 atomicAdd(half*, half)，但为了兼容性使用自定义版本
   atomicAdd_custom(address, val);
#else
   // 旧架构必须使用自定义实现
   atomicAdd_custom(address, val);
#endif
}

// ========== 序列化辅助函数 ==========

/**
 * @brief 将单个值写入缓冲区
 * 
 * @tparam T 数据类型
 * @param buffer 缓冲区指针的引用（写入后会自动前进）
 * @param val 要写入的值
 */
template<typename T>
void write(char*& buffer, const T& val) {
    std::memcpy(buffer, &val, sizeof(T));
    buffer += sizeof(T);
}

/**
 * @brief 从缓冲区读取单个值
 * 
 * @tparam T 数据类型
 * @param buffer 缓冲区指针的引用（读取后会自动前进）
 * @param val 存储读取值的变量引用
 */
template<typename T>
void read(const char*& buffer, T& val) {
    std::memcpy(&val, buffer, sizeof(T));
    buffer += sizeof(T);
}

/**
 * @brief 将 vector 写入缓冲区
 * 
 * 格式：先写入 vector 大小（int），然后写入所有元素数据
 * 
 * @tparam T vector 元素类型
 * @param buffer 缓冲区指针的引用（写入后会自动前进）
 * @param val 要写入的 vector
 */
template<typename T>
void writeVector(char*& buffer, const std::vector<T>& val) {
    int size = static_cast<int>(val.size());
    write(buffer, size);  // 先写入大小
    if (size > 0) {
        std::memcpy(buffer, val.data(), size * sizeof(T));  // 写入数据
        buffer += size * sizeof(T);
    }
}

/**
 * @brief 从缓冲区读取 vector
 * 
 * 格式：先读取 vector 大小（int），然后读取所有元素数据
 * 
 * @tparam T vector 元素类型
 * @param buffer 缓冲区指针的引用（读取后会自动前进）
 * @param val 存储读取 vector 的变量引用
 */
template<typename T>
void readVector(const char*& buffer, std::vector<T>& val) {
    int size;
    read(buffer, size);  // 先读取大小
    val.resize(size);    // 调整 vector 大小
    if (size > 0) {
        std::memcpy(val.data(), buffer, size * sizeof(T));  // 读取数据
        buffer += size * sizeof(T);
    }
}

// ========== CUDA Kernel 实现 ==========

/**
 * @brief Col2Im CUDA 核函数
 * 
 * 将列格式数据（data_col）重新组装成图像格式（data_im）。
 * 
 * 输入数据格式: [batch, channels_col, height_col]
 *   - channels_col = channels_im * kernel_h * kernel_w
 *   - height_col = 输出滑动窗口的数量 = output_h * output_w
 * 
 * 输出数据格式: [batch, channels_im, height_im, width_im]
 * 
 * 算法原理：
 * 1. 每个线程处理 data_col 中的一个元素
 * 2. 从列索引推导出对应的图像位置（batch, channel, height, width）
 * 3. 由于多个列元素可能映射到同一个图像位置，使用原子加法累加
 * 
 * @tparam T 数据类型（float 或 half）
 * @param data_col 输入的列格式数据指针
 * @param data_im 输出的图像格式数据指针（需要预先清零）
 * @param n_batch 批次大小
 * @param channels_col 列数据的通道数（= channels_im * kernel_h * kernel_w）
 * @param height_col 列数据的高度（= 输出滑动窗口数量）
 * @param channels_im 输出图像的通道数
 * @param height_im 输出图像的高度
 * @param width_im 输出图像的宽度
 * @param kernel_h 卷积核高度
 * @param kernel_w 卷积核宽度
 * @param pad_h 高度方向的填充
 * @param pad_w 宽度方向的填充
 * @param stride_h 高度方向的步长
 * @param stride_w 宽度方向的步长
 * @param dilation_h 高度方向的膨胀率
 * @param dilation_w 宽度方向的膨胀率
 */
template <typename T>
__global__ void col2im_kernel(
    const T* __restrict__ data_col,  // 输入：列格式数据
    T* __restrict__ data_im,         // 输出：图像格式数据
    const int n_batch,               // 批次大小
    const int channels_col,           // 列数据通道数 = channels_im * kernel_h * kernel_w
    const int height_col,             // 列数据高度 = 输出滑动窗口数量
    const int channels_im,            // 图像通道数
    const int height_im,              // 图像高度
    const int width_im,               // 图像宽度
    const int kernel_h,               // 卷积核高度
    const int kernel_w,               // 卷积核宽度
    const int pad_h,                  // 高度填充
    const int pad_w,                  // 宽度填充
    const int stride_h,               // 高度步长
    const int stride_w,               // 宽度步长
    const int dilation_h,             // 高度膨胀率
    const int dilation_w)             // 宽度膨胀率
{
    // 计算当前线程处理的全局索引
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = n_batch * channels_col * height_col;
    
    // 边界检查：如果索引超出范围，直接返回
    if (idx >= total_elements) return;
    
    // 从全局索引推导出列数据的坐标 (batch, channel_col, height_col)
    int l_idx = idx % height_col;              // 列数据的高度索引（滑动窗口索引）
    int tmp = idx / height_col;
    int c_col_idx = tmp % channels_col;        // 列数据的通道索引
    int b_idx = tmp / channels_col;            // 批次索引
    
    // 从列通道索引推导出卷积核位置和图像通道
    // channels_col 的组织方式：channels_im 个通道，每个通道有 kernel_h * kernel_w 个位置
    int kx = c_col_idx % kernel_w;                                    // 卷积核宽度索引
    int ky = (c_col_idx / kernel_w) % kernel_h;                       // 卷积核高度索引
    int c_im = c_col_idx / (kernel_w * kernel_h);                    // 图像通道索引
    
    // 计算输出滑动窗口的尺寸（用于确定滑动窗口在输出图像中的位置）
    // 公式：output_size = (input_size + 2*pad - dilation*(kernel-1) - 1) / stride + 1
    int w_out_sliding = (width_im + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    // 从列高度索引推导出滑动窗口在输出图像中的位置
    int w_slide = l_idx % w_out_sliding;       // 滑动窗口的宽度位置
    int h_slide = l_idx / w_out_sliding;       // 滑动窗口的高度位置
    
    // 计算该列元素对应的输入图像中的实际位置
    // 公式：im_pos = slide_pos * stride - pad + kernel_pos * dilation
    int h_im_pos = h_slide * stride_h - pad_h + ky * dilation_h;
    int w_im_pos = w_slide * stride_w - pad_w + kx * dilation_w;
    
    // 边界检查：确保计算出的位置在图像范围内
    if (h_im_pos >= 0 && h_im_pos < height_im && w_im_pos >= 0 && w_im_pos < width_im) {
        // 计算输出图像中的线性索引：[batch, channel, height, width]
        int im_idx = ((b_idx * channels_im + c_im) * height_im + h_im_pos) * width_im + w_im_pos;
        // 使用原子加法累加（因为多个列元素可能映射到同一个图像位置）
        atomic_add(&data_im[im_idx], data_col[idx]);
    }
}

// ========== Col2ImPlugin 构造函数实现 ==========

/**
 * @brief 构造函数 - 从参数创建插件实例
 */
Col2ImPlugin::Col2ImPlugin(const std::vector<int>& outputSize, const std::vector<int>& kernelSize, 
                           const std::vector<int>& dilations, const std::vector<int>& pads, const std::vector<int>& strides)
    : mOutputSize(outputSize), mKernelSize(kernelSize), mDilations(dilations), mPads(pads), mStrides(strides) {}

/**
 * @brief 构造函数 - 从序列化数据反序列化
 * 
 * 从序列化缓冲区中读取所有参数，恢复插件状态。
 */
Col2ImPlugin::Col2ImPlugin(const void* data, size_t length) {
    const char* d = static_cast<const char*>(data);
    readVector(d, mOutputSize);    // 读取输出尺寸
    readVector(d, mKernelSize);    // 读取卷积核尺寸
    readVector(d, mDilations);     // 读取膨胀率
    readVector(d, mPads);          // 读取填充
    readVector(d, mStrides);       // 读取步长
}

/**
 * @brief 克隆插件实例
 * 
 * 创建当前插件的一个副本，包括所有参数和命名空间。
 * 用于 TensorRT 引擎优化过程中的插件复制。
 */
IPluginV2DynamicExt* Col2ImPlugin::clone() const noexcept {
    auto* plugin = new Col2ImPlugin(mOutputSize, mKernelSize, mDilations, mPads, mStrides);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

/**
 * @brief 计算输出张量维度表达式
 * 
 * 输入维度: [batch, channels_col, height_col]
 * 输出维度: [batch, channels_im, height_im, width_im]
 * 
 * 其中：
 *   - channels_col = channels_im * kernel_h * kernel_w
 *   - channels_im = channels_col / (kernel_h * kernel_w)
 *   - height_im = mOutputSize[0]
 *   - width_im = mOutputSize[1]
 */
DimsExprs Col2ImPlugin::getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept {
    assert(nbInputs == 1);
    
    DimsExprs output;
    output.nbDims = 4;  // 输出是 4D 张量
    
    // 维度 0: 批次大小，与输入相同
    output.d[0] = inputs[0].d[0];
    
    // 计算卷积核面积
    int k_h = mKernelSize[0];
    int k_w = mKernelSize[1];
    int k_area = k_h * k_w;
    
    // 维度 1: 图像通道数 = 列通道数 / 卷积核面积
    // 使用向下取整除法，因为 channels_col 必须是 k_area 的倍数
    output.d[1] = exprBuilder.operation(DimensionOperation::kFLOOR_DIV, *inputs[0].d[1], *exprBuilder.constant(k_area));
    
    // 维度 2: 图像高度（从配置参数获取）
    output.d[2] = exprBuilder.constant(mOutputSize[0]);
    
    // 维度 3: 图像宽度（从配置参数获取）
    output.d[3] = exprBuilder.constant(mOutputSize[1]);
    
    return output;
}

/**
 * @brief 检查指定位置是否支持给定的数据类型和格式组合
 * 
 * 本插件要求：
 *   - 输入和输出都必须是 kFLOAT 或 kHALF 类型
 *   - 输入和输出必须使用相同的数据类型
 *   - 输入和输出都必须是 kLINEAR 格式（NCHW 布局）
 */
bool Col2ImPlugin::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept {
    if (pos == 0) { // 输入张量
        // 输入必须是 FLOAT 或 HALF 类型，且为线性格式
        return (inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF) &&
               inOut[pos].format == TensorFormat::kLINEAR;
    }
    if (pos == 1) { // 输出张量
        // 输出必须与输入类型相同，且为线性格式
        return inOut[pos].type == inOut[0].type && inOut[pos].format == TensorFormat::kLINEAR;
    }
    return false;
}

/**
 * @brief 配置插件
 * 
 * 在引擎构建时调用，用于验证输入输出配置。
 * 本插件不需要特殊配置，保留空实现。
 */
void Col2ImPlugin::configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbInputs, const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept {
}

/**
 * @brief 获取工作空间大小
 * 
 * 本插件不需要额外的工作空间，返回 0。
 */
size_t Col2ImPlugin::getWorkspaceSize(const PluginTensorDesc* inputs, int32_t nbInputs, const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept {
    return 0;
}

/**
 * @brief 执行插件计算（推理时调用）
 * 
 * 这是插件的核心执行函数，在推理时被 TensorRT 调用。
 * 主要步骤：
 * 1. 提取输入输出的维度信息
 * 2. 将输出缓冲区清零（因为使用原子加法累加）
 * 3. 根据数据类型选择合适的 CUDA kernel
 * 4. 启动 kernel 执行计算
 * 
 * @param inputDesc 输入张量描述数组
 * @param outputDesc 输出张量描述数组
 * @param inputs 输入数据指针数组
 * @param outputs 输出数据指针数组
 * @param workspace 工作空间指针（未使用）
 * @param stream CUDA 流，用于异步执行
 * @return 0 表示成功，非0表示错误
 */
int32_t Col2ImPlugin::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept {
    // 提取输入维度：[batch, channels_col, height_col]
    int n = inputDesc[0].dims.d[0];      // 批次大小
    int c_col = inputDesc[0].dims.d[1];  // 列通道数
    int l = inputDesc[0].dims.d[2];      // 列高度（滑动窗口数量）
    
    // 提取输出维度：[batch, channels_im, height_im, width_im]
    int c_im = outputDesc[0].dims.d[1];   // 图像通道数
    int h_im = outputDesc[0].dims.d[2];   // 图像高度
    int w_im = outputDesc[0].dims.d[3];   // 图像宽度
    
    // 计算输出缓冲区大小（字节）
    size_t outputSize = n * c_im * h_im * w_im * (inputDesc[0].type == DataType::kHALF ? sizeof(half) : sizeof(float));
    
    // 将输出缓冲区清零（重要：因为使用原子加法累加，需要从0开始）
    cudaMemsetAsync(outputs[0], 0, outputSize, stream);
    
    // 计算 CUDA kernel 的线程配置
    int total_threads = n * c_col * l;  // 总元素数
    int threads = 256;                   // 每个块的线程数
    int blocks = (total_threads + threads - 1) / threads;  // 块数（向上取整）
    
    // 根据数据类型启动相应的 kernel
    if (inputDesc[0].type == DataType::kFLOAT) {
        col2im_kernel<float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(inputs[0]),
            static_cast<float*>(outputs[0]),
            n, c_col, l, c_im, h_im, w_im,
            mKernelSize[0], mKernelSize[1],
            mPads[0], mPads[1],
            mStrides[0], mStrides[1],
            mDilations[0], mDilations[1]
        );
    } else if (inputDesc[0].type == DataType::kHALF) {
        col2im_kernel<half><<<blocks, threads, 0, stream>>>(
            static_cast<const half*>(inputs[0]),
            static_cast<half*>(outputs[0]),
            n, c_col, l, c_im, h_im, w_im,
            mKernelSize[0], mKernelSize[1],
            mPads[0], mPads[1],
            mStrides[0], mStrides[1],
            mDilations[0], mDilations[1]
        );
    }
    
    return 0;  // 成功返回 0
}

/**
 * @brief 获取输出数据类型
 * 
 * 输出数据类型与输入数据类型相同。
 */
DataType Col2ImPlugin::getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept {
    return inputTypes[0];
}

/**
 * @brief 获取插件类型名称
 */
const char* Col2ImPlugin::getPluginType() const noexcept { return "MivoloCol2Im"; }

/**
 * @brief 获取插件版本号
 */
const char* Col2ImPlugin::getPluginVersion() const noexcept { return "1"; }

/**
 * @brief 获取输出数量
 */
int32_t Col2ImPlugin::getNbOutputs() const noexcept { return 1; }

/**
 * @brief 初始化插件
 * 
 * 本插件不需要特殊初始化，返回 0 表示成功。
 */
int32_t Col2ImPlugin::initialize() noexcept { return 0; }

/**
 * @brief 终止插件
 * 
 * 本插件不需要特殊清理操作。
 */
void Col2ImPlugin::terminate() noexcept {}

/**
 * @brief 计算序列化所需的大小
 * 
 * 计算所有参数序列化后占用的字节数。
 * 每个 vector 需要：1个 int（大小） + size * sizeof(int)（数据）
 */
size_t Col2ImPlugin::getSerializationSize() const noexcept {
    return sizeof(int) * (mOutputSize.size() + 1) +
           sizeof(int) * (mKernelSize.size() + 1) +
           sizeof(int) * (mDilations.size() + 1) +
           sizeof(int) * (mPads.size() + 1) +
           sizeof(int) * (mStrides.size() + 1);
}

/**
 * @brief 序列化插件参数
 * 
 * 将插件的所有参数写入缓冲区，用于保存引擎文件。
 * 序列化顺序必须与反序列化顺序一致。
 */
void Col2ImPlugin::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    writeVector(d, mOutputSize);   // 序列化输出尺寸
    writeVector(d, mKernelSize);   // 序列化卷积核尺寸
    writeVector(d, mDilations);    // 序列化膨胀率
    writeVector(d, mPads);         // 序列化填充
    writeVector(d, mStrides);      // 序列化步长
}

/**
 * @brief 销毁插件实例
 * 
 * 释放插件占用的内存。TensorRT 会在不再需要插件时调用此方法。
 */
void Col2ImPlugin::destroy() noexcept { delete this; }

/**
 * @brief 设置插件命名空间
 */
void Col2ImPlugin::setPluginNamespace(const char* pluginNamespace) noexcept { mNamespace = pluginNamespace; }

/**
 * @brief 获取插件命名空间
 */
const char* Col2ImPlugin::getPluginNamespace() const noexcept { return mNamespace.c_str(); }
