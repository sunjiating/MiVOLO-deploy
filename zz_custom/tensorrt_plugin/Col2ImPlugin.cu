#include "Col2ImPlugin.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>
#include <cstring>
#include <cassert>
#include <vector>

using namespace nvinfer1;
using namespace mivolo;

// Polyfill for atomicAdd(half*, half) if not available or for robustness
// Note: standard atomicAdd for half is available in SM >= 7.0 but might need proper headers/namespaces
// or might not be overloaded for 'half' directly in all toolkit versions.
__device__ __forceinline__ void atomicAdd_custom(half* address, half val) {
    unsigned int* address_as_ui = (unsigned int*)((char*)address - ((size_t)address & 2));
    unsigned int old = *address_as_ui;
    unsigned int assumed;
    do {
        assumed = old;
        half h_old = (size_t)address & 2 ? __ushort_as_half(old >> 16) : __ushort_as_half(old & 0xffff);
#if __CUDA_ARCH__ >= 530
        half h_new = __hadd(h_old, val);
#else
        half h_new = __float2half(__half2float(h_old) + __half2float(val));
#endif
        unsigned int new_val = (size_t)address & 2 ? (old & 0xffff) | (__half_as_ushort(h_new) << 16)
                                                   : (old & 0xffff0000) | __half_as_ushort(h_new);
        old = atomicCAS(address_as_ui, assumed, new_val);
    } while (assumed != old);
}

// Wrapper to select between atomicAdd (native) or custom
template <typename T>
__device__ __forceinline__ void atomic_add(T* address, T val) {
    atomicAdd(address, val);
}

template <>
__device__ __forceinline__ void atomic_add(half* address, half val) {
#if __CUDA_ARCH__ >= 700
   // atomicAdd(address, val); // Try native if available
   // If native fails to compile, use custom. 
   // For now, let's stick to custom to ensure compilation succeeds on all envs,
   // or try to use native if valid.
   // Given the error log "no instance ...", native is likely missing or requires specific include.
   atomicAdd_custom(address, val);
#else
   atomicAdd_custom(address, val);
#endif
}

// Helper for serializing
template<typename T>
void write(char*& buffer, const T& val) {
    std::memcpy(buffer, &val, sizeof(T));
    buffer += sizeof(T);
}

template<typename T>
void read(const char*& buffer, T& val) {
    std::memcpy(&val, buffer, sizeof(T));
    buffer += sizeof(T);
}

template<typename T>
void writeVector(char*& buffer, const std::vector<T>& val) {
    int size = static_cast<int>(val.size());
    write(buffer, size);
    if (size > 0) {
        std::memcpy(buffer, val.data(), size * sizeof(T));
        buffer += size * sizeof(T);
    }
}

template<typename T>
void readVector(const char*& buffer, std::vector<T>& val) {
    int size;
    read(buffer, size);
    val.resize(size);
    if (size > 0) {
        std::memcpy(val.data(), buffer, size * sizeof(T));
        buffer += size * sizeof(T);
    }
}

// CUDA Kernel
template <typename T>
__global__ void col2im_kernel(
    const T* __restrict__ data_col,
    T* __restrict__ data_im,
    const int n_batch,
    const int channels_col,
    const int height_col,   // L
    const int channels_im,
    const int height_im,
    const int width_im,
    const int kernel_h,
    const int kernel_w,
    const int pad_h,
    const int pad_w,
    const int stride_h,
    const int stride_w,
    const int dilation_h,
    const int dilation_w)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = n_batch * channels_col * height_col;
    
    if (idx >= total_elements) return;
    
    int l_idx = idx % height_col;
    int tmp = idx / height_col;
    int c_col_idx = tmp % channels_col;
    int b_idx = tmp / channels_col;
    
    int kx = c_col_idx % kernel_w;
    int ky = (c_col_idx / kernel_w) % kernel_h;
    int c_im = c_col_idx / (kernel_w * kernel_h);
    
    // Calculate output sliding window dimensions
    int w_out_sliding = (width_im + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    int w_slide = l_idx % w_out_sliding;
    int h_slide = l_idx / w_out_sliding;
    
    int h_im_pos = h_slide * stride_h - pad_h + ky * dilation_h;
    int w_im_pos = w_slide * stride_w - pad_w + kx * dilation_w;
    
    if (h_im_pos >= 0 && h_im_pos < height_im && w_im_pos >= 0 && w_im_pos < width_im) {
        int im_idx = ((b_idx * channels_im + c_im) * height_im + h_im_pos) * width_im + w_im_pos;
        atomic_add(&data_im[im_idx], data_col[idx]);
    }
}

Col2ImPlugin::Col2ImPlugin(const std::vector<int>& outputSize, const std::vector<int>& kernelSize, 
                           const std::vector<int>& dilations, const std::vector<int>& pads, const std::vector<int>& strides)
    : mOutputSize(outputSize), mKernelSize(kernelSize), mDilations(dilations), mPads(pads), mStrides(strides) {}

Col2ImPlugin::Col2ImPlugin(const void* data, size_t length) {
    const char* d = static_cast<const char*>(data);
    readVector(d, mOutputSize);
    readVector(d, mKernelSize);
    readVector(d, mDilations);
    readVector(d, mPads);
    readVector(d, mStrides);
}

IPluginV2DynamicExt* Col2ImPlugin::clone() const noexcept {
    auto* plugin = new Col2ImPlugin(mOutputSize, mKernelSize, mDilations, mPads, mStrides);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

DimsExprs Col2ImPlugin::getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept {
    assert(nbInputs == 1);
    
    DimsExprs output;
    output.nbDims = 4;
    output.d[0] = inputs[0].d[0]; // Batch
    
    int k_h = mKernelSize[0];
    int k_w = mKernelSize[1];
    int k_area = k_h * k_w;
    
    output.d[1] = exprBuilder.operation(DimensionOperation::kFLOOR_DIV, *inputs[0].d[1], *exprBuilder.constant(k_area));
    output.d[2] = exprBuilder.constant(mOutputSize[0]);
    output.d[3] = exprBuilder.constant(mOutputSize[1]);
    
    return output;
}

bool Col2ImPlugin::supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept {
    if (pos == 0) { // Input
        return (inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF) &&
               inOut[pos].format == TensorFormat::kLINEAR;
    }
    if (pos == 1) { // Output
        return inOut[pos].type == inOut[0].type && inOut[pos].format == TensorFormat::kLINEAR;
    }
    return false;
}

void Col2ImPlugin::configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbInputs, const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept {
}

size_t Col2ImPlugin::getWorkspaceSize(const PluginTensorDesc* inputs, int32_t nbInputs, const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept {
    return 0;
}

int32_t Col2ImPlugin::enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept {
    int n = inputDesc[0].dims.d[0];
    int c_col = inputDesc[0].dims.d[1];
    int l = inputDesc[0].dims.d[2];
    
    int c_im = outputDesc[0].dims.d[1];
    int h_im = outputDesc[0].dims.d[2];
    int w_im = outputDesc[0].dims.d[3];
    
    size_t outputSize = n * c_im * h_im * w_im * (inputDesc[0].type == DataType::kHALF ? sizeof(half) : sizeof(float));
    cudaMemsetAsync(outputs[0], 0, outputSize, stream);
    
    int total_threads = n * c_col * l;
    int threads = 256;
    int blocks = (total_threads + threads - 1) / threads;
    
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
    
    return 0;
}

DataType Col2ImPlugin::getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept {
    return inputTypes[0];
}

const char* Col2ImPlugin::getPluginType() const noexcept { return "MivoloCol2Im"; }
const char* Col2ImPlugin::getPluginVersion() const noexcept { return "1"; }
int32_t Col2ImPlugin::getNbOutputs() const noexcept { return 1; }
int32_t Col2ImPlugin::initialize() noexcept { return 0; }
void Col2ImPlugin::terminate() noexcept {}

size_t Col2ImPlugin::getSerializationSize() const noexcept {
    return sizeof(int) * (mOutputSize.size() + 1) +
           sizeof(int) * (mKernelSize.size() + 1) +
           sizeof(int) * (mDilations.size() + 1) +
           sizeof(int) * (mPads.size() + 1) +
           sizeof(int) * (mStrides.size() + 1);
}

void Col2ImPlugin::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    writeVector(d, mOutputSize);
    writeVector(d, mKernelSize);
    writeVector(d, mDilations);
    writeVector(d, mPads);
    writeVector(d, mStrides);
}

void Col2ImPlugin::destroy() noexcept { delete this; }

void Col2ImPlugin::setPluginNamespace(const char* pluginNamespace) noexcept { mNamespace = pluginNamespace; }
const char* Col2ImPlugin::getPluginNamespace() const noexcept { return mNamespace.c_str(); }
