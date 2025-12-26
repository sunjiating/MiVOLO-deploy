#include "trt_runner.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

// --- 辅助函数定义区 (匿名命名空间) ---
namespace {

void check_cuda(cudaError_t status, const char* message) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
    }
}

std::vector<char> load_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open engine file: " + path);
    }
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    file.read(buffer.data(), size);
    return buffer;
}

size_t element_size(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF: return 2;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kINT8: return 1;
        default: return 4;
    }
}

size_t volume(const nvinfer1::Dims& dims) {
    size_t vol = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        vol *= static_cast<size_t>(dims.d[i]);
    }
    return vol;
}

// 修复：安全的 float 转 half 辅助函数 (Host端)
uint16_t float2half_bits(float f) {
    __half h = __float2half(f);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

float half2float_bits(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(uint16_t));
    return __half2float(h);
}

std::vector<uint16_t> to_half(const std::vector<float>& input) {
    std::vector<uint16_t> half(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        half[i] = float2half_bits(input[i]);
    }
    return half;
}

std::vector<float> from_half(const std::vector<uint16_t>& input) {
    std::vector<float> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = half2float_bits(input[i]);
    }
    return output;
}

}  // namespace

// --- 类实现 ---

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kERROR) {
        std::cerr << "[TensorRT] " << msg << std::endl;
    }
}

TrtRunner::TrtRunner(const std::string& engine_path) {
    auto engine_data = load_file(engine_path);
    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (!runtime_) throw std::runtime_error("Failed to create runtime");
    
    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size());
    if (!engine_) throw std::runtime_error("Failed to deserialize engine");
    
    context_ = engine_->createExecutionContext();
    if (!context_) throw std::runtime_error("Failed to create context");

    // === 修复开始：自动获取输入输出名称 ===
    bool found_input = false;
    bool found_output = false;

    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            input_name_ = name;
            found_input = true;
            std::cout << "[Info] Found Input Tensor: " << input_name_ << std::endl;
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            output_name_ = name; // 假设只有一个输出，如果有多个需要额外逻辑
            found_output = true;
            std::cout << "[Info] Found Output Tensor: " << output_name_ << std::endl;
        }
    }

    if (!found_input || !found_output) {
        throw std::runtime_error("Could not automatically find input/output tensors");
    }
    // === 修复结束 ===

    input_type_ = engine_->getTensorDataType(input_name_.c_str());
    output_type_ = engine_->getTensorDataType(output_name_.c_str());

    input_dims_ = engine_->getTensorShape(input_name_.c_str());
    output_dims_ = engine_->getTensorShape(output_name_.c_str());

    channel_count_ = input_dims_.d[1];
    height_ = input_dims_.d[2];
    width_ = input_dims_.d[3];

    check_cuda(cudaStreamCreate(&stream_), "Failed to create stream");
}

TrtRunner::~TrtRunner() {
    destroy();
}

void TrtRunner::destroy() {
    if (device_input_) cudaFree(device_input_);
    if (device_output_) cudaFree(device_output_);
    delete context_;
    delete engine_;
    delete runtime_;
    if (stream_) cudaStreamDestroy(stream_);
}

void TrtRunner::allocate_workspace(size_t input_bytes, size_t output_bytes) {
    if (input_bytes > input_allocation_) {
        if (device_input_) cudaFree(device_input_);
        check_cuda(cudaMalloc(&device_input_, input_bytes), "Malloc input");
        input_allocation_ = input_bytes;
    }
    if (output_bytes > output_allocation_) {
        if (device_output_) cudaFree(device_output_);
        check_cuda(cudaMalloc(&device_output_, output_bytes), "Malloc output");
        output_allocation_ = output_bytes;
    }
}

// === 新增的高性能接口实现 ===

bool TrtRunner::input_is_fp16() const {
    return input_type_ == nvinfer1::DataType::kHALF;
}

void TrtRunner::ensure_gpu_memory(int batch_size) {
    nvinfer1::Dims dims = input_dims_;
    dims.d[0] = batch_size;
    if (!context_->setInputShape(input_name_.c_str(), dims)) {
        throw std::runtime_error("Failed to set input shape");
    }

    // 这里需要用 volume 辅助函数
    size_t input_vol = volume(dims);
    auto out_dims = context_->getTensorShape(output_name_.c_str());
    size_t output_vol = volume(out_dims);

    // 这里需要用 element_size 辅助函数
    size_t input_bytes = input_vol * element_size(input_type_);
    size_t output_bytes = output_vol * element_size(output_type_);

    allocate_workspace(input_bytes, output_bytes);
}

void TrtRunner::copy_to_device(const void* host_data, size_t size_bytes) {
    check_cuda(cudaMemcpyAsync(device_input_, host_data, size_bytes, cudaMemcpyHostToDevice, stream_), "H2D Async");
}

bool TrtRunner::infer_async(int batch_size) {
    nvinfer1::Dims dims = input_dims_;
    dims.d[0] = batch_size;
    context_->setInputShape(input_name_.c_str(), dims);

    context_->setTensorAddress(input_name_.c_str(), device_input_);
    context_->setTensorAddress(output_name_.c_str(), device_output_);

    return context_->enqueueV3(stream_);
}

void TrtRunner::synchronize() {
    check_cuda(cudaStreamSynchronize(stream_), "Stream Sync");
}

// === 原始接口 (保留兼容) ===
std::vector<float> TrtRunner::infer(const std::vector<float>& input, int batch_size) {
    // 1. 设置 Shape
    nvinfer1::Dims dims = input_dims_;
    dims.d[0] = batch_size;
    context_->setInputShape(input_name_.c_str(), dims);
    
    // 2. 计算大小
    size_t input_elems = volume(dims);
    auto out_dims = context_->getTensorShape(output_name_.c_str());
    size_t output_elems = volume(out_dims);
    
    size_t input_bytes = input_elems * element_size(input_type_);
    size_t output_bytes = output_elems * element_size(output_type_);
    
    allocate_workspace(input_bytes, output_bytes);

    // 3. 准备输入 (CPU转FP16如果需要)
    const void* host_input_ptr = nullptr;
    std::vector<uint16_t> input_half_storage; 

    if (input_type_ == nvinfer1::DataType::kHALF) {
        input_half_storage = to_half(input);
        host_input_ptr = input_half_storage.data();
    } else {
        host_input_ptr = input.data();
    }

    // 4. H2D
    check_cuda(cudaMemcpyAsync(device_input_, host_input_ptr, input_bytes, cudaMemcpyHostToDevice, stream_), "H2D");

    // 5. Enqueue
    context_->setTensorAddress(input_name_.c_str(), device_input_);
    context_->setTensorAddress(output_name_.c_str(), device_output_);
    context_->enqueueV3(stream_);

    // 6. D2H
    std::vector<float> output_float(output_elems);
    std::vector<uint16_t> output_half(output_elems);
    void* host_output_ptr = (output_type_ == nvinfer1::DataType::kHALF) ? (void*)output_half.data() : (void*)output_float.data();

    check_cuda(cudaMemcpyAsync(host_output_ptr, device_output_, output_bytes, cudaMemcpyDeviceToHost, stream_), "D2H");
    check_cuda(cudaStreamSynchronize(stream_), "Sync");

    // 7. FP16转FP32如果需要
    if (output_type_ == nvinfer1::DataType::kHALF) {
        return from_half(output_half);
    }
    return output_float;
}