#include "trt_runner.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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
        case nvinfer1::DataType::kFLOAT:
            return 4;
        case nvinfer1::DataType::kHALF:
            return 2;
        case nvinfer1::DataType::kINT32:
            return 4;
        case nvinfer1::DataType::kINT8:
            return 1;
        default:
            throw std::runtime_error("Unsupported TensorRT data type");
    }
}

size_t volume(const nvinfer1::Dims& dims) {
    size_t vol = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        vol *= static_cast<size_t>(dims.d[i]);
    }
    return vol;
}

uint16_t encode_half(__half h) {
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

__half decode_half(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(uint16_t));
    return h;
}

std::vector<uint16_t> to_half(const std::vector<float>& input) {
    std::vector<uint16_t> half(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        half[i] = encode_half(__float2half(input[i]));
    }
    return half;
}

std::vector<float> from_half(const std::vector<uint16_t>& input) {
    std::vector<float> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = __half2float(decode_half(input[i]));
    }
    return output;
}

}  // namespace

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) {
        std::cerr << "[TensorRT] " << msg << std::endl;
    }
}

TrtRunner::TrtRunner(const std::string& engine_path) {
    auto engine_data = load_file(engine_path);
    runtime_ = nvinfer1::createInferRuntime(logger_);
    if (!runtime_) {
        throw std::runtime_error("Failed to create TensorRT runtime");
    }
    engine_ = runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size());
    if (!engine_) {
        throw std::runtime_error("Failed to deserialize TensorRT engine");
    }
    context_ = engine_->createExecutionContext();
    if (!context_) {
        throw std::runtime_error("Failed to create TensorRT execution context");
    }

    input_type_ = engine_->getTensorDataType(input_name_.c_str());
    output_type_ = engine_->getTensorDataType(output_name_.c_str());

    input_dims_ = engine_->getTensorShape(input_name_.c_str());
    output_dims_ = engine_->getTensorShape(output_name_.c_str());

    if (input_dims_.nbDims != 4) {
        throw std::runtime_error("Unexpected input rank in TensorRT engine");
    }
    channel_count_ = input_dims_.d[1];
    height_ = input_dims_.d[2];
    width_ = input_dims_.d[3];

    nvinfer1::Dims sample_dims = input_dims_;
    if (sample_dims.d[0] < 0) {
        sample_dims.d[0] = 1;
    }
    if (!context_->setInputShape(input_name_.c_str(), sample_dims)) {
        throw std::runtime_error("Failed to set initial input shape");
    }
    auto resolved_output = context_->getTensorShape(output_name_.c_str());
    size_t total_output = volume(resolved_output);
    if (sample_dims.d[0] <= 0) {
        throw std::runtime_error("Invalid batch dimension in TensorRT engine");
    }
    output_features_ = static_cast<int>(total_output / sample_dims.d[0]);
    if (output_features_ == 0) {
        output_features_ = 1;
    }

    check_cuda(cudaStreamCreate(&stream_), "Failed to create CUDA stream");
}

TrtRunner::~TrtRunner() {
    destroy();
}

void TrtRunner::destroy() {
    if (device_input_) {
        cudaFree(device_input_);
        device_input_ = nullptr;
    }
    if (device_output_) {
        cudaFree(device_output_);
        device_output_ = nullptr;
    }
    delete context_;
    context_ = nullptr;
    delete engine_;
    engine_ = nullptr;
    delete runtime_;
    runtime_ = nullptr;
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void TrtRunner::allocate_workspace(size_t input_bytes, size_t output_bytes) {
    if (input_bytes > input_allocation_) {
        if (device_input_) {
            cudaFree(device_input_);
        }
        check_cuda(cudaMalloc(&device_input_, input_bytes), "cudaMalloc input failed");
        input_allocation_ = input_bytes;
    }
    if (output_bytes > output_allocation_) {
        if (device_output_) {
            cudaFree(device_output_);
        }
        check_cuda(cudaMalloc(&device_output_, output_bytes), "cudaMalloc output failed");
        output_allocation_ = output_bytes;
    }
}

std::vector<float> TrtRunner::infer(const std::vector<float>& input, int batch_size) {
    nvinfer1::Dims dims = input_dims_;
    dims.d[0] = batch_size;
    if (!context_->setInputShape(input_name_.c_str(), dims)) {
        throw std::runtime_error("Failed to set input shape");
    }
    auto actual_output_dims = context_->getTensorShape(output_name_.c_str());

    size_t input_elems = volume(dims);
    size_t output_elems = volume(actual_output_dims);
    size_t expected_input = static_cast<size_t>(batch_size) * channel_count_ * height_ * width_;
    if (input.size() != expected_input) {
        throw std::runtime_error("Input vector size mismatch with expected tensor shape");
    }

    size_t input_bytes = input_elems * element_size(input_type_);
    size_t output_bytes = output_elems * element_size(output_type_);
    allocate_workspace(input_bytes, output_bytes);

    std::vector<uint16_t> input_half;
    const void* host_input_ptr = nullptr;

    if (input_type_ == nvinfer1::DataType::kHALF) {
        input_half = to_half(input);
        host_input_ptr = input_half.data();
    } else if (input_type_ == nvinfer1::DataType::kFLOAT) {
        host_input_ptr = input.data();
    } else {
        throw std::runtime_error("Unsupported input data type in TensorRT engine");
    }

    check_cuda(cudaMemcpyAsync(device_input_, host_input_ptr, input_bytes, cudaMemcpyHostToDevice, stream_), "H2D copy failed");

    if (!context_->setTensorAddress(input_name_.c_str(), device_input_)) {
        throw std::runtime_error("Failed to set input tensor address");
    }
    if (!context_->setTensorAddress(output_name_.c_str(), device_output_)) {
        throw std::runtime_error("Failed to set output tensor address");
    }

    if (!context_->enqueueV3(stream_)) {
        throw std::runtime_error("TensorRT enqueue failed");
    }

    std::vector<uint16_t> output_half;
    std::vector<float> output_float(output_elems);
    void* host_output_ptr = nullptr;

    if (output_type_ == nvinfer1::DataType::kHALF) {
        output_half.resize(output_elems);
        host_output_ptr = output_half.data();
    } else if (output_type_ == nvinfer1::DataType::kFLOAT) {
        host_output_ptr = output_float.data();
    } else {
        throw std::runtime_error("Unsupported output data type in TensorRT engine");
    }

    check_cuda(cudaMemcpyAsync(host_output_ptr, device_output_, output_bytes, cudaMemcpyDeviceToHost, stream_), "D2H copy failed");
    check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize failed");

    if (output_type_ == nvinfer1::DataType::kHALF) {
        output_float = from_half(output_half);
    }
    return output_float;
}
