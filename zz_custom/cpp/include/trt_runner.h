#pragma once

#include <cuda_runtime_api.h>
#include <NvInfer.h>
#include <memory>
#include <string>
#include <vector>
#include <iostream>

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

class TrtRunner {
public:
    explicit TrtRunner(const std::string& engine_path);
    ~TrtRunner();

    // --- 原始接口 ---
    std::vector<float> infer(const std::vector<float>& input, int batch_size);

    // --- 高性能 Benchmark 接口 ---
    void ensure_gpu_memory(int batch_size);
    void copy_to_device(const void* host_data, size_t size_bytes);
    bool infer_async(int batch_size);
    void synchronize();
    bool input_is_fp16() const;

    // Getters
    int channel_count() const { return channel_count_; }
    int input_height() const { return height_; }
    int input_width() const { return width_; }
    size_t input_volume() const { return static_cast<size_t>(channel_count_) * height_ * width_; }

private:
    void destroy();
    // 之前缺失的声明补回来
    void allocate_workspace(size_t input_bytes, size_t output_bytes);

    TrtLogger logger_;
    nvinfer1::IRuntime* runtime_{nullptr};
    nvinfer1::ICudaEngine* engine_{nullptr};
    nvinfer1::IExecutionContext* context_{nullptr};
    cudaStream_t stream_{nullptr};

    void* device_input_{nullptr};
    void* device_output_{nullptr};
    size_t input_allocation_{0};
    size_t output_allocation_{0};

    std::string input_name_ = "input";
    std::string output_name_ = "output"; 
    
    nvinfer1::Dims input_dims_;
    nvinfer1::Dims output_dims_;
    nvinfer1::DataType input_type_;
    nvinfer1::DataType output_type_;

    int channel_count_{0};
    int height_{0};
    int width_{0};
    int output_features_{0};
};