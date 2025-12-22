#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <string>
#include <vector>

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

class TrtRunner {
public:
    TrtRunner(const std::string& engine_path, std::string input_name = "concat_input", std::string output_name = "logits");
    ~TrtRunner();

    std::vector<float> infer(const std::vector<float>& input, int batch_size);
    int channel_count() const { return channel_count_; }
    int input_height() const { return height_; }
    int input_width() const { return width_; }
    const nvinfer1::Dims& input_dims() const { return input_dims_; }
    const nvinfer1::Dims& output_dims() const { return output_dims_; }

private:
    void allocate_workspace(size_t input_bytes, size_t output_bytes);
    void destroy();

    TrtLogger logger_;
    nvinfer1::IRuntime* runtime_{nullptr};
    nvinfer1::ICudaEngine* engine_{nullptr};
    nvinfer1::IExecutionContext* context_{nullptr};
    cudaStream_t stream_{};

    void* device_input_{nullptr};
    void* device_output_{nullptr};
    nvinfer1::Dims input_dims_;
    nvinfer1::Dims output_dims_;
    nvinfer1::DataType input_type_{nvinfer1::DataType::kFLOAT};
    nvinfer1::DataType output_type_{nvinfer1::DataType::kFLOAT};
    size_t input_allocation_{0};
    size_t output_allocation_{0};
    int channel_count_{0};
    int height_{0};
    int width_{0};
    std::string input_name_;
    std::string output_name_;
};
