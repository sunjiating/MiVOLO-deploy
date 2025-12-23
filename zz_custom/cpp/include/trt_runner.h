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
    explicit TrtRunner(const std::string& engine_path);
    ~TrtRunner();

    std::vector<float> infer(const std::vector<float>& input, int batch_size);
    int channel_count() const { return channel_count_; }
    int input_height() const { return height_; }
    int input_width() const { return width_; }
    int output_features() const { return output_features_; }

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
    int output_features_{0};
    const std::string input_name_{"concat_input"};
    const std::string output_name_{"logits"};
};
