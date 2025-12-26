#include "trt_runner.h"
#include "preprocess.h" // 假设你有这个
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <chrono>
#include <iostream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <opencv2/opencv.hpp>
#include <cstring> // for memcpy

// 补全 BenchmarkOptions 结构体
// struct BoundingBox { // 假设你需要这个简单的结构体
//     int x1, y1, x2, y2;
//     bool is_valid() const { return x2 > x1 && y2 > y1; }
// };

struct BenchmarkOptions {
    std::string engine_path;
    std::string image_path;
    BoundingBox face_box{0,0,0,0};
    BoundingBox body_box{0,0,0,0};
    int batch_size{1};
    int warmup_iters{10};
    int measure_iters{50};
};

// 补全 parse_args 函数
BenchmarkOptions parse_args(int argc, char** argv) {
    BenchmarkOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--engine" && i + 1 < argc) opts.engine_path = argv[++i];
        else if (arg == "--image" && i + 1 < argc) opts.image_path = argv[++i];
        else if (arg == "--batch" && i + 1 < argc) opts.batch_size = std::stoi(argv[++i]);
        else if (arg == "--warmup" && i + 1 < argc) opts.warmup_iters = std::stoi(argv[++i]);
        else if (arg == "--iters" && i + 1 < argc) opts.measure_iters = std::stoi(argv[++i]);
        // 简化的 box 解析，防止编译不过，如需完整逻辑请把之前的逻辑贴回来
        else if (arg == "--face" && i + 4 < argc) {
             opts.face_box = {std::stoi(argv[i+1]), std::stoi(argv[i+2]), std::stoi(argv[i+3]), std::stoi(argv[i+4])}; i+=4;
        }
    }
    if (opts.engine_path.empty()) throw std::runtime_error("Missing --engine");
    return opts;
}

// 修复：安全的 float 转 half (Host端)
std::vector<uint16_t> float_to_half_cpu(const std::vector<float>& input) {
    std::vector<uint16_t> output(input.size());
    for(size_t i=0; i<input.size(); ++i) {
        __half h = __float2half(input[i]);
        // 修复：不要用 .x，直接内存拷贝
        std::memcpy(&output[i], &h, sizeof(uint16_t));
    }
    return output;
}

int main(int argc, char** argv) {
    try {
        BenchmarkOptions opts = parse_args(argc, argv);
        TrtRunner runner(opts.engine_path);
        
        std::cout << "Model loaded. Batch size: " << opts.batch_size << std::endl;

        // 1. === 数据准备阶段 ===
        size_t single_vol = runner.input_volume();
        std::vector<float> single_sample_float(single_vol, 0.5f); 

        // 2. 扩展 Batch 数据
        size_t total_elements = single_vol * opts.batch_size;
        size_t total_bytes_fp32 = total_elements * sizeof(float);
        size_t total_bytes_fp16 = total_elements * sizeof(uint16_t);
        
        // 3. 准备 Pinned Memory
        void* h_pinned_input = nullptr;
        size_t active_bytes = runner.input_is_fp16() ? total_bytes_fp16 : total_bytes_fp32;
        
        cudaMallocHost(&h_pinned_input, active_bytes); 

        // 填充数据
        if (runner.input_is_fp16()) {
            std::cout << "Preparing FP16 input data..." << std::endl;
            std::vector<uint16_t> half_data = float_to_half_cpu(single_sample_float);
            uint16_t* ptr = static_cast<uint16_t*>(h_pinned_input);
            for(int b=0; b<opts.batch_size; ++b) {
                std::memcpy(ptr + b * single_vol, half_data.data(), single_vol * sizeof(uint16_t));
            }
        } else {
            std::cout << "Preparing FP32 input data..." << std::endl;
            float* ptr = static_cast<float*>(h_pinned_input);
            for(int b=0; b<opts.batch_size; ++b) {
                std::memcpy(ptr + b * single_vol, single_sample_float.data(), single_vol * sizeof(float));
            }
        }

        // 4. 准备 GPU 内存
        runner.ensure_gpu_memory(opts.batch_size);
        runner.copy_to_device(h_pinned_input, active_bytes); // 预先拷贝
        runner.synchronize();

        std::cout << "Starting Warmup..." << std::endl;
        for(int i=0; i<opts.warmup_iters; ++i) {
            runner.infer_async(opts.batch_size);
        }
        runner.synchronize();

        std::cout << "Benchmarking pure compute..." << std::endl;
        
        using Clock = std::chrono::high_resolution_clock;
        auto t_start = Clock::now();

        for(int i=0; i<opts.measure_iters; ++i) {
            runner.infer_async(opts.batch_size);
        }
        runner.synchronize();
        
        auto t_end = Clock::now();

        double total_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        double fps = (double)opts.measure_iters * opts.batch_size / (total_time_ms / 1000.0);

        std::cout << "Throughput: " << fps << " FPS" << std::endl;
        std::cout << "Average time: " << total_time_ms / opts.measure_iters << " ms" << std::endl;
        std::cout << "Average time per image: " << total_time_ms / opts.measure_iters / opts.batch_size << " ms" << std::endl;

        cudaFreeHost(h_pinned_input);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    return 0;
}