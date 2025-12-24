#include "postprocess.h"
#include "preprocess.h"
#include "trt_runner.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

using Clock = std::chrono::high_resolution_clock;

struct BenchmarkOptions {
    std::string engine_path;
    std::string image_path;
    BoundingBox face_box;
    BoundingBox body_box;
    int batch_size{1};
    int warmup_iters{10};
    int measure_iters{50};
    bool with_persons{true};
    bool disable_faces{false};
};

BenchmarkOptions parse_args(int argc, char** argv) {
    BenchmarkOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--engine" && i + 1 < argc) {
            opts.engine_path = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            opts.image_path = argv[++i];
        } else if (arg == "--face" && i + 4 < argc) {
            opts.face_box = {std::stoi(argv[i + 1]), std::stoi(argv[i + 2]), std::stoi(argv[i + 3]), std::stoi(argv[i + 4])};
            i += 4;
        } else if (arg == "--body" && i + 4 < argc) {
            opts.body_box = {std::stoi(argv[i + 1]), std::stoi(argv[i + 2]), std::stoi(argv[i + 3]), std::stoi(argv[i + 4])};
            i += 4;
        } else if (arg == "--batch" && i + 1 < argc) {
            opts.batch_size = std::stoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            opts.warmup_iters = std::stoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            opts.measure_iters = std::stoi(argv[++i]);
        } else if (arg == "--with-persons") {
            opts.with_persons = true;
        } else if (arg == "--without-persons") {
            opts.with_persons = false;
        } else if (arg == "--disable-faces") {
            opts.disable_faces = true;
        } else if (arg == "--enable-faces") {
            opts.disable_faces = false;
        } else if (arg == "--help") {
            std::cout << "Usage: mivolo_benchmark --engine ENGINE.plan --image IMAGE.jpg "
                      << "--face x1 y1 x2 y2 --body x1 y1 x2 y2 "
                      << "[--batch N] [--warmup W] [--iters M] [--without-persons] [--disable-faces]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    if (opts.engine_path.empty() || opts.image_path.empty() || !opts.face_box.is_valid() || !opts.body_box.is_valid()) {
        throw std::runtime_error("Missing required arguments.\n");
    }
    if (opts.batch_size <= 0 || opts.measure_iters <= 0) {
        throw std::runtime_error("Batch size and iterations must be positive.");
    }
    return opts;
}

double percentile(std::vector<double> values, double ratio) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    size_t idx = static_cast<size_t>(std::ceil(ratio * values.size())) - 1;
    if (idx >= values.size()) {
        idx = values.size() - 1;
    }
    return values[idx];
}

int main(int argc, char** argv) {
    try {
        BenchmarkOptions opts = parse_args(argc, argv);
        TrtRunner runner(opts.engine_path);
        ImageProcessorConfig cfg;
        cfg.input_height = runner.input_height();
        cfg.input_width = runner.input_width();
        BranchUsage usage;
        if (runner.channel_count() != 3 && runner.channel_count() != 6) {
            throw std::runtime_error("Unsupported input channel count: " + std::to_string(runner.channel_count()));
        }
        usage.with_persons_model = runner.channel_count() > 3;
        usage.use_person_crops = usage.with_persons_model && opts.with_persons;
        usage.use_face_crops = !opts.disable_faces || !usage.with_persons_model;
        if (!usage.with_persons_model && opts.disable_faces) {
            throw std::runtime_error("disable-faces is not supported for face-only models.");
        }
        if (opts.disable_faces && !usage.use_person_crops) {
            throw std::runtime_error("Cannot disable faces when person crops are also disabled.");
        }
        PostprocessConfig post_cfg;

        cv::Mat base_image = cv::imread(opts.image_path);
        if (base_image.empty()) {
            throw std::runtime_error("Failed to load image: " + opts.image_path);
        }

        std::vector<double> latencies;
        std::vector<double> preprocess_times;
        std::vector<double> inference_times;
        std::vector<double> postprocess_times;
        latencies.reserve(opts.measure_iters);

        auto run_iteration = [&](bool record) {
            auto t0 = Clock::now();
            std::vector<float> batched_input;
            batched_input.reserve(
                static_cast<size_t>(opts.batch_size) * runner.channel_count() * cfg.input_height * cfg.input_width);
            for (int b = 0; b < opts.batch_size; ++b) {
                auto tensor = preprocess_sample_from_image(base_image, opts.face_box, opts.body_box, cfg, usage);
                batched_input.insert(batched_input.end(), tensor.begin(), tensor.end());
            }
            auto t1 = Clock::now();
            auto logits = runner.infer(batched_input, opts.batch_size);
            auto t2 = Clock::now();
            size_t stride = logits.size() / opts.batch_size;
            for (int i = 0; i < opts.batch_size; ++i) {
                std::vector<float> sample_logits(logits.begin() + i * stride, logits.begin() + (i + 1) * stride);
                (void)postprocess_logits(sample_logits, post_cfg);
            }
            auto t3 = Clock::now();

            if (record) {
                double pre_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double inf_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                double post_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                double total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
                preprocess_times.push_back(pre_ms);
                inference_times.push_back(inf_ms);
                postprocess_times.push_back(post_ms);
                latencies.push_back(total_ms);
            }
        };

        for (int i = 0; i < opts.warmup_iters; ++i) {
            run_iteration(false);
        }
        for (int i = 0; i < opts.measure_iters; ++i) {
            run_iteration(true);
        }

        double total_samples = static_cast<double>(opts.measure_iters) * opts.batch_size;
        double total_time_ms = std::accumulate(latencies.begin(), latencies.end(), 0.0);
        double fps = total_samples / (total_time_ms / 1000.0);

        auto avg = [](const std::vector<double>& vec) {
            if (vec.empty()) {
                return 0.0;
            }
            double sum = std::accumulate(vec.begin(), vec.end(), 0.0);
            return sum / vec.size();
        };

        std::cout << "Benchmark completed (" << opts.measure_iters << " iters, batch " << opts.batch_size << ")\n";
        std::cout << "Latency P90: " << percentile(latencies, 0.90) << " ms\n";
        std::cout << "Throughput: " << fps << " FPS\n";
        std::cout << "Preprocess avg: " << avg(preprocess_times) << " ms\n";
        std::cout << "MiVOLO inference avg: " << avg(inference_times) << " ms\n";
        std::cout << "Postprocess avg: " << avg(postprocess_times) << " ms\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
