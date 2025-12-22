#include "postprocess.h"
#include "preprocess.h"
#include "trt_runner.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <sstream>

struct CliOptions {
    std::string engine_path;
    std::string image_path;
    BoundingBox face_box;
    BoundingBox body_box;
    std::string output_path;
    bool has_output{false};
};

std::string usage() {
    return "Usage: mivolo_trt --engine ENGINE.plan --image IMAGE.jpg "
           "--face x1 y1 x2 y2 --body x1 y1 x2 y2 [--output result.json]";
}

BoundingBox parse_box(char** argv, int start) {
    BoundingBox box;
    box.x1 = std::stoi(argv[start]);
    box.y1 = std::stoi(argv[start + 1]);
    box.x2 = std::stoi(argv[start + 2]);
    box.y2 = std::stoi(argv[start + 3]);
    return box;
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--engine" && i + 1 < argc) {
            opts.engine_path = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            opts.image_path = argv[++i];
        } else if (arg == "--face" && i + 4 < argc) {
            opts.face_box = parse_box(argv, i + 1);
            i += 4;
        } else if (arg == "--body" && i + 4 < argc) {
            opts.body_box = parse_box(argv, i + 1);
            i += 4;
        } else if (arg == "--output" && i + 1 < argc) {
            opts.output_path = argv[++i];
            opts.has_output = true;
        } else if (arg == "--help") {
            std::cout << usage() << std::endl;
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown or incomplete argument: " + arg);
        }
    }
    if (opts.engine_path.empty() || opts.image_path.empty() || !opts.face_box.is_valid() || !opts.body_box.is_valid()) {
        throw std::runtime_error("Missing required arguments.\n" + usage());
    }
    return opts;
}

void write_json(const PredictionResult& result, const std::string& path) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + path);
    }
    out << "{\n";
    out << "  \"age\": " << result.age << ",\n";
    out << "  \"gender_label\": \"" << result.gender_label << "\",\n";
    out << "  \"gender_probability\": " << result.gender_probability << "\n";
    out << "}\n";
}

int main(int argc, char** argv) {
    try {
        CliOptions opts = parse_args(argc, argv);
        if (!std::filesystem::exists(opts.engine_path)) {
            throw std::runtime_error("Engine file not found: " + opts.engine_path);
        }
        cv::Mat image = cv::imread(opts.image_path);
        if (image.empty()) {
            throw std::runtime_error("Failed to load image: " + opts.image_path);
        }

        ImageProcessorConfig proc_cfg;
        auto face_tensor = preprocess_crop(image, opts.face_box, proc_cfg);
        auto body_tensor = preprocess_crop(image, opts.body_box, proc_cfg);
        auto input_tensor = stack_face_body(face_tensor, body_tensor);

        TrtRunner runner(opts.engine_path);
        auto logits = runner.infer(input_tensor, 1);

        PostprocessConfig post_cfg;
        auto prediction = postprocess_logits(logits, post_cfg);

        std::cout << "Predicted age: " << prediction.age << "\n";
        std::cout << "Predicted gender: " << prediction.gender_label << " (" << prediction.gender_probability * 100.0f << "%)\n";

        if (opts.has_output) {
            write_json(prediction, opts.output_path);
            std::cout << "Saved result to " << opts.output_path << std::endl;
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
