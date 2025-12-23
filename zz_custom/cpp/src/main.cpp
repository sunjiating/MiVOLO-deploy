#include "dataset.h"
#include "postprocess.h"
#include "preprocess.h"
#include "trt_runner.h"

#include <array>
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
    bool face_specified{false};
    bool body_specified{false};
    std::string list_path;
    std::string output_path;
    bool has_output{false};
    int batch_size{1};
    bool with_persons{true};
    bool disable_faces{false};
    bool only_age{false};
    float min_age{0.0f};
    float max_age{122.0f};
    float avg_age{61.0f};
    std::array<std::string, 2> gender_labels{"male", "female"};
};

std::string usage() {
    return "Usage:\n"
           "  Single: mivolo_trt --engine ENGINE.plan --image IMAGE.jpg --face x1 y1 x2 y2 --body x1 y1 x2 y2 "
           "[--batch N] [--output file]\n"
           "  List:   mivolo_trt --engine ENGINE.plan --list samples.txt [--batch N] [--output file]\n"
           "  Common optional flags: --with-persons/--without-persons --disable-faces --min-age --max-age "
           "--avg-age --only-age --gender-labels male female";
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
            opts.face_specified = true;
            i += 4;
        } else if (arg == "--body" && i + 4 < argc) {
            opts.body_box = parse_box(argv, i + 1);
            opts.body_specified = true;
            i += 4;
        } else if (arg == "--list" && i + 1 < argc) {
            opts.list_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            opts.output_path = argv[++i];
            opts.has_output = true;
        } else if (arg == "--batch" && i + 1 < argc) {
            opts.batch_size = std::stoi(argv[++i]);
        } else if (arg == "--with-persons") {
            opts.with_persons = true;
        } else if (arg == "--without-persons") {
            opts.with_persons = false;
        } else if (arg == "--disable-faces") {
            opts.disable_faces = true;
        } else if (arg == "--enable-faces") {
            opts.disable_faces = false;
        } else if (arg == "--only-age") {
            opts.only_age = true;
        } else if (arg == "--min-age" && i + 1 < argc) {
            opts.min_age = std::stof(argv[++i]);
        } else if (arg == "--max-age" && i + 1 < argc) {
            opts.max_age = std::stof(argv[++i]);
        } else if (arg == "--avg-age" && i + 1 < argc) {
            opts.avg_age = std::stof(argv[++i]);
        } else if (arg == "--gender-labels" && i + 2 < argc) {
            opts.gender_labels[0] = argv[++i];
            opts.gender_labels[1] = argv[++i];
        } else if (arg == "--help") {
            std::cout << usage() << std::endl;
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown or incomplete argument: " + arg);
        }
    }
    if (opts.engine_path.empty()) {
        throw std::runtime_error("Missing --engine argument.\n" + usage());
    }
    bool use_list = !opts.list_path.empty();
    if (use_list && (!opts.image_path.empty() || opts.face_box.is_valid() || opts.body_box.is_valid())) {
        std::cerr << "Warning: --list provided, ignoring --image/--face/--body arguments.\n";
    }
    if (opts.batch_size <= 0) {
        throw std::runtime_error("--batch must be a positive integer.");
    }
    if (!use_list && opts.image_path.empty()) {
        throw std::runtime_error("Missing --image argument.\n" + usage());
    }
    return opts;
}

void write_json(const std::vector<PredictionResult>& results, const std::vector<SampleEntry>& entries, const std::string& path) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + path);
    }
    out << "[\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& res = results[i];
        out << "  {\n";
        out << "    \"image\": \"" << entries[i].image_path << "\",\n";
        out << "    \"age\": " << res.age << ",\n";
        out << "    \"gender_label\": ";
        if (res.has_gender) {
            out << "\"" << res.gender_label << "\"";
        } else {
            out << "null";
        }
        out << ",\n";
        out << "    \"gender_probability\": ";
        if (res.has_gender) {
            out << res.gender_probability;
        } else {
            out << "null";
        }
        out << "\n";
        out << "  }";
        if (i + 1 != results.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << "]\n";
}

int main(int argc, char** argv) {
    try {
        CliOptions opts = parse_args(argc, argv);
        if (!std::filesystem::exists(opts.engine_path)) {
            throw std::runtime_error("Engine file not found: " + opts.engine_path);
        }

        TrtRunner runner(opts.engine_path);
        ImageProcessorConfig proc_cfg;
        proc_cfg.input_height = runner.input_height();
        proc_cfg.input_width = runner.input_width();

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

        std::vector<SampleEntry> entries;
        if (!opts.list_path.empty()) {
            entries = load_sample_list(opts.list_path);
        } else {
            entries.push_back({opts.image_path, opts.face_box, opts.body_box});
        }
        if (entries.empty()) {
            throw std::runtime_error("No samples to process.");
        }

        PostprocessConfig post_cfg;
        post_cfg.min_age = opts.min_age;
        post_cfg.max_age = opts.max_age;
        post_cfg.avg_age = opts.avg_age;
        post_cfg.only_age = opts.only_age || (runner.output_features() == 1);
        post_cfg.gender_labels = opts.gender_labels;

        std::vector<PredictionResult> predictions;
        std::vector<SampleEntry> ordered_entries;
        const int target_batch = std::max(1, opts.batch_size);
        size_t index = 0;

        while (index < entries.size()) {
            size_t current_batch = std::min(static_cast<size_t>(target_batch), entries.size() - index);
            std::vector<float> batched_input;
            batched_input.reserve(
                current_batch * runner.channel_count() * proc_cfg.input_height * proc_cfg.input_width);
            for (size_t j = 0; j < current_batch; ++j) {
                const auto& entry = entries[index + j];
                auto tensor = preprocess_sample(entry, proc_cfg, usage);
                batched_input.insert(batched_input.end(), tensor.begin(), tensor.end());
                ordered_entries.push_back(entry);
            }

            auto logits = runner.infer(batched_input, static_cast<int>(current_batch));
            size_t stride = logits.size() / current_batch;
            for (size_t j = 0; j < current_batch; ++j) {
                std::vector<float> sample_logits(logits.begin() + j * stride, logits.begin() + (j + 1) * stride);
                PostprocessConfig cfg = post_cfg;
                if (!cfg.only_age && stride < 2) {
                    cfg.only_age = true;
                }
                auto result = postprocess_logits(sample_logits, cfg);
                predictions.push_back(result);
                const auto& entry = entries[index + j];
                std::cout << "[" << entry.image_path << "] age: " << result.age;
                if (result.has_gender) {
                    std::cout << ", gender: " << result.gender_label << " (" << result.gender_probability * 100.0f << "%)";
                } else {
                    std::cout << ", gender: N/A";
                }
                std::cout << "\n";
            }
            index += current_batch;
        }

        if (opts.has_output) {
            write_json(predictions, ordered_entries, opts.output_path);
            std::cout << "Saved results to " << opts.output_path << std::endl;
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
