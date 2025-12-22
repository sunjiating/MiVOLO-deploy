#include "postprocess.h"
#include "preprocess.h"
#include "trt_runner.h"
#include "yolo_detector_trt.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct CliOptions {
    std::string yolo_engine;
    std::string mivolo_engine;
    std::string input_path;
    std::string json_dir;
    bool save_json{false};
    float conf_thresh{0.4f};
    float iou_thresh{0.5f};
};

struct CascadeSample {
    int face_index{-1};
    int person_index{-1};
    BoundingBox face_box{};
    BoundingBox body_box{};
};

std::string usage() {
    return "Usage: mivolo_trt --yolo-engine YOLO.plan --mivolo-engine MIVOLO.plan "
           "--input /path/to/image_or_dir [--json-dir output] [--conf 0.4] [--iou 0.5]";
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--yolo-engine" && i + 1 < argc) {
            opts.yolo_engine = argv[++i];
        } else if (arg == "--mivolo-engine" && i + 1 < argc) {
            opts.mivolo_engine = argv[++i];
        } else if (arg == "--input" && i + 1 < argc) {
            opts.input_path = argv[++i];
        } else if (arg == "--json-dir" && i + 1 < argc) {
            opts.json_dir = argv[++i];
            opts.save_json = true;
        } else if (arg == "--conf" && i + 1 < argc) {
            opts.conf_thresh = std::stof(argv[++i]);
        } else if (arg == "--iou" && i + 1 < argc) {
            opts.iou_thresh = std::stof(argv[++i]);
        } else if (arg == "--help") {
            std::cout << usage() << std::endl;
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown or incomplete argument: " + arg);
        }
    }
    if (opts.yolo_engine.empty() || opts.mivolo_engine.empty() || opts.input_path.empty()) {
        throw std::runtime_error("Missing required arguments.\n" + usage());
    }
    return opts;
}

std::vector<std::string> collect_images(const std::string& path) {
    std::vector<std::string> images;
    if (fs::is_regular_file(path)) {
        images.push_back(path);
        return images;
    }
    if (!fs::is_directory(path)) {
        throw std::runtime_error("Input path is neither a file nor a directory: " + path);
    }
    for (const auto& entry : fs::directory_iterator(path)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto ext = entry.path().extension().string();
        if (ext == ".jpg" || ext == ".png" || ext == ".jpeg" || ext == ".bmp" || ext == ".webp") {
            images.push_back(entry.path().string());
        }
    }
    std::sort(images.begin(), images.end());
    return images;
}

BoundingBox ensure_pixel_box(Detection& det, const cv::Size& image_size) {
    if (det.has_pixel_box) {
        det.pixel_box.x1 = std::clamp(det.pixel_box.x1, 0, image_size.width - 1);
        det.pixel_box.y1 = std::clamp(det.pixel_box.y1, 0, image_size.height - 1);
        det.pixel_box.x2 = std::clamp(det.pixel_box.x2, 0, image_size.width - 1);
        det.pixel_box.y2 = std::clamp(det.pixel_box.y2, 0, image_size.height - 1);
        return det.pixel_box;
    }
    BoundingBox box;
    box.x1 = std::clamp(static_cast<int>(std::floor(det.x1)), 0, image_size.width - 1);
    box.y1 = std::clamp(static_cast<int>(std::floor(det.y1)), 0, image_size.height - 1);
    box.x2 = std::clamp(static_cast<int>(std::ceil(det.x2)), 0, image_size.width - 1);
    box.y2 = std::clamp(static_cast<int>(std::ceil(det.y2)), 0, image_size.height - 1);
    det.pixel_box = box;
    det.has_pixel_box = box.is_valid();
    return det.pixel_box;
}

float assignment_score(const Detection& person, const Detection& face) {
    const float x1 = std::max(person.x1, face.x1);
    const float y1 = std::max(person.y1, face.y1);
    const float x2 = std::min(person.x2, face.x2);
    const float y2 = std::min(person.y2, face.y2);
    const float inter_w = std::max(0.0f, x2 - x1);
    const float inter_h = std::max(0.0f, y2 - y1);
    const float inter_area = inter_w * inter_h;
    const float person_area = std::max(0.0f, person.x2 - person.x1) * std::max(0.0f, person.y2 - person.y1);
    const float face_area = std::max(0.0f, face.x2 - face.x1) * std::max(0.0f, face.y2 - face.y1);
    if (person_area <= 0.0f || face_area <= 0.0f) {
        return 0.0f;
    }
    const float iou = inter_area / (person_area + face_area - inter_area + 1e-6f);
    const float overlap_face = inter_area / (face_area + 1e-6f);
    return 0.5f * (iou + overlap_face);
}

std::vector<int> assign_faces(const std::vector<Detection>& persons, const std::vector<Detection>& faces) {
    std::vector<int> assignments(faces.size(), -1);
    std::vector<bool> person_taken(persons.size(), false);
    for (size_t fi = 0; fi < faces.size(); ++fi) {
        float best_score = 0.0f;
        int best_idx = -1;
        for (size_t pi = 0; pi < persons.size(); ++pi) {
            if (person_taken[pi]) {
                continue;
            }
            float score = assignment_score(persons[pi], faces[fi]);
            if (score > best_score) {
                best_score = score;
                best_idx = static_cast<int>(pi);
            }
        }
        if (best_idx >= 0 && best_score > 1e-4f) {
            assignments[fi] = best_idx;
            person_taken[best_idx] = true;
        }
    }
    return assignments;
}

std::vector<CascadeSample> build_samples(std::vector<Detection>& persons, std::vector<Detection>& faces, const cv::Size& image_size) {
    std::vector<CascadeSample> samples;
    const auto assignments = assign_faces(persons, faces);
    std::vector<bool> person_used(persons.size(), false);

    for (size_t i = 0; i < faces.size(); ++i) {
        CascadeSample sample;
        sample.face_index = static_cast<int>(i);
        sample.face_box = ensure_pixel_box(faces[i], image_size);
        const int person_idx = assignments[i];
        if (person_idx >= 0) {
            sample.person_index = person_idx;
            sample.body_box = ensure_pixel_box(persons[person_idx], image_size);
            person_used[person_idx] = true;
        }
        samples.push_back(sample);
    }

    for (size_t i = 0; i < persons.size(); ++i) {
        if (person_used[i]) {
            continue;
        }
        CascadeSample sample;
        sample.person_index = static_cast<int>(i);
        sample.body_box = ensure_pixel_box(persons[i], image_size);
        samples.push_back(sample);
    }
    return samples;
}

std::vector<float> build_mivolo_input(const cv::Mat& image, const std::vector<CascadeSample>& samples, const ImageProcessorConfig& cfg) {
    const size_t per_sample = 6ull * cfg.input_size * cfg.input_size;
    std::vector<float> batch;
    batch.reserve(samples.size() * per_sample);
    for (const auto& sample : samples) {
        auto face = preprocess_crop(image, sample.face_box, cfg);
        auto body = preprocess_crop(image, sample.body_box, cfg);
        auto stacked = stack_face_body(face, body);
        batch.insert(batch.end(), stacked.begin(), stacked.end());
    }
    return batch;
}

void save_json(const std::string& path, const std::string& image_path, const std::vector<Detection>& persons, const std::vector<Detection>& faces) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output file: " + path);
    }
    out << "{\n";
    out << "  \"image\": \"" << image_path << "\",\n";
    out << "  \"detections\": [\n";
    auto write_detection = [&out](const Detection& det, const std::string& cls, bool& first) {
        if (!det.has_pixel_box) {
            return;
        }
        if (!first) {
            out << ",\n";
        }
        first = false;
        out << "    {\n";
        out << "      \"class\": \"" << cls << "\",\n";
        out << "      \"confidence\": " << std::fixed << std::setprecision(4) << det.confidence << ",\n";
        out << "      \"bbox\": [" << det.pixel_box.x1 << ", " << det.pixel_box.y1 << ", " << det.pixel_box.x2 << ", " << det.pixel_box.y2 << "]";
        if (det.has_prediction) {
            out << ",\n      \"age\": " << std::setprecision(4) << det.age << ",\n";
            out << "      \"gender\": {\n";
            out << "        \"label\": \"" << det.gender_label << "\",\n";
            out << "        \"probability\": " << std::setprecision(6) << det.gender_probability << "\n";
            out << "      }\n";
            out << "    ";
        } else {
            out << "\n    ";
        }
        out << std::defaultfloat;
        out << "}";
    };
    bool first = true;
    for (const auto& person : persons) {
        write_detection(person, "person", first);
    }
    for (const auto& face : faces) {
        write_detection(face, "face", first);
    }
    out << "\n  ]\n}\n";
}

void print_detection_summary(const std::vector<Detection>& detections, const std::string& label) {
    std::cout << "  " << label << ":\n";
    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& det = detections[i];
        if (!det.has_pixel_box) {
            continue;
        }
        std::cout << "    #" << i << " bbox=(" << det.pixel_box.x1 << "," << det.pixel_box.y1 << "," << det.pixel_box.x2 << "," << det.pixel_box.y2
                  << ") conf=" << std::fixed << std::setprecision(3) << det.confidence;
        if (det.has_prediction) {
            std::cout << " age=" << std::setprecision(2) << det.age << " gender=" << det.gender_label << " (" << std::setprecision(3)
                      << det.gender_probability << ")";
        }
        std::cout << "\n";
    }
}

int main(int argc, char** argv) {
    try {
        CliOptions opts = parse_args(argc, argv);
        auto images = collect_images(opts.input_path);
        if (images.empty()) {
            std::cerr << "No images found in " << opts.input_path << std::endl;
            return 1;
        }
        if (opts.save_json) {
            fs::create_directories(opts.json_dir);
        }

        std::vector<std::string> class_names{"person", "face"};
        YoloDetectorTrt detector(opts.yolo_engine, opts.conf_thresh, opts.iou_thresh, class_names);
        TrtRunner mivolo_runner(opts.mivolo_engine);
        ImageProcessorConfig preprocess_cfg;
        PostprocessConfig post_cfg;

        for (const auto& image_path : images) {
            cv::Mat image = cv::imread(image_path);
            if (image.empty()) {
                std::cerr << "Failed to read image: " << image_path << std::endl;
                continue;
            }
            std::cout << "Processing " << image_path << std::endl;

            auto detections = detector.detect(image);
            std::vector<Detection> persons;
            std::vector<Detection> faces;
            for (auto& det : detections) {
                if (det.class_id == 0) {
                    persons.push_back(det);
                } else if (det.class_id == 1) {
                    faces.push_back(det);
                }
            }

            auto samples = build_samples(persons, faces, image.size());
            if (samples.empty()) {
                std::cout << "  No paired detections found, skipping MiVOLO inference." << std::endl;
                continue;
            }

            auto input_tensor = build_mivolo_input(image, samples, preprocess_cfg);
            auto logits = mivolo_runner.infer(input_tensor, static_cast<int>(samples.size()));

            const size_t stride = 3;
            for (size_t i = 0; i < samples.size(); ++i) {
                const auto begin = logits.begin() + i * stride;
                std::vector<float> sample_logits(begin, begin + stride);
                auto prediction = postprocess_logits(sample_logits, post_cfg);
                if (samples[i].face_index >= 0 && samples[i].face_index < static_cast<int>(faces.size())) {
                    faces[samples[i].face_index].has_prediction = true;
                    faces[samples[i].face_index].age = prediction.age;
                    faces[samples[i].face_index].gender_probability = prediction.gender_probability;
                    faces[samples[i].face_index].gender_label = prediction.gender_label;
                }
                if (samples[i].person_index >= 0 && samples[i].person_index < static_cast<int>(persons.size())) {
                    persons[samples[i].person_index].has_prediction = true;
                    persons[samples[i].person_index].age = prediction.age;
                    persons[samples[i].person_index].gender_probability = prediction.gender_probability;
                    persons[samples[i].person_index].gender_label = prediction.gender_label;
                }
            }

            print_detection_summary(persons, "Persons");
            print_detection_summary(faces, "Faces");

            if (opts.save_json) {
                const auto stem = fs::path(image_path).stem().string();
                const auto out_path = fs::path(opts.json_dir) / (stem + ".json");
                save_json(out_path.string(), image_path, persons, faces);
                std::cout << "  Saved JSON to " << out_path << std::endl;
            }
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
