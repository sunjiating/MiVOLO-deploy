#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <vector>

#include "types.h"

struct ImageProcessorConfig {
    int input_height{384};
    int input_width{384};
    std::array<float, 3> mean{0.485f, 0.456f, 0.406f};
    std::array<float, 3> std{0.229f, 0.224f, 0.225f};
};

std::vector<float> preprocess_crop(const cv::Mat& image, const BoundingBox& box, const ImageProcessorConfig& cfg);

std::vector<float> stack_face_body(const std::vector<float>& face, const std::vector<float>& body);

std::vector<float> preprocess_pair(
    const cv::Mat& image,
    const BoundingBox& face_box,
    const BoundingBox& body_box,
    const ImageProcessorConfig& cfg);

std::vector<float> preprocess_sample(
    const SampleEntry& entry,
    const ImageProcessorConfig& cfg,
    const BranchUsage& usage);

std::vector<float> preprocess_sample_from_image(
    const cv::Mat& image,
    const BoundingBox& face_box,
    const BoundingBox& body_box,
    const ImageProcessorConfig& cfg,
    const BranchUsage& usage);
