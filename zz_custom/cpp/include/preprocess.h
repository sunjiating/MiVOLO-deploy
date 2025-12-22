#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

struct BoundingBox {
    int x1{};
    int y1{};
    int x2{};
    int y2{};

    bool is_valid() const {
        return x2 > x1 && y2 > y1;
    }
};

struct ImageProcessorConfig {
    int input_size{384};
    std::array<float, 3> mean{0.485f, 0.456f, 0.406f};
    std::array<float, 3> std{0.229f, 0.224f, 0.225f};
};

std::vector<float> preprocess_crop(const cv::Mat& image, const BoundingBox& box, const ImageProcessorConfig& cfg);

std::vector<float> stack_face_body(const std::vector<float>& face, const std::vector<float>& body);
