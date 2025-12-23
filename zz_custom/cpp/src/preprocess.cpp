#include "preprocess.h"

#include <cmath>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {
cv::Mat crop_region(const cv::Mat& image, const BoundingBox& box) {
    if (!box.is_valid()) {
        return cv::Mat();
    }
    cv::Rect roi(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
    roi &= cv::Rect(0, 0, image.cols, image.rows);
    if (roi.width <= 0 || roi.height <= 0) {
        return cv::Mat();
    }
    return image(roi).clone();
}

cv::Mat letterbox(const cv::Mat& src, int target_h, int target_w) {
    if (src.empty()) {
        return cv::Mat(target_h, target_w, CV_8UC3, cv::Scalar(0, 0, 0));
    }
    float r = std::min(target_h / static_cast<float>(src.rows), target_w / static_cast<float>(src.cols));
    int new_w = static_cast<int>(std::round(src.cols * r));
    int new_h = static_cast<int>(std::round(src.rows * r));
    float dw = (target_w - new_w) / 2.0f;
    float dh = (target_h - new_h) / 2.0f;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h));

    int top = static_cast<int>(std::round(dh - 0.1f));
    int bottom = static_cast<int>(std::round(dh + 0.1f));
    int left = static_cast<int>(std::round(dw - 0.1f));
    int right = static_cast<int>(std::round(dw + 0.1f));

    cv::Mat bordered;
    cv::copyMakeBorder(
        resized,
        bordered,
        top,
        target_h - new_h - top,
        left,
        target_w - new_w - left,
        cv::BORDER_CONSTANT,
        {0, 0, 0});
    return bordered;
}

const BoundingBox kEmptyBox{};

std::vector<float> prepare_branch_tensor(
    const cv::Mat& image,
    const BoundingBox& box,
    const ImageProcessorConfig& cfg,
    bool enabled) {
    if (!enabled) {
        return preprocess_crop(image, kEmptyBox, cfg);
    }
    if (box.is_valid()) {
        return preprocess_crop(image, box, cfg);
    }
    return preprocess_crop(image, kEmptyBox, cfg);
}
}  // namespace

std::vector<float> preprocess_crop(const cv::Mat& image, const BoundingBox& box, const ImageProcessorConfig& cfg) {
    cv::Mat cropped = crop_region(image, box);
    cv::Mat resized = letterbox(cropped, cfg.input_height, cfg.input_width);

    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.f / 255.f);

    const int area = cfg.input_height * cfg.input_width;
    std::vector<float> chw(3 * area, 0.f);
    for (int y = 0; y < cfg.input_height; ++y) {
        const cv::Vec3f* row = rgb.ptr<cv::Vec3f>(y);
        for (int x = 0; x < cfg.input_width; ++x) {
            const cv::Vec3f& pixel = row[x];
            for (int c = 0; c < 3; ++c) {
                float norm = (pixel[c] - cfg.mean[c]) / cfg.std[c];
                chw[c * area + y * cfg.input_width + x] = norm;
            }
        }
    }
    return chw;
}

std::vector<float> stack_face_body(const std::vector<float>& face, const std::vector<float>& body) {
    if (face.empty() || body.empty()) {
        throw std::runtime_error("Face and body inputs must be non-empty");
    }
    if (face.size() != body.size()) {
        throw std::runtime_error("Face and body tensors must have identical shapes");
    }
    std::vector<float> stacked(face.size() * 2);
    auto half = face.size();
    std::copy(face.begin(), face.end(), stacked.begin());
    std::copy(body.begin(), body.end(), stacked.begin() + half);
    return stacked;
}

std::vector<float> preprocess_pair(
    const cv::Mat& image,
    const BoundingBox& face_box,
    const BoundingBox& body_box,
    const ImageProcessorConfig& cfg) {
    auto face_tensor = preprocess_crop(image, face_box, cfg);
    auto body_tensor = preprocess_crop(image, body_box, cfg);
    return stack_face_body(face_tensor, body_tensor);
}

std::vector<float> preprocess_sample_from_image(
    const cv::Mat& image,
    const BoundingBox& face_box,
    const BoundingBox& body_box,
    const ImageProcessorConfig& cfg,
    const BranchUsage& usage) {
    auto face_tensor = prepare_branch_tensor(image, face_box, cfg, usage.use_face_crops);
    if (!usage.with_persons_model) {
        return face_tensor;
    }
    auto body_tensor = prepare_branch_tensor(image, body_box, cfg, usage.use_person_crops);
    return stack_face_body(face_tensor, body_tensor);
}

std::vector<float> preprocess_sample(
    const SampleEntry& entry,
    const ImageProcessorConfig& cfg,
    const BranchUsage& usage) {
    cv::Mat image = cv::imread(entry.image_path);
    if (image.empty()) {
        throw std::runtime_error("Failed to load image: " + entry.image_path);
    }

    return preprocess_sample_from_image(image, entry.face_box, entry.body_box, cfg, usage);
}
