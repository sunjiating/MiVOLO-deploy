#include "yolo_detector_trt.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace {
constexpr float kPadValue = 114.0f;

BoundingBox clamp_box(float x1, float y1, float x2, float y2, int width, int height) {
    BoundingBox box;
    box.x1 = std::max(0, static_cast<int>(std::floor(x1)));
    box.y1 = std::max(0, static_cast<int>(std::floor(y1)));
    box.x2 = std::min(width - 1, static_cast<int>(std::ceil(x2)));
    box.y2 = std::min(height - 1, static_cast<int>(std::ceil(y2)));
    if (box.x2 <= box.x1 || box.y2 <= box.y1) {
        box.x1 = box.y1 = box.x2 = box.y2 = 0;
    }
    return box;
}
}  // namespace

YoloDetectorTrt::YoloDetectorTrt(const std::string& engine_path, float conf_thresh, float iou_thresh, const std::vector<std::string>& class_names)
    : runner_(engine_path, "images", "output0"), conf_thresh_(conf_thresh), iou_thresh_(iou_thresh), class_names_(class_names) {
    input_width_ = runner_.input_width();
    input_height_ = runner_.input_height();
    if (class_names_.empty()) {
        throw std::runtime_error("Class names for YOLO detector must not be empty");
    }
    num_classes_ = static_cast<int>(class_names_.size());
}

std::vector<float> YoloDetectorTrt::preprocess(const cv::Mat& image, LetterboxInfo& info) const {
    cv::Mat resized;
    const int img_h = image.rows;
    const int img_w = image.cols;

    const float r = std::min(static_cast<float>(input_width_) / img_w, static_cast<float>(input_height_) / img_h);
    const int new_w = static_cast<int>(std::round(img_w * r));
    const int new_h = static_cast<int>(std::round(img_h * r));
    const float dw = (input_width_ - new_w) / 2.0f;
    const float dh = (input_height_ - new_h) / 2.0f;

    cv::resize(image, resized, cv::Size(new_w, new_h));

    const int top = static_cast<int>(std::round(dh - 0.1f));
    const int bottom = input_height_ - new_h - top;
    const int left = static_cast<int>(std::round(dw - 0.1f));
    const int right = input_width_ - new_w - left;

    cv::Mat bordered;
    cv::copyMakeBorder(resized, bordered, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(kPadValue, kPadValue, kPadValue));

    cv::Mat rgb;
    cv::cvtColor(bordered, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0f / 255.0f);

    std::vector<float> chw(3 * input_width_ * input_height_);
    const int area = input_width_ * input_height_;
    for (int y = 0; y < input_height_; ++y) {
        const cv::Vec3f* row = rgb.ptr<cv::Vec3f>(y);
        for (int x = 0; x < input_width_; ++x) {
            const cv::Vec3f& pixel = row[x];
            for (int c = 0; c < 3; ++c) {
                chw[c * area + y * input_width_ + x] = pixel[c];
            }
        }
    }

    info.scale = r;
    info.pad_x = dw;
    info.pad_y = dh;
    info.new_w = new_w;
    info.new_h = new_h;
    info.left = left;
    info.top = top;

    return chw;
}

float YoloDetectorTrt::box_iou(const Detection& a, const Detection& b) const {
    const float inter_x1 = std::max(a.x1, b.x1);
    const float inter_y1 = std::max(a.y1, b.y1);
    const float inter_x2 = std::min(a.x2, b.x2);
    const float inter_y2 = std::min(a.y2, b.y2);

    const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    const float inter_area = inter_w * inter_h;
    const float area_a = std::max(0.0f, (a.x2 - a.x1)) * std::max(0.0f, (a.y2 - a.y1));
    const float area_b = std::max(0.0f, (b.x2 - b.x1)) * std::max(0.0f, (b.y2 - b.y1));
    const float denom = area_a + area_b - inter_area + 1e-6f;
    return inter_area / denom;
}

std::vector<Detection> YoloDetectorTrt::apply_nms(const std::vector<Detection>& dets) const {
    std::vector<Detection> sorted = dets;
    std::sort(sorted.begin(), sorted.end(), [](const Detection& lhs, const Detection& rhs) {
        return lhs.confidence > rhs.confidence;
    });

    std::vector<Detection> result;
    std::vector<bool> removed(sorted.size(), false);
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        result.push_back(sorted[i]);
        for (size_t j = i + 1; j < sorted.size(); ++j) {
            if (removed[j]) {
                continue;
            }
            if (sorted[i].class_id != sorted[j].class_id) {
                continue;
            }
            if (box_iou(sorted[i], sorted[j]) > iou_thresh_) {
                removed[j] = true;
            }
        }
    }
    return result;
}

std::vector<Detection> YoloDetectorTrt::decode(const std::vector<float>& output, const LetterboxInfo& info, const cv::Size& original) const {
    const nvinfer1::Dims& dims = runner_.output_dims();
    if (dims.nbDims != 3) {
        throw std::runtime_error("Unexpected YOLO output rank");
    }
    const int stride = dims.d[2];
    const int feature_channels = dims.d[1];
    if (feature_channels < 4 + num_classes_) {
        throw std::runtime_error("YOLO output channel count is smaller than expected");
    }

    std::vector<Detection> detections;
    detections.reserve(stride);

    for (int idx = 0; idx < stride; ++idx) {
        const float x_center = output[idx];
        const float y_center = output[idx + stride];
        const float width = output[idx + 2 * stride];
        const float height = output[idx + 3 * stride];

        float best_score = -1.0f;
        int best_class = -1;
        for (int cls = 0; cls < num_classes_; ++cls) {
            const float score = output[idx + (4 + cls) * stride];
            if (score > best_score) {
                best_score = score;
                best_class = cls;
            }
        }

        if (best_score < conf_thresh_ || best_class < 0) {
            continue;
        }

        float x1 = x_center - width / 2.0f;
        float y1 = y_center - height / 2.0f;
        float x2 = x_center + width / 2.0f;
        float y2 = y_center + height / 2.0f;

        x1 = (x1 - info.pad_x) / info.scale;
        y1 = (y1 - info.pad_y) / info.scale;
        x2 = (x2 - info.pad_x) / info.scale;
        y2 = (y2 - info.pad_y) / info.scale;

        x1 = std::clamp(x1, 0.0f, static_cast<float>(original.width - 1));
        y1 = std::clamp(y1, 0.0f, static_cast<float>(original.height - 1));
        x2 = std::clamp(x2, 0.0f, static_cast<float>(original.width - 1));
        y2 = std::clamp(y2, 0.0f, static_cast<float>(original.height - 1));

        if (x2 <= x1 || y2 <= y1) {
            continue;
        }

        Detection det;
        det.x1 = x1;
        det.y1 = y1;
        det.x2 = x2;
        det.y2 = y2;
        det.confidence = best_score;
        det.class_id = best_class;
        det.has_pixel_box = false;
        detections.push_back(det);
    }
    return apply_nms(detections);
}

std::vector<Detection> YoloDetectorTrt::detect(const cv::Mat& image) {
    if (image.empty()) {
        throw std::runtime_error("Input image is empty");
    }
    LetterboxInfo info;
    auto chw = preprocess(image, info);
    auto raw = runner_.infer(chw, 1);
    auto detections = decode(raw, info, image.size());

    for (auto& det : detections) {
        det.pixel_box = clamp_box(det.x1, det.y1, det.x2, det.y2, image.cols, image.rows);
        det.has_pixel_box = det.pixel_box.is_valid();
    }
    return detections;
}
