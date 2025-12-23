#pragma once

#include "preprocess.h"
#include "trt_runner.h"

#include <opencv2/core.hpp>

#include <string>
#include <vector>

struct Detection {
    float x1{};
    float y1{};
    float x2{};
    float y2{};
    float confidence{};
    int class_id{};
    bool has_pixel_box{false};
    BoundingBox pixel_box{};
    bool has_prediction{false};
    float age{};
    float gender_probability{};
    std::string gender_label;
};

struct YoloTimingInfo {
    double preprocess_ms{0.0};
    double inference_ms{0.0};
    double postprocess_ms{0.0};
};

class YoloDetectorTrt {
public:
    YoloDetectorTrt(const std::string& engine_path, float conf_thresh, float iou_thresh, const std::vector<std::string>& class_names);

    std::vector<Detection> detect(const cv::Mat& image);
    std::vector<std::vector<Detection>> detect_batch(
        const std::vector<cv::Mat>& images,
        YoloTimingInfo* timing = nullptr);

private:
    struct LetterboxInfo {
        float scale{1.0f};
        float pad_x{0.0f};
        float pad_y{0.0f};
        int new_w{0};
        int new_h{0};
        int top{0};
        int left{0};
    };

    std::vector<float> preprocess(const cv::Mat& image, LetterboxInfo& info) const;
    std::vector<std::vector<float>> preprocess_batch(const std::vector<cv::Mat>& images, std::vector<LetterboxInfo>& infos) const;
    std::vector<Detection> decode_single(const float* base, int stride, const LetterboxInfo& info, const cv::Size& original) const;
    std::vector<Detection> apply_nms(const std::vector<Detection>& dets) const;
    float box_iou(const Detection& a, const Detection& b) const;

    TrtRunner runner_;
    int input_width_{640};
    int input_height_{640};
    float conf_thresh_{0.4f};
    float iou_thresh_{0.5f};
    int num_classes_{0};
    std::vector<std::string> class_names_;
};
