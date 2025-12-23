#pragma once

#include <array>
#include <string>
#include <vector>

struct PostprocessConfig {
    float min_age{0.0f};
    float max_age{122.0f};
    float avg_age{61.0f};
    bool only_age{false};
    std::array<std::string, 2> gender_labels{"male", "female"};
};

struct PredictionResult {
    float age{};
    float gender_probability{};
    int gender_index{-1};
    bool has_gender{true};
    std::string gender_label;
};

PredictionResult postprocess_logits(const std::vector<float>& logits, const PostprocessConfig& cfg);
