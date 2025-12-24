#include "postprocess.h"

#include <cmath>
#include <stdexcept>

namespace {
std::array<float, 2> softmax2(float a, float b) {
    float m = std::max(a, b);
    float ea = std::exp(a - m);
    float eb = std::exp(b - m);
    float denom = ea + eb;
    return {ea / denom, eb / denom};
}
}  // namespace

PredictionResult postprocess_logits(const std::vector<float>& logits, const PostprocessConfig& cfg) {
    if (logits.empty()) {
        throw std::runtime_error("Logits vector must contain at least 1 value");
    }

    bool has_gender = !cfg.only_age && logits.size() >= 2;
    PredictionResult result;
    result.has_gender = has_gender;

    if (has_gender) {
        auto probs = softmax2(logits[0], logits[1]);
        int gender_index = probs[1] > probs[0] ? 1 : 0;
        result.gender_index = gender_index;
        result.gender_probability = probs[gender_index];
        result.gender_label = cfg.gender_labels[gender_index];
    } else {
        result.gender_index = -1;
        result.gender_probability = 0.0f;
        result.gender_label.clear();
    }

    size_t age_index = has_gender ? 2 : logits.size() - 1;
    if (age_index >= logits.size()) {
        throw std::runtime_error("Age index exceeds logits length");
    }
    float age_norm = logits[age_index];
    result.age = age_norm * (cfg.max_age - cfg.min_age) + cfg.avg_age;
    return result;
}
