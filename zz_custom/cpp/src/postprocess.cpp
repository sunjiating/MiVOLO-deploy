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
    if (logits.size() < 3) {
        throw std::runtime_error("Logits vector must contain at least 3 values");
    }
    auto probs = softmax2(logits[0], logits[1]);
    int gender_index = probs[1] > probs[0] ? 1 : 0;
    float gender_prob = probs[gender_index];

    float age_norm = logits[2];
    float age = age_norm * (cfg.max_age - cfg.min_age) + cfg.avg_age;

    PredictionResult result;
    result.age = age;
    result.gender_probability = gender_prob;
    result.gender_index = gender_index;
    result.gender_label = cfg.gender_labels[gender_index];
    return result;
}
