#pragma once

#include <string>

struct BoundingBox {
    int x1{};
    int y1{};
    int x2{};
    int y2{};

    bool is_valid() const {
        return x2 > x1 && y2 > y1;
    }
};

struct SampleEntry {
    std::string image_path;
    BoundingBox face_box;
    BoundingBox body_box;
};

struct BranchUsage {
    bool with_persons_model{true};
    bool use_face_crops{true};
    bool use_person_crops{true};
};
