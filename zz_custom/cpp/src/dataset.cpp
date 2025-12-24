#include "dataset.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

std::vector<SampleEntry> load_sample_list(const std::string& list_path) {
    std::ifstream file(list_path);
    if (!file) {
        throw std::runtime_error("Failed to open list file: " + list_path);
    }
    std::vector<SampleEntry> entries;
    std::string line;
    size_t line_no = 0;
    while (std::getline(file, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        SampleEntry entry;
        if (!(iss >> entry.image_path)) {
            throw std::runtime_error("Invalid format at line " + std::to_string(line_no) + " in " + list_path);
        }

        std::vector<int> coords;
        int value;
        while (iss >> value) {
            coords.push_back(value);
        }

        if (coords.size() != 4 && coords.size() != 8) {
            throw std::runtime_error("Expected 4 (face) or 8 (face+body) integers at line " + std::to_string(line_no));
        }

        entry.face_box = {coords[0], coords[1], coords[2], coords[3]};
        if (coords.size() == 8) {
            entry.body_box = {coords[4], coords[5], coords[6], coords[7]};
        } else {
            entry.body_box = {};
        }
        entries.push_back(entry);
    }
    if (entries.empty()) {
        throw std::runtime_error("List file contains no valid entries: " + list_path);
    }
    return entries;
}
