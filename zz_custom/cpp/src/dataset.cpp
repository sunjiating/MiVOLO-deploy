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
        if (!(iss >> entry.image_path >> entry.face_box.x1 >> entry.face_box.y1 >> entry.face_box.x2 >> entry.face_box.y2 >>
              entry.body_box.x1 >> entry.body_box.y1 >> entry.body_box.x2 >> entry.body_box.y2)) {
            throw std::runtime_error("Invalid format at line " + std::to_string(line_no) + " in " + list_path);
        }
        if (!entry.face_box.is_valid() || !entry.body_box.is_valid()) {
            throw std::runtime_error("Invalid bounding box at line " + std::to_string(line_no));
        }
        entries.push_back(entry);
    }
    if (entries.empty()) {
        throw std::runtime_error("List file contains no valid entries: " + list_path);
    }
    return entries;
}
