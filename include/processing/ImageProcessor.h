#pragma once

#include <opencv2/core/mat.hpp>

#include <filesystem>

namespace lecture2pdf {

struct ProcessedImage {
    cv::Mat pixels; // 8-bit BGR image in the final page geometry.
    bool perspectiveCorrected = false;
    // Already rectified. Map to pixels by the ratio of the two dimensions.
    cv::Mat fullSize;
};

class ImageProcessor {
public:
    ProcessedImage process(const std::filesystem::path& path) const;
    ProcessedImage process(const cv::Mat& pixels) const;
};

} // namespace lecture2pdf
