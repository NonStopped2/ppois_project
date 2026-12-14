#include "processing/ImageProcessor.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace lecture2pdf {
namespace {

constexpr int preferredLongEdge = 1400;
constexpr int maximumLongEdge = 2400;

cv::Mat resizeForOcr(const cv::Mat& pixels) {
    const int longEdge = std::max(pixels.cols, pixels.rows);
    const int target = longEdge < preferredLongEdge
        ? std::min(preferredLongEdge, longEdge * 2)
        : std::min(maximumLongEdge, longEdge);
    if (target == longEdge) {
        return pixels;
    }
    const double scale = static_cast<double>(target) / longEdge;
    const cv::Size dimensions(std::max(1, cvRound(pixels.cols * scale)),
                              std::max(1, cvRound(pixels.rows * scale)));
    cv::Mat resized;
    cv::resize(pixels, resized, dimensions, 0, 0,
               scale < 1 ? cv::INTER_AREA : cv::INTER_CUBIC);
    return resized;
}

cv::Mat improveContrast(const cv::Mat& pixels) {
    cv::Mat lab;
    cv::cvtColor(pixels, lab, cv::COLOR_BGR2Lab);
    cv::Mat lightness;
    cv::extractChannel(lab, lightness, 0);
    cv::createCLAHE(2.0)->apply(lightness, lightness);
    cv::insertChannel(lightness, lab, 0);
    cv::Mat enhanced;
    cv::cvtColor(lab, enhanced, cv::COLOR_Lab2BGR);
    return enhanced;
}

} // namespace

ProcessedImage ImageProcessor::process(const std::filesystem::path& path) const {
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Image file is missing or unreadable: " + path.string());
    }
    const cv::Mat pixels = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (pixels.empty()) {
        throw std::runtime_error("Unsupported or damaged image: " + path.string());
    }
    return process(pixels);
}

ProcessedImage ImageProcessor::process(const cv::Mat& pixels) const {
    if (pixels.empty() || pixels.dims != 2 || pixels.type() != CV_8UC3) {
        throw std::invalid_argument("Image processing requires a non-empty 8-bit BGR image");
    }
    return {improveContrast(resizeForOcr(pixels))};
}

} // namespace lecture2pdf
