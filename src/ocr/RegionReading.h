#pragma once
#include "ocr/SlideRegions.h"

// Internal helpers shared by geometric proposals and the optional detector.
namespace lecture2pdf::regions {
inline cv::Rect box(const OcrWord& w) {
    auto b = w.bounds;
    return {b.x, b.y, b.width, b.height};
}
inline OcrBounds bounds(cv::Rect r) {
    return {r.x, r.y, r.width, r.height};
}
inline cv::Rect expand(cv::Rect r, int dx, int dy, cv::Size size) {
    return cv::Rect(r.x - dx, r.y - dy, r.width + 2 * dx, r.height + 2 * dy) & cv::Rect({}, size);
}
bool prose(const std::string& text);
OcrWord recognize(OcrResult&, const cv::Mat& gray, LocalModels*, cv::Rect bounds,
                  const std::string& context, bool fraction, FormulaRegions*);
} // namespace lecture2pdf::regions
