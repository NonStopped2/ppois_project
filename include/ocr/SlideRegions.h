#pragma once
#include "ocr/IOcrEngine.h"
#include <opencv2/core.hpp>

namespace tesseract {
class TessBaseAPI;
}
namespace lecture2pdf {
class LocalModels;

// Optional diagnostic output. Bounds and padded crops use the indicated raster.
struct FormulaRegion {
    const char* stage;
    cv::Rect bounds;
    cv::Rect crop;
    cv::Size raster;
};
using FormulaRegions = std::vector<FormulaRegion>;

void recoverPanels(OcrResult&, const cv::Mat& color, const cv::Mat& gray, LocalModels&);
void recoverDisplayRows(OcrResult&, const cv::Mat& gray, LocalModels*, tesseract::TessBaseAPI* api = nullptr,
                        FormulaRegions* trace = nullptr);
void readExpressions(OcrResult&, const cv::Mat& gray, LocalModels*, FormulaRegions* trace = nullptr);
} // namespace lecture2pdf
