#pragma once
#include "ocr/IOcrEngine.h"
#include <opencv2/core.hpp>
#include <optional>

namespace tesseract {
class TessBaseAPI;
}
namespace lecture2pdf {
class LocalModels;

// Optional diagnostic output. Bounds and padded crops use the indicated raster.
struct FormulaRegion {
    const char* stage = "";
    cv::Rect bounds;
    cv::Rect crop;
    cv::Size raster;
};
using FormulaRegions = std::vector<FormulaRegion>;

std::optional<std::vector<cv::Rect>> detectFormulas(const cv::Mat& color, cv::Size size, LocalModels&);
bool isProsePrefix(const OcrBlock& line);
void recoverDetected(OcrResult&, const std::vector<cv::Rect>& proposals, const cv::Mat& gray, LocalModels&,
                     tesseract::TessBaseAPI&, FormulaRegions* trace = nullptr);
void recoverPanels(OcrResult&, const cv::Mat& color, const cv::Mat& gray, LocalModels&,
                   bool detected = false, bool checkSymbols = false);
void recoverDisplayRows(OcrResult&, const cv::Mat& gray, LocalModels*, tesseract::TessBaseAPI* api = nullptr,
                        FormulaRegions* trace = nullptr);
void resolveDisplayRows(OcrResult&, const cv::Mat& gray);
void readExpressions(OcrResult&, const cv::Mat& gray, LocalModels*, FormulaRegions* trace = nullptr);
} // namespace lecture2pdf
