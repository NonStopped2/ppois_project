#pragma once
#include "ocr/IOcrEngine.h"
#include <opencv2/core.hpp>

namespace lecture2pdf {
class LocalModels;
void recoverPanels(OcrResult&, const cv::Mat& color, const cv::Mat& gray, LocalModels&);
void readExpressions(OcrResult&, const cv::Mat& gray, LocalModels*);
} // namespace lecture2pdf
