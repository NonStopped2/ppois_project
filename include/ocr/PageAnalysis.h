#pragma once
#include "ocr/IOcrEngine.h"
#include "processing/ImageProcessor.h"

namespace tesseract {
class TessBaseAPI;
}

namespace lecture2pdf {
void analyzePage(OcrResult&, const ProcessedImage&, tesseract::TessBaseAPI&);
std::string blockText(const OcrBlock& block);
} // namespace lecture2pdf
