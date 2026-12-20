#pragma once
#include "ocr/IOcrEngine.h"
#include "ocr/SlideRegions.h"
#include "processing/ImageProcessor.h"

namespace tesseract {
class TessBaseAPI;
}

namespace lecture2pdf {
class LocalModels;
void analyzePage(OcrResult&, const ProcessedImage&, tesseract::TessBaseAPI&, LocalModels* models = nullptr,
                 FormulaRegions* trace = nullptr);
bool confirmProse(OcrBlock& line, const std::string& first, const std::string& second);
std::string blockText(const OcrBlock& block);
} // namespace lecture2pdf
