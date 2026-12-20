#pragma once

#include "ocr/IOcrEngine.h"
#include "ocr/LocalModels.h"
#include "ocr/SlideRegions.h"
#include "processing/ImageProcessor.h"

#include <tesseract/baseapi.h>

namespace lecture2pdf {

// Each instance owns a Tesseract engine. Serialize calls using the same instance.
class TesseractOcrEngine final : public IOcrEngine {
public:
    explicit TesseractOcrEngine(const std::string& languages = "rus+eng");
    OcrResult recognize(const std::filesystem::path& path) override;
    OcrResult recognizeProcessed(const ProcessedImage& page, FormulaRegions* trace = nullptr);

private:
    friend class TesseractPdfBackend;

    // Leaves the recognized page in Tesseract for the PDF renderer.
    cv::Size recognizePage(const std::filesystem::path& path);

    void recognizeFull(const ProcessedImage& page);
    tesseract::TessBaseAPI engine_;
    ImageProcessor processor_;
    LocalModels models_;
};

} // namespace lecture2pdf
