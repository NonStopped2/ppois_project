#pragma once

#include "pdf/IPdfBackend.h"

#include <functional>

namespace tesseract {
class TessBaseAPI;
}

namespace lecture2pdf {

class TesseractOcrEngine;

class TesseractPdfBackend final : public IPdfBackend {
public:
    using RecognizePage = std::function<void(const Slide&, tesseract::TessBaseAPI&)>;

    // The engine supplies the processed page and its text layer together.
    explicit TesseractPdfBackend(TesseractOcrEngine& engine);

    // A custom callback must set the PDF page image and recognize it on engine.
    TesseractPdfBackend(tesseract::TessBaseAPI& engine, RecognizePage recognize);
    void write(const Document& document, const std::filesystem::path& outputPdf) override;

private:
    tesseract::TessBaseAPI& engine_;
    RecognizePage recognize_;
};

} // namespace lecture2pdf
