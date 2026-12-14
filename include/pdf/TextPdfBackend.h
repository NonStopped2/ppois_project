#pragma once

#include "ocr/IOcrEngine.h"
#include "pdf/IPdfBackend.h"

#include <stdexcept>

namespace lecture2pdf {

struct NoRecognizedText : std::runtime_error {
    NoRecognizedText() : std::runtime_error("No readable text in this lecture") {}
};

class TextPdfBackend final : public IPdfBackend {
public:
    enum class Layout { Plain, Notes };

    TextPdfBackend(IOcrEngine& ocr, Layout layout) : ocr_(ocr), layout_(layout) {}
    void write(const Document& document, const std::filesystem::path& outputPdf) override;

private:
    IOcrEngine& ocr_;
    Layout layout_;
};

} // namespace lecture2pdf
