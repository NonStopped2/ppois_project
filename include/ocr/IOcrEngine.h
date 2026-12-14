#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace lecture2pdf {

// Pixel coordinates on the processed page, measured from its top-left corner.
struct OcrBounds {
    int x;
    int y;
    int width;
    int height;
};

struct OcrWord {
    std::string text; // UTF-8
    OcrBounds bounds;
    float confidence; // 0 to 100
};

struct OcrResult {
    std::string text; // UTF-8, with line breaks
    std::vector<OcrWord> words;
    int imageWidth;
    int imageHeight;
};

class IOcrEngine {
public:
    virtual ~IOcrEngine() = default;

    // A readable page without text yields an empty result. I/O and OCR failures
    // are reported as exceptions so callers can distinguish them from blank pages.
    virtual OcrResult recognize(const std::filesystem::path& path) = 0;
};

} // namespace lecture2pdf
