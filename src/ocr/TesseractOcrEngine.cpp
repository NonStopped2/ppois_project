#include "ocr/TesseractOcrEngine.h"

#include "ocr/PageAnalysis.h"
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace lecture2pdf {

TesseractOcrEngine::TesseractOcrEngine(const std::string& languages) {
    if (languages.empty()) {
        throw std::invalid_argument("Specify at least one OCR language");
    }
    if (engine_.Init(nullptr, languages.c_str()) != 0) {
        throw std::runtime_error("Cannot initialize Tesseract for " + languages + "; check tessdata");
    }

    // Tesseract can return success when only part of a requested language list loads.
    std::vector<std::string> loaded;
    engine_.GetLoadedLanguagesAsVector(&loaded);
    std::size_t start = 0;
    while (start < languages.size()) {
        const auto separator = languages.find('+', start);
        const auto language = languages.substr(start, separator - start);
        if (std::find(loaded.begin(), loaded.end(), language) == loaded.end()) {
            throw std::runtime_error("Tesseract language data is missing: " + language);
        }
        if (separator == std::string::npos) {
            break;
        }
        start = separator + 1;
    }
    engine_.SetPageSegMode(tesseract::PSM_AUTO);
    // Sauvola adapts to local backgrounds, e.g. black text on a gray panel
    // surrounded by white margins. The PDF renderer still gets the RGB page.
    engine_.SetVariable("thresholding_method", "2");
}

cv::Size TesseractOcrEngine::recognizePage(const std::filesystem::path& path) {
    const auto processed = processor_.process(path);
    recognizeFull(processed);
    return processed.pixels.size();
}

void TesseractOcrEngine::recognizeFull(const ProcessedImage& processed) {
    engine_.Clear();
    engine_.SetPageSegMode(tesseract::PSM_AUTO);
    engine_.SetVariable("thresholding_method", "2");
    engine_.SetVariable("tessedit_char_whitelist", "");
    cv::Mat rgb;
    cv::cvtColor(processed.pixels, rgb, cv::COLOR_BGR2RGB);
    engine_.SetImage(rgb.data, rgb.cols, rgb.rows, rgb.channels(), static_cast<int>(rgb.step));
    engine_.SetSourceResolution(150);
    if (engine_.Recognize(nullptr) != 0) {
        engine_.Clear();
        throw std::runtime_error("Tesseract could not recognize the page");
    }
}

OcrResult TesseractOcrEngine::recognize(const std::filesystem::path& path) {
    return recognizeProcessed(processor_.process(path));
}

OcrResult TesseractOcrEngine::recognizeProcessed(const ProcessedImage& page, FormulaRegions* trace) {
    if (trace)
        trace->clear();
    recognizeFull(page);
    const auto size = page.pixels.size();
    const std::unique_ptr<char[]> text(engine_.GetUTF8Text());
    if (!text) {
        throw std::runtime_error("Tesseract could not read the recognized text");
    }
    OcrResult result{text.get(), {}, size.width, size.height};
    result.rawText = result.text;
    {
        const std::unique_ptr<tesseract::ResultIterator> words(engine_.GetIterator());
        if (words) {
            do {
                constexpr auto level = tesseract::RIL_WORD;
                if (words->IsAtBeginningOf(tesseract::RIL_TEXTLINE) || result.blocks.empty()) {
                    result.blocks.emplace_back();
                }
                const std::unique_ptr<char[]> word(words->GetUTF8Text(level));
                int left, top, right, bottom;
                if (word && std::string(word.get()).find_first_not_of(" \t\n") != std::string::npos &&
                    words->BoundingBox(level, &left, &top, &right, &bottom)) {
                    result.blocks.back().words.push_back(
                        {word.get(), {left, top, right - left, bottom - top}, words->Confidence(level)});
                }
            } while (words->Next(tesseract::RIL_WORD));
        }
    }
    // Iterators are gone before any local SetImage. The original PDF uses recognizePage only.
    analyzePage(result, page, engine_, &models_, trace);
    return result;
}

} // namespace lecture2pdf
