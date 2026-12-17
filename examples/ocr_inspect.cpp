#include "ocr/PageAnalysis.h"
#include "ocr/TesseractOcrEngine.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <fstream>
#include <iostream>

using namespace lecture2pdf;

int main(int argc, char** argv) try {
    const bool regionsOnly = argc >= 2 && std::string(argv[1]) == "--regions";
    if (argc < 4 || (!regionsOnly && std::string(argv[1]) != "--diagnose")) {
        std::cerr << "Usage: lecture2pdf_inspect (--diagnose|--regions) NEW_DIRECTORY IMAGE...\n";
        return 2;
    }
    const std::filesystem::path dir(argv[2]);
    if (!std::filesystem::create_directory(dir))
        throw std::runtime_error("Choose a new directory");
#if defined(__unix__) || defined(__APPLE__)
    if (regionsOnly)
        std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
#endif
    TesseractOcrEngine engine;
    for (int i = 3; i < argc; ++i) {
        const auto prefix = (dir / std::to_string(i - 2)).string();
        const auto start = std::chrono::steady_clock::now();
        auto page = ImageProcessor{}.process(argv[i]);
        FormulaRegions regions;
        auto result = engine.recognizeProcessed(page, regionsOnly ? &regions : nullptr);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (!cv::imwrite(prefix + "-rectified.png", page.fullSize))
            throw std::runtime_error("Cannot save rectified slide");
        if (regionsOnly) {
            cv::FileStorage log(prefix + ".json", cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
            if (!log.isOpened())
                throw std::runtime_error("Cannot save region data");
            log << "rectified" << page.fullSize.size() << "perspective" << int(page.perspectiveCorrected)
                << "elapsed_ms" << std::chrono::duration<double, std::milli>(elapsed).count()
                << "regions" << "[";
            for (const auto& region : regions)
                log << "{" << "stage" << region.stage << "bounds" << region.bounds << "crop" << region.crop
                    << "raster" << region.raster << "}";
            log << "]";
            continue;
        }
        std::ofstream(prefix + "-raw.txt") << result.rawText;
        cv::imwrite(prefix + "-page.png", page.pixels);
        cv::FileStorage log(prefix + ".json", cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        log << "elapsed_ms" << std::chrono::duration<double, std::milli>(elapsed).count() << "perspective"
            << int(page.perspectiveCorrected) << "words" << "[";
        for (const auto& word : result.words) {
            const auto& b = word.bounds;
            cv::Rect box(b.x, b.y, b.width, b.height);
            log << "{";
            log.write("text", word.text);
            log << "bounds" << box << "confidence" << word.confidence << "kind"
                << (word.kind == WordKind::Formula  ? "math"
                    : word.kind == WordKind::Review ? "review"
                                                    : "text")
                << "superscript" << (word.subscript ? "" : word.exponent) << "subscript"
                << (word.subscript ? word.exponent : "") << "suffix" << word.suffix << "reason" << word.reason
                << "}";
            cv::rectangle(page.pixels, box, {0, 170, 0}, 2);
        }
        log << "]" << "retries" << result.retries << "decisions" << result.decisions << "blocks" << "[";
        int order = 0;
        for (const auto& block : result.blocks) {
            cv::Rect box;
            for (const auto& w : block.words) {
                auto b = w.bounds;
                box |= cv::Rect(b.x, b.y, b.width, b.height);
            }
            log << "{" << "order" << ++order << "type" << int(block.kind) << "light" << int(block.light)
                << "bounds" << box;
            log.write("text", blockText(block));
            log << "}";
            cv::rectangle(page.pixels, box, {180, 70, 0}, 1);
        }
        log << "]";
        cv::imwrite(prefix + "-boxes.png", page.pixels);
        std::ofstream(prefix + ".txt") << result.text;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
