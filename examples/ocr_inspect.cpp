#include "ocr/TesseractOcrEngine.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <fstream>
#include <iostream>

using namespace lecture2pdf;

int main(int argc, char** argv) try {
    if (argc < 4 || std::string(argv[1]) != "--diagnose") {
        std::cerr << "Usage: lecture2pdf_inspect --diagnose NEW_DIRECTORY IMAGE...\n";
        return 2;
    }
    const std::filesystem::path dir(argv[2]);
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("Choose a new directory");
    TesseractOcrEngine engine;
    for (int i = 3; i < argc; ++i) {
        const auto prefix = (dir / std::to_string(i-2)).string();
        const auto start = std::chrono::steady_clock::now();
        auto result = engine.recognize(argv[i]);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        auto page = ImageProcessor{}.process(argv[i]);
        cv::imwrite(prefix + "-page.png", page.pixels);
        cv::FileStorage log(prefix + ".json", cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        log << "elapsed_ms" << std::chrono::duration<double, std::milli>(elapsed).count()
            << "perspective" << int(page.perspectiveCorrected) << "words" << "[";
        for (const auto& word : result.words) {
            const auto& b = word.bounds;
            cv::Rect box(b.x, b.y, b.width, b.height);
            log << "{" << "text" << word.text << "bounds" << box << "confidence" << word.confidence << "}";
            cv::rectangle(page.pixels, box, {0, 170, 0}, 2);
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
