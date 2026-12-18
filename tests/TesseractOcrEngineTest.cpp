#include "pdf/TextPdfBackend.h"
#include <fstream>
#include <iterator>
#include "ocr/TesseractOcrEngine.h"
#include "storage/FileStorage.h"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <stdexcept>

using namespace lecture2pdf;

TEST(TesseractOcrEngine, ReportsWordsAndTheirBoundsThroughInterface) {
    FileStorage storage;
    const auto path = storage.newPath(".png");
    cv::Mat slide(800, 1400, CV_8UC3, cv::Scalar::all(255));
    cv::putText(slide, "Computer Science", {120, 350}, cv::FONT_HERSHEY_SIMPLEX,
                2.5, cv::Scalar::all(0), 5, cv::LINE_AA);
    ASSERT_TRUE(cv::imwrite(path.string(), slide));

    TesseractOcrEngine engine;
    IOcrEngine& ocr = engine;
    const auto result = ocr.recognize(path);

    EXPECT_EQ(result.imageWidth, slide.cols);
    EXPECT_EQ(result.imageHeight, slide.rows);
    EXPECT_NE(result.text.find("Computer Science"), std::string::npos);
    ASSERT_EQ(result.words.size(), 2u);
    EXPECT_EQ(result.words[0].text, "Computer");
    EXPECT_EQ(result.words[1].text, "Science");
    for (const auto& word : result.words) {
        EXPECT_GE(word.bounds.x, 100);
        EXPECT_GT(word.bounds.y, 240);
        EXPECT_GT(word.bounds.width, 0);
        EXPECT_GT(word.bounds.height, 0);
        EXPECT_LT(word.bounds.x + word.bounds.width, 900);
        EXPECT_LT(word.bounds.y + word.bounds.height, 375);
        EXPECT_GE(word.confidence, 0);
        EXPECT_LE(word.confidence, 100);
    }
    EXPECT_LT(result.words[0].bounds.x, result.words[1].bounds.x);

    slide.setTo(cv::Scalar::all(255));
    ASSERT_TRUE(cv::imwrite(path.string(), slide));
    const auto blank = ocr.recognize(path);
    EXPECT_TRUE(blank.text.empty());
    EXPECT_TRUE(blank.words.empty());

    EXPECT_THROW(ocr.recognize(storage.newPath(".png")), std::runtime_error);
}

TEST(TesseractOcrEngine, RejectsPartialLanguageInitialization) {
    EXPECT_THROW(TesseractOcrEngine("eng+lecture2pdf-test-missing"), std::runtime_error);
}

TEST(TesseractOcrEngine, WritesVerifiedLetterSubscriptsWithoutRasterFallback) {
    struct Labelled final : IOcrEngine {
        OcrResult recognize(const std::filesystem::path&) override {
            OcrWord token{"σ(t̂₃)=σ+σсум=0,05+|126,21458−126,2|=0,06458.", {120, 110, 710, 55}, 96, WordKind::Formula};
            token.reason = "formula OCR agreement";
            return {"structured", {}, 1024, 600, {{{token}, BlockKind::DisplayMath}}};
        }
    } engine;
    Document d;
    d.addPage("sample");
    FileStorage storage;
    const auto path = storage.newPath(".pdf");
    TextPdfBackend(engine, TextPdfBackend::Layout::Notes).write(d, path);
    std::ifstream input(path, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>(input), {}};
    EXPECT_EQ(bytes.substr(0, 4), "%PDF");
    EXPECT_NE(bytes.find("/ToUnicode"), std::string::npos);
    EXPECT_EQ(bytes.find("/Subtype /Image"), std::string::npos);
}
