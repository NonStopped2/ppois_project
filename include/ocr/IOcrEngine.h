#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace lecture2pdf {

// All coordinates refer to the final page, including locally recognized words.
struct OcrBounds {
    int x{};
    int y{};
    int width{};
    int height{};
};

enum class WordKind { Text, Formula, Review };
enum class BlockKind { Body, Heading, Item, DisplayMath };

struct OcrWord {
    std::string text;
    OcrBounds bounds{};
    float confidence{};
    WordKind kind = WordKind::Text;
    std::string exponent;
    std::string suffix;
    std::vector<unsigned char> crop; // Owned PNG only for a review span.
    std::string reason;
    bool cropIncludesSuffix = false;
    bool subscript = false;
    // Not output text. Held only until the next display row has been read.
    std::string pendingContinuation{};
    bool compactCrop = false; // A single inline symbol uses the surrounding text height.
};

struct OcrBlock {
    std::vector<OcrWord> words;
    BlockKind kind = BlockKind::Body;
    int column = 0;
    bool light = false;
    std::string drawing{}; // Optional vector paths for a confirmed display equation.
};

struct OcrResult {
    std::string text;
    std::vector<OcrWord> words;
    int imageWidth{};
    int imageHeight{};
    std::vector<OcrBlock> blocks;
    std::string rawText;
    int retries = 0;
    std::vector<std::string> decisions;
};

class IOcrEngine {
  public:
    virtual ~IOcrEngine() = default;
    virtual OcrResult recognize(const std::filesystem::path& path) = 0;
};

} // namespace lecture2pdf
