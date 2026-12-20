#include "ocr/PageAnalysis.h"
#include "ocr/FormulaRecognizer.h"
#include "ocr/LocalModels.h"
#include "ocr/SlideRegions.h"
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tesseract/baseapi.h>

#include <algorithm>
#include <cmath>
#include <cctype>
#include <memory>
#include <numeric>

namespace lecture2pdf {
namespace {
constexpr int retryLimit = 12;
cv::Rect box(const OcrWord& w) {
    auto b = w.bounds;
    return {b.x, b.y, b.width, b.height};
}
OcrBounds bounds(cv::Rect r) {
    return {r.x, r.y, r.width, r.height};
}
cv::Rect extent(const OcrBlock& l) {
    cv::Rect r;
    for (auto& w : l.words)
        r |= box(w);
    return r;
}
double center(cv::Rect r) {
    return r.y + .5 * r.height;
}
cv::Rect pad(cv::Rect r, int n, cv::Size size) {
    return cv::Rect(r.x - n, r.y - n, r.width + 2 * n, r.height + 2 * n) & cv::Rect({}, size);
}
double confidence(const OcrBlock& l) {
    double sum = 0;
    for (auto& w : l.words)
        sum += w.confidence;
    return sum / std::max<size_t>(1, l.words.size());
}
void prune(std::vector<OcrBlock>& lines) {
    lines.erase(std::remove_if(lines.begin(), lines.end(), [](auto& l) { return l.words.empty(); }),
                lines.end());
}

// Detect long groups of strokes on each polarity independently of OCR boxes.
struct Region {
    cv::Rect rect;
    bool light = false;
    float slope = 0;
};
std::vector<Region> regions(const cv::Mat& gray) {
    std::vector<Region> result;
    cv::Mat bg;
    cv::GaussianBlur(gray, bg, {}, std::clamp(gray.cols / 170., 4., 14.));
    for (bool light : {true, false}) {
        cv::Mat mask = light ? ((gray - bg > 34) & (bg < 165)) : ((bg - gray > 36) & (bg > 105));
        cv::Mat closed;
        cv::morphologyEx(mask, closed, cv::MORPH_CLOSE,
                         cv::getStructuringElement(
                             cv::MORPH_RECT, {std::max(5, gray.cols / 40), std::max(3, gray.rows / 110)}));
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(closed, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (auto& c : contours) {
            auto r = cv::boundingRect(c);
            if (r.width < gray.cols * (light ? .08 : .07) || r.height < gray.rows * .012 || r.height > gray.rows * .13 ||
                r.width < 2 * r.height || r.width > gray.cols * .98)
                continue;
            std::vector<cv::Point> pts;
            cv::findNonZero(mask(r), pts);
            if (pts.size() < r.area() * .04 || pts.size() > r.area() * .75)
                continue;
            cv::Vec4f line;
            cv::fitLine(pts, line, cv::DIST_L2, 0, .01, .01);
            // The stroke distribution of one short word is not a baseline.
            if (!light && r.width < gray.cols * .16)
                line = {1, 0, 0, 0};
            if (std::abs(line[1]) > .13 * std::abs(line[0]))
                continue;
            result.push_back({r, light, line[1] / line[0]});
        }
    }
    std::stable_sort(result.begin(), result.end(), [](auto& a, auto& b) {
        return a.light != b.light ? a.light > b.light : a.rect.y < b.rect.y;
    });
    return result;
}

OcrBlock readRegion(tesseract::TessBaseAPI& api, const cv::Mat& gray, const Region& region, bool contrast) {
    auto r = pad(region.rect, std::max(8, gray.cols / 125), gray.size());
    cv::Mat m = cv::getRotationMatrix2D(cv::Point2f(r.width * .5, r.height * .5),
                                        std::atan(region.slope) * 180 / CV_PI, 1);
    cv::Mat crop, inv;
    cv::warpAffine(gray(r), crop, m, r.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::invertAffineTransform(m, inv);
    if (contrast) {
        cv::Mat bg;
        cv::GaussianBlur(crop, bg, {}, std::clamp(gray.cols / 170., 4., 14.));
        cv::Mat strokes = region.light ? crop - bg : bg - crop;
        cv::threshold(strokes, crop, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    } else if (region.light)
        cv::bitwise_not(crop, crop);
    api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
    api.SetVariable("thresholding_method", "0");
    api.SetImage(crop.data, crop.cols, crop.rows, 1, static_cast<int>(crop.step));
    api.SetSourceResolution(150);
    OcrBlock line;
    line.light = region.light;
    if (api.Recognize(nullptr) != 0)
        return line;
    std::unique_ptr<tesseract::ResultIterator> it(api.GetIterator());
    if (!it)
        return line;
    constexpr auto level = tesseract::RIL_WORD;
    do {
        std::unique_ptr<char[]> text(it->GetUTF8Text(level));
        int l, t, x, y;
        if (!text || !text[0] || !it->BoundingBox(level, &l, &t, &x, &y))
            continue;
        if (it->Confidence(level) < 20 && std::string(text.get()).size() <= 2)
            continue;
        std::vector<cv::Point> pts{{l, t}, {x - 1, t}, {l, y - 1}, {x - 1, y - 1}};
        cv::transform(pts, pts, inv);
        cv::Rect b = (cv::boundingRect(pts) + r.tl()) & cv::Rect({}, gray.size());
        if (b.area())
            line.words.push_back({text.get(), bounds(b), it->Confidence(level)});
    } while (it->Next(level));
    return line;
}

// A soft panel shadow may be read as several words or a formula crop.
// Require a single ink run across the entire candidate and follow it
// beyond the OCR box to the vertical side of a page-wide panel.
bool panelShadow(const OcrBlock& line, const cv::Mat& gray) {
    const auto r = extent(line) & cv::Rect({}, gray.size());
    // A clipped corner can produce only a few tiny tokens. Still
    // require the *same* component to span most of the slide below.
    const bool corner = r.width < 3*r.height && confidence(line) < 55 &&
        (r.x < .2 * gray.cols || r.br().x > .8 * gray.cols) &&
        std::all_of(line.words.begin(), line.words.end(), [](const auto& w) {
            return w.kind == WordKind::Text && w.text.find_first_of("0123456789=+%") == std::string::npos;
        });
    if (line.light || r.height < 6 || r.height > .04 * gray.rows || r.y < 2 * r.height ||
        (!corner && (r.width < .25 * gray.cols || r.width < 12 * r.height)) || confidence(line) > 65 ||
        std::any_of(line.words.begin(), line.words.end(), [](const auto& w) {
            return w.kind == WordKind::Formula || !w.pendingContinuation.empty();
        }))
        return false;
    double darkest, brightest;
    cv::minMaxLoc(gray(r), &darkest, &brightest);
    if (darkest < 100 || brightest - darkest < 35)
        return false;
    cv::Mat ink;
    const auto cutoff = cv::threshold(gray(r), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    for (int x = 0; x < r.width; ++x) {
        const auto col = ink.col(x);
        const int n = cv::countNonZero(col);
        if (!n || cv::boundingRect(col).height != n)
            return false;
    }
    const auto band = gray.rowRange(r.y, r.br().y);
    cv::Mat labels, stats, centers;
    cv::connectedComponentsWithStats(band <= cutoff, labels, stats, centers);
    const int id = labels.at<int>(cv::boundingRect(ink.col(0)).y, r.x);
    if (!id || stats.at<int>(id, cv::CC_STAT_WIDTH) < .7 * gray.cols ||
        cv::countNonZero(labels.colRange(r.x, r.br().x) == id) != cv::countNonZero(ink))
        return false;
    const int right = stats.at<int>(id, cv::CC_STAT_LEFT) + stats.at<int>(id, cv::CC_STAT_WIDTH);
    const auto side = gray(cv::Rect(right - r.height, r.y - 2 * r.height, r.height, 2 * r.height));
    cv::Mat peak;
    cv::reduce(side, peak, 0, cv::REDUCE_MAX);
    return cv::countNonZero(peak <= cutoff) >= std::max(2, r.height / 8);
}

// A separator can be segmented as an extra low-confidence OCR line.
// Reject only a horizontally uniform strip or a duplicate over better text.
void discardPanelNoise(OcrResult& out, const cv::Mat& gray) {
    for (auto& line : out.blocks) {
        const auto band = extent(line) & cv::Rect({}, gray.size());
        if (band.width < .45 * gray.cols || band.width < 8 * band.height || band.height < 1 ||
            confidence(line) >= 55 || cv::mean(gray(band))[0] >= 165)
            continue;
        cv::Mat difference;
        auto pixels = gray(band);
        cv::absdiff(pixels.colRange(4, band.width), pixels.colRange(0, band.width - 4), difference);
        const bool duplicate = std::any_of(out.blocks.begin(), out.blocks.end(), [&](const auto& other) {
            return confidence(other) > 65 && (extent(other) & band).area() > .5 * band.area();
        });
        if (duplicate || cv::countNonZero(difference > 20) < .012 * band.area())
            line.words.clear();
    }
    prune(out.blocks);
}

void recoverLines(OcrResult& out, const cv::Mat& gray, tesseract::TessBaseAPI& api) {
    for (auto& region : regions(gray)) {
        if (out.retries >= retryLimit - 3)
            break;
        const auto r = region.rect;
        double covered = 0;
        for (auto& line : out.blocks)
            for (auto& w : line.words) {
                if (w.confidence >= 60)
                    covered += (r & box(w)).area();
            }
        if (!region.light && covered > r.area() * .14)
            continue;
        if (!region.light && r.width < gray.cols * .16) {
            if (covered || r.height < .022 * gray.rows || r.height > .07 * gray.rows ||
                r.y > .9 * gray.rows || r.x > .4 * gray.cols || out.retries + 2 > retryLimit - 3)
                continue;
            bool occupied = false;
            for (const auto& line : out.blocks)
                for (const auto& word : line.words)
                    occupied |= !(r & box(word)).empty();
            if (occupied)
                continue;
            ++out.retries;
            auto plain = readRegion(api, gray, region, false);
            if (plain.words.size() != 1 || confidence(plain) < 90 || extent(plain).width < .85 * r.width)
                continue;
            const auto& text = plain.words.front().text;
            if (std::count_if(text.begin(), text.end(), [](unsigned char c) {
                    return std::isalpha(c) || c == 0xd0 || c == 0xd1;
                }) < 4)
                continue;
            ++out.retries;
            auto alt = readRegion(api, gray, region, true);
            if (alt.words.size() == 1 && confidence(alt) >= 90 && alt.words.front().text == text) {
                out.blocks.push_back(std::move(plain));
                out.decisions.push_back("uncovered caption confirmed at two contrasts");
            }
            continue;
        }
        if (region.light && r.width < gray.cols * .16 && covered > r.area() * .35)
            continue;
        ++out.retries;
        auto best = readRegion(api, gray, region, region.light);
        if (confidence(best) < 75 && out.retries < retryLimit - 3) {
            ++out.retries;
            auto alt = readRegion(api, gray, region, !region.light);
            if (confidence(alt) > confidence(best))
                best = std::move(alt);
        }
        if (confidence(best) < 68 || best.words.size() < 2 || extent(best).width < r.width * .55)
            continue;
        if (!region.light && covered > 0 && confidence(best) < 84)
            continue;
        // A mask may cover only the first few words of a perfectly readable title.
        // Never split a more complete, high-confidence line at the crop boundary.
        bool keep = false;
        for (auto& line : out.blocks) {
            const auto prior = extent(line);
            if (line.words.size() < 2 || confidence(line) < 82 ||
                std::abs(center(prior) - center(r)) > .45 * r.height || (prior & r).area() < .42 * r.area())
                continue;
            const auto candidate = extent(best);
            if (prior.width > 1.10 * candidate.width ||
                (confidence(line) >= confidence(best) && prior.width >= .94 * candidate.width)) {
                if (region.light && prior.y < gray.rows * .32 && prior.width > .25 * gray.cols &&
                    cv::mean(gray(prior))[0] < 145) {
                    line.kind = BlockKind::Heading;
                    line.light = true;
                }
                keep = true;
            }
        }
        if (keep)
            continue;
        // Only replace words in the same physical line, not the other column.
        for (auto& line : out.blocks) {
            auto& words = line.words;
            words.erase(std::remove_if(words.begin(), words.end(),
                                       [&](const OcrWord& word) {
                                           const auto b = box(word);
                                           return (r & b).area() > .22 * b.area() &&
                                                  std::abs(center(b) - center(r)) < .8 * r.height;
                                       }),
                        words.end());
        }
        if (region.light && r.y < gray.rows * .45 && r.width > gray.cols * .3) {
            best.kind = BlockKind::Heading;
            // Keep punctuation attached to text. Reject isolated panel sides.
            auto& w = best.words;
            while (w.size() > 2 && w.front().bounds.width < r.height * .16 &&
                   w[1].bounds.x - box(w[0]).br().x > r.height * .35)
                w.erase(w.begin());
            for (size_t i = 2; i < w.size(); ++i) {
                if (w[i].bounds.x - box(w[i - 1]).br().x > r.height * 1.35 &&
                    std::all_of(w.begin() + i, w.end(), [](auto& v) {
                        return v.text.size() == 1 &&
                               (v.confidence < 55 || v.bounds.width < 10 || v.text == "`");
                    })) {
                    w.resize(i);
                    break;
                }
            }
        }
        out.decisions.push_back(region.light ? "recovered light line" : "recovered uncovered line");
        out.blocks.push_back(std::move(best));
    }
    prune(out.blocks);
}

// A coloured header can absorb the first body line in full-page OCR.
// Only fill an empty strip and require two matching, high-confidence reads.
void recoverPanelBody(OcrResult& out, const cv::Mat& gray, LocalModels& models) {
    std::vector<OcrBlock> extra;
    for (const auto& line : out.blocks) {
        if (line.words.empty() || line.words.front().reason != "PP-OCRv5 panel")
            continue;
        auto panel = extent(line);
        auto r = cv::Rect(panel.x, panel.br().y, panel.width, panel.height) & cv::Rect({}, gray.size());
        if (r.height < 25 || r.height > gray.rows / 8 || cv::mean(gray(r))[0] < 165)
            continue;
        cv::Mat ink;
        cv::threshold(gray(r), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        int top = 0, bottom = 0;
        for (int y = 0; y < ink.rows; ++y) {
            if (cv::countNonZero(ink.row(y)) < .012 * r.width)
                continue;
            if (y - bottom > 3) {
                if (bottom - top > .2 * r.height)
                    break;
                top = y;
            }
            bottom = y + 1;
        }
        if (bottom - top < .2 * r.height || top < 4 || bottom > r.height - 4)
            continue;
        auto row = cv::Rect(r.x, r.y + top, r.width, bottom - top);
        if (std::any_of(out.blocks.begin(), out.blocks.end(), [&](const auto& b) {
                return !(extent(b) & row).empty();
            }))
            continue;
        auto read = [&](int padding) {
            int dy = std::min({padding, top, r.height - bottom});
            return models.read('H', gray(cv::Rect(row.x, row.y - dy, row.width, row.height + 2 * dy)), "");
        };
        auto value = read(5);
        if (std::count(value.begin(), value.end(), ' ') >= 2 && value.find_first_of("0123456789") == std::string::npos &&
            top >= 7 && r.height - bottom >= 7 && value == read(8))
            extra.push_back({{{value, bounds(row), 95, WordKind::Text, {}, {}, {}, "confirmed panel body"}}});
    }
    out.blocks.insert(out.blocks.end(), extra.begin(), extra.end());
}

const std::string latinLookalikes = "ABCEHKMOPTX";
const std::vector<std::string> lowerCyrillic = {"а", "в", "с", "е", "н", "к", "м", "о", "р", "т", "х"};

// A short Latin token embedded between Cyrillic words can be a real acronym.
// Re-read the whole line and accept only a visually equivalent alternative
// backed by the same surrounding words, never transliterate the OCR output.
void retryMixedScript(OcrResult& out, const cv::Mat& gray, tesseract::TessBaseAPI& api) {
    auto cyrillic = [](const std::string& s) { return s.find_first_of("\xd0\xd1") != std::string::npos; };
    for (auto& line : out.blocks) {
        if (out.retries >= retryLimit)
            return;
        auto& words = line.words;
        if (line.light || words.size() < 3)
            continue;
        // A short word at a line boundary has only one same-line neighbour.
        // Confirm both spellings in two crops, preserving case for acronyms.
        for (size_t i : {size_t(0), words.size()-1}) {
            auto& w = words[i];
            const auto& near = words[i == 0 ? 1 : i-1];
            if (w.kind != WordKind::Text || near.kind != WordKind::Text || !cyrillic(near.text) ||
                near.confidence < 75 || w.text.size() < 2 || w.text.size() > 4 ||
                w.text.find_first_not_of("ABCEHKMOPTXacekopx") != std::string::npos ||
                out.retries + 2 > retryLimit)
                continue;
            std::string shape;
            for (auto c : w.text) {
                if (shape.empty() && !i && c == 'T')
                    shape += "Т";
                else
                    shape += lowerCyrillic[latinLookalikes.find(std::toupper(static_cast<unsigned char>(c)))];
            }
            const auto pair = box(w) | box(near);
            auto read = [&](int gap) {
                ++out.retries;
                auto patch = gray(pad(pair, gap, gray.size()));
                api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
                api.SetImage(patch.data, patch.cols, patch.rows, 1, static_cast<int>(patch.step));
                std::unique_ptr<char[]> result(api.GetUTF8Text());
                std::string text = result ? result.get() : "";
                text.erase(text.find_last_not_of(" \t\r\n") + 1);
                return text;
            };
            auto expected = i ? near.text + " " + shape : shape + " " + near.text;
            if (read(4) == expected && read(8) == expected) {
                w.text = shape;
                w.reason = "line boundary confirmed by neighbouring word";
            }
        }
        for (size_t i = 1; i + 1 < words.size(); ++i) {
            auto& w = words[i];
            if (w.kind != WordKind::Text || !cyrillic(words[i - 1].text) || !cyrillic(words[i + 1].text))
                continue;
            const auto count = w.text.find_first_not_of(latinLookalikes);
            const size_t n = count == std::string::npos ? w.text.size() : count;
            if (n < 2 || n > 6 || w.text.find_first_not_of(",.!?;:", n) != std::string::npos)
                continue;
            ++out.retries;
            auto alt = readRegion(api, gray, {extent(line), false, 0}, false);
            if (alt.words.size() != words.size())
                break;
            const auto& candidate = alt.words[i];
            if (candidate.confidence < 85 || alt.words[i - 1].text != words[i - 1].text ||
                alt.words[i + 1].text != words[i + 1].text ||
                (box(w) & box(candidate)).area() < .6 * box(w).area())
                break;
            std::string shape;
            for (size_t k = 0; k < n; ++k)
                shape += lowerCyrillic[latinLookalikes.find(w.text[k])];
            if (candidate.text == shape + w.text.substr(n)) {
                w = candidate;
                out.decisions.push_back("mixed script: matching glyphs on line retry");
            }
            break;
        }
    }
}

bool lowerRussian(const std::string& value) {
    if (value.empty() || value.size()%2)
        return false;
    for (size_t j = 0; j < value.size(); j += 2) {
        unsigned char a = value[j], b = value[j+1];
        if (!((a == 0xd0 && b >= 0xb0 && b <= 0xbf) ||
              (a == 0xd1 && ((b >= 0x80 && b <= 0x8f) || b == 0x91))))
            return false;
    }
    return true;
}

// A single pass cannot safely distinguish a decimal from a fused
// enumeration or an acronym from misread prose. Compare two line crops.
void verifyProseRuns(OcrResult& out, const cv::Mat& gray, const cv::Mat& pixels, LocalModels& models) {
    int budget = 3;
    for (auto& line : out.blocks) {
        auto& words = line.words;
        if (!budget || !models.enabled())
            return;
        if (line.light || line.kind == BlockKind::DisplayMath || words.size() < 4)
            continue;
        // A lower-case Latin lookalike can have high OCR confidence.
        // Confirm both neighbours and every glyph. Leave acronyms alone.
        for (size_t j = 1; budget && j + 1 < words.size(); ++j) {
            static const std::string latin = "acekoprxy";
            auto& w = words[j];
            const auto& left = words[j-1];
            const auto& right = words[j+1];
            if (w.kind != WordKind::Text || left.kind != WordKind::Text || right.kind != WordKind::Text ||
                !w.exponent.empty() || !w.suffix.empty() || w.text.size() < 3 || left.text.size() < 6 ||
                right.text.size() < 6 || left.text.find_first_of("\xd0\xd1") == std::string::npos ||
                right.text.find_first_of("\xd0\xd1") == std::string::npos)
                continue;
            const auto span = box(left) | box(right);
            const bool lookalike = w.text.size() <= 5 && w.text.find_first_not_of(latin) == std::string::npos;
            // A word box touching a different row may include a fraction
            // or superscript. Restrict its height to its line neighbours.
            const bool overlap = w.confidence < 60 && w.text.size() >= 4 &&
                w.text.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") == std::string::npos &&
                w.text.find_first_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos &&
                left.confidence >= 80 && right.confidence >= 80 && box(w).height > 1.3 * span.height &&
                box(w).x >= span.x && box(w).br().x <= span.br().x;
            if (!lookalike && !overlap)
                continue;
            --budget;
            auto read = [&](int gap) {
                cv::Mat patch;
                cv::cvtColor(pixels(pad(span, gap, pixels.size())), patch, cv::COLOR_BGR2GRAY);
                return models.read('H', patch, "");
            };
            auto result = read(4);
            if (result.empty() || result != read(8))
                continue;
            std::istringstream input(result);
            std::string first, middle, last, extra;
            if (!(input >> first >> middle >> last) || input >> extra ||
                first != left.text || last != right.text)
                continue;
            if (lookalike) {
                static const std::vector<std::string> russian = {"а","с","е","к","о","р","г","х","у"};
                std::string shape;
                for (char c : w.text)
                    shape += russian.at(latin.find(c));
                if (middle != shape)
                    continue;
            } else {
                auto stem = middle;
                if (stem.back() == ',' || stem.back() == '.')
                    stem.pop_back();
                if (stem.size() < 8 || stem.size() > 64 || !lowerRussian(stem))
                    continue;
            }
            w.text = middle;
            w.reason = "Cyrillic neighbours and glyphs verified twice";
        }
        if (!budget)
            break;
        bool suspect = false;
        for (size_t j = 1; j < words.size(); ++j) {
            const auto& token = words[j].text;
            const auto& prev = words[j-1].text;
            if (words[j].kind != WordKind::Text || token.size() < 3)
                continue;
            const bool list = j >= 2 && words[j-2].text.size() >= 2 && words[j-2].text.back() == ',' &&
                prev.size() == 2 && prev.back() == ',' &&
                std::isdigit(static_cast<unsigned char>(prev[0])) &&
                (token.find("и") != std::string::npos || token.find('.') != std::string::npos);
            const bool mixed = std::isdigit(static_cast<unsigned char>(token[0])) &&
                token.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 1) == std::string::npos;
            suspect |= list || mixed;
        }
        if (!suspect)
            continue;
        --budget;
        const auto text = blockText(line);
        auto area = pad(extent(line), 4, gray.size());
        cv::Mat enhanced;
        cv::cvtColor(pixels(area), enhanced, cv::COLOR_BGR2GRAY);
        auto reply = models.read('P', enhanced, text);
        if (reply.empty())
            continue;
        auto second = models.read('P', gray(pad(extent(line), 8, gray.size())), text);
        if (second.empty())
            second = models.read('P', gray(area), text);
        if (reply != second)
            continue;
        std::istringstream input(reply);
        size_t index, count;
        if (!(input >> index >> count) || index >= words.size() || !count ||
            count > 2 || count > words.size() - index)
            continue;
        auto& first = words[index];
        auto& last = words[index + count - 1];
        if (first.kind != WordKind::Text || last.kind != WordKind::Text ||
            !first.exponent.empty() || !last.exponent.empty() || !first.suffix.empty() ||
            !last.suffix.empty() || std::min(first.confidence, last.confidence) >= 92)
            continue;
        std::string replacement;
        std::getline(input >> std::ws, replacement);
        if (replacement.empty() || replacement.size() > 96)
            continue;
        if (count == 2) {
            const auto space = replacement.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 == replacement.size())
                continue;
            last.text = replacement.substr(space+1);
            replacement.resize(space);
            last.reason = "prose confirmed by two line crops";
        }
        first.text = replacement;
        first.reason = "prose confirmed by two line crops";
        out.decisions.push_back(first.reason);
    }
}

// Verify an uncertain reading, but never let untrusted markup enter the layout.
void checkFormula(Formula& f, const cv::Mat& source, LocalModels& models, OcrResult& out) {
    std::string hint = f.review ? f.candidateBase : f.base;
    const auto& exponent = f.review ? f.candidateExponent : f.exponent;
    if (!exponent.empty())
        hint += "^{" + exponent + "}";
    auto roi = pad(f.box, 5, source.size());
    const auto reply = models.read(hint.empty() ? 'F' : 'M', source(roi), hint);
    if (!f.review) {
        if (reply == "conflict") {
            f.review = true;
            f.reason = "geometry conflicts with neural reading";
        }
        out.decisions.push_back(reply == "match"      ? "model confirms geometry"
                                : reply == "conflict" ? f.reason
                                                      : "no conclusive model reading");
        return;
    }
    if (!hint.empty() && reply == "match") {
        f.review = false;
        f.base = f.candidateBase;
        f.exponent = f.candidateExponent;
        f.reason = "geometry and two RapidLaTeXOCR passes agree";
        out.decisions.push_back(f.reason);
    } else
        out.decisions.push_back("math candidate not confirmed");
}

void checkText(OcrResult& out, const cv::Mat& gray, LocalModels& models) {
    for (auto& line : out.blocks) {
        if (!models.enabled())
            break;
        auto& words = line.words;
        // At a line break there is no right-hand neighbour. Require two
        // readings of the preceding word and the same lower-case homoglyphs.
        if (!line.light && words.size() >= 2 && words.back().kind == WordKind::Text) {
            auto& tail = words.back();
            const auto& prev = words[words.size() - 2];
            if (tail.text.size() >= 2 && tail.text.size() <= 4 &&
                tail.text.find_first_not_of(latinLookalikes) == std::string::npos &&
                prev.text.find_first_of("\xd0\xd1") != std::string::npos && prev.confidence >= 85 &&
                tail.bounds.height <= prev.bounds.height) {
                auto pair = box(prev) | box(tail);
                auto first = models.read('H', gray(pad(pair, 5, gray.size())), "");
                std::string shape;
                for (char c : tail.text)
                    shape += lowerCyrillic[latinLookalikes.find(c)];
                if (first == prev.text + " " + shape &&
                    first == models.read('H', gray(pad(pair, 10, gray.size())), "")) {
                    tail.text = shape;
                    tail.reason = "end-of-line script verified by neighbour";
                }
            }
        }
        // A digit enumeration can have a fused final pair. Require the complete
        // line to agree twice, including every other digit and punctuation mark.
        if (!line.light && words.size() >= 5 && models.enabled()) {
            for (size_t j = 2; j < words.size(); ++j) {
                auto& w = words[j];
                if (w.kind != WordKind::Text || w.confidence >= 85 || w.text.find(')') == std::string::npos ||
                    words[j-1].text.size() != 2 || words[j-1].text.back() != ',' ||
                    !std::isdigit(static_cast<unsigned char>(words[j-1].text[0])))
                    continue;
                auto read = [&](int margin) {
                    return models.read('T', gray(pad(extent(line), margin, gray.size())), blockText(line));
                };
                auto reply = read(4);
                std::istringstream input(reply);
                std::string tag, left, right;
                size_t index;
                if (input >> tag >> index >> left >> right && tag == "pair" && index == j &&
                    left.size() == 1 && right.size() <= 4 && reply == read(8)) {
                    w.text = left + " и " + right;
                    w.reason = "digit enumeration confirmed by two line crops";
                    out.decisions.push_back(w.reason);
                }
                break;
            }
        }
        // A panel border may have merged with the first word. Re-read the
        // prefix at its neighbour's baseline, requiring the neighbour verbatim.
        if (!line.light && words.size() >= 2 && words[0].kind == WordKind::Text && words[0].confidence < 50 &&
            words[1].confidence >= 85 && words[1].text.size() >= 6 &&
            words[0].bounds.height > 1.45 * words[1].bounds.height) {
            auto next = box(words[1]);
            auto span = box(words[0]) | next;
            span.y = std::max(0, next.y - next.height * 3 / 4);
            span.height = std::min(gray.rows - span.y, next.height * 2);
            auto text = models.read('H', gray(pad(span, 6, gray.size())), "");
            auto space = text.find(' ');
            if (space != std::string::npos && text.substr(space + 1) == words[1].text &&
                text.find_first_of("0123456789") == std::string::npos) {
                words[0].text = text.substr(0, space);
                words[0].reason = "PP-OCRv5 prefix confirmed by neighbour";
            }
        }
        if (words.size() < 3 || line.kind == BlockKind::Item ||
            !std::all_of(words.begin(), words.end(), [](auto& w) { return w.kind == WordKind::Text; }))
            continue;
        if (line.light ||
            std::any_of(words.begin(), words.end(), [](auto& w) { return w.confidence < 90; })) {
            auto rect = pad(extent(line), 6, gray.size());
            cv::Mat crop = gray(rect);
            if (line.light) {
                crop = cv::Mat();
                cv::bitwise_not(gray(rect), crop);
            }
            auto reply = models.read('T', crop, blockText(line));
            if (reply == "same") {
                out.decisions.push_back("PP-OCRv5 line agrees");
            }
            size_t i;
            std::string replacement;
            std::istringstream input(reply);
            if (input >> i >> replacement && i < words.size() && words[i].confidence < 90 &&
                replacement.size() <= 96 && replacement.find_first_of("0123456789") == std::string::npos) {
                if (words[i].confidence >= 75) {
                    auto second = pad(extent(line), 10, gray.size());
                    if (line.light || models.read('T', gray(second), blockText(line)) != reply)
                        continue;
                }
                words[i].text = replacement;
                words[i].reason = "PP-OCRv5 single word verified by context";
                out.decisions.push_back(words[i].reason);
            }
        }
        // A small number in the gutter can fall outside Tesseract's line.
        // Recover it only if the entire remainder agrees with this line.
        if (!line.light && line.kind == BlockKind::Body && words.size() >= 4 &&
            words.front().text.find_first_of("0123456789") == std::string::npos &&
            std::all_of(words.begin(), words.end(), [](auto& w) { return w.kind == WordKind::Text; })) {
            auto r = extent(line);
            int padY = std::max(4, r.height / 3);
            int left = std::min(r.x, r.height * 3);
            if (left >= r.height && r.height < gray.rows * .04) {
                cv::Rect gutter(r.x - left, r.y, left, r.height);
                double lo, hi;
                cv::minMaxLoc(gray(gutter), &lo, &hi);
                if (hi - lo > 65 && cv::mean(gray(gutter))[0] > 140) {
                    auto wider = pad(r, padY, gray.size());
                    wider.width += wider.x - gutter.x;
                    wider.x = gutter.x;
                    auto text = models.read('H', gray(wider), "");
                    if (text.empty()) {
                        const int trim = cvRound(left * .2);
                        wider.x += trim;
                        wider.width -= trim;
                        text = models.read('H', gray(wider), "");
                    }
                    if (text.size() > 3 && text.front() >= '1' && text.front() <= '9' &&
                        text.substr(1, 2) == ") " && text.substr(3) == blockText(line)) {
                        words.insert(words.begin(), {text.substr(0, 2), bounds(gutter), 90});
                        line.kind = BlockKind::Item;
                    }
                }
            }
        }
    }
    // Spend only the remaining text budget, after ordinary word checks.
    for (auto& line : out.blocks) {
        const auto& words = line.words;
        if (!models.enabled() || words.size() < 2)
            continue;
        const bool prefix = line.kind == BlockKind::Body && !line.light && words.size() >= 3 &&
                            words[0].text == "B" && words[0].kind == WordKind::Text;
        const bool heading = line.kind == BlockKind::Heading && line.light &&
            std::any_of(words.begin(), words.end(), [](const OcrWord& word) {
                return word.text.size() >= 8 && word.confidence < 94;
            });
        if (!prefix && !heading)
            continue;
        auto area = prefix ? box(words[0]) | box(words[1]) | box(words[2]) : extent(line);
        auto read = [&](int margin) {
            cv::Mat cropped = gray(pad(area, margin, gray.size()));
            if (heading) {
                cv::Mat inverted;
                cv::bitwise_not(cropped, inverted);
                return models.read('H', inverted, "");
            }
            return models.read('H', cropped, "");
        };
        auto first = read(6);
        if (!first.empty() && confirmProse(line, first, read(10)))
            out.decisions.push_back("repeated prose reading confirmed");
    }
}

// If ordinary OCR already sees an encoded index, require the independent
// formula reader to confirm the same base, digit and vertical direction.
bool confirmIndex(OcrWord& word, const cv::Mat& gray, LocalModels& models) {
    const auto& token = word.text;
    if (token.size() < 3 || token.find_first_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") != 0)
        return false;
    static const std::string upper[] = {"⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"};
    static const std::string lower[] = {"₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"};
    for (int digit = 0; digit < 10; ++digit) {
        const bool sub = token.substr(1) == lower[digit];
        if (!sub && token.substr(1) != upper[digit])
            continue;
        auto hint = token.substr(0, 1) + (sub ? "_{" : "^{") + std::to_string(digit) + "}";
        if (models.read('M', gray(pad(box(word), 5, gray.size())), hint) != "match")
            return false;
        word.text.resize(1);
        word.kind = WordKind::Formula;
        word.subscript = sub;
        word.exponent = std::to_string(digit);
        word.reason = "OCR index confirmed by RapidLaTeXOCR";
        return true;
    }
    return false;
}

void insertMath(OcrResult& out, const ProcessedImage& page, const Formula& f, FormulaRegions* trace,
                bool definition = false) {
    const auto& full = page.fullSize;
    const double sx = double(page.pixels.cols) / full.cols, sy = double(page.pixels.rows) / full.rows;
    cv::Rect b(cvRound(f.box.x * sx), cvRound(f.box.y * sy), cvRound(f.box.width * sx),
               cvRound(f.box.height * sy));
    OcrBlock* target = nullptr;
    double best = 0;
    for (auto& l : out.blocks) {
        if (l.light)
            continue;
        for (const auto& w : l.words) {
            const auto r = box(w);
            const double area = (b & r).area();
            if (area > best && area > .24 * r.area()) {
                target = &l;
                best = area;
            }
        }
    }
    if (definition && (!target || target->words.size() < 2 || b.x > extent(*target).x + 4 * b.height))
        return;
    // A definition template may match the last glyph of a whole word
    // followed by a dash. Never discard the prefix of that word.
    if (definition && std::any_of(target->words.begin(), target->words.end(), [&](const auto& w) {
            const auto prior = box(w);
            return w.kind == WordKind::Text && !(prior & b).empty() && w.text.size() > 3 &&
                   prior.x + b.height < b.x;
        }))
        return;
    if (trace && definition)
        trace->push_back({"definition", f.box, f.box, full.size()});
    if (!target) {
        out.blocks.emplace_back();
        target = &out.blocks.back();
    }
    OcrWord replacement{f.base, bounds(b), 0, WordKind::Formula, f.exponent, {}, {}, f.reason};
    for (auto& line : out.blocks) {
        auto& words = line.words;
        words.erase(std::remove_if(words.begin(), words.end(),
                                   [&](const OcrWord& w) {
                                       const auto r = box(w);
                                       if ((r & b).area() <= .24 * r.area())
                                           return false;
                                       if (r.br().x > b.br().x + .10 * b.height) {
                                           const auto last = w.text.find_last_not_of(").,;:!?");
                                           if (last != std::string::npos && last + 1 < w.text.size())
                                               replacement.suffix = w.text.substr(last + 1);
                                       }
                                       return true;
                                   }),
                    words.end());
    }
    if (f.review) {
        replacement.kind = WordKind::Review;
        replacement.text = "[?]";
        auto area = pad(f.box, std::max(2, f.box.height / 10), full.size());
        cv::imencode(".png", full(area), replacement.crop);
    }
    target->words.push_back(std::move(replacement));
    std::stable_sort(target->words.begin(), target->words.end(),
                     [](auto& a, auto& b) { return a.bounds.x < b.bounds.x; });
    if (target->words.size() == 1 && !definition)
        target->kind = BlockKind::DisplayMath;
    prune(out.blocks);
}

// Confirm a terminal colon against the two isolated ink components.
// Preserve ambiguous punctuation and all numeric separators.
void checkTerminalDots(OcrResult& out, const cv::Mat& gray) {
    for (auto& line : out.blocks) {
        if (line.light || line.kind != BlockKind::Body || line.words.empty())
            continue;
        auto& last = line.words.back();
        if (last.text.empty() || !last.exponent.empty() || !last.suffix.empty())
            continue;
        bool colon = last.kind == WordKind::Text && last.confidence < 80 && last.text.back() == ':' &&
                     last.text.size() > 5 && last.text.find_first_of("0123456789") == std::string::npos;
        bool formula = last.kind == WordKind::Formula && last.reason == "formula OCR agreement" &&
                       last.text.find_first_of(".,:;") == std::string::npos;
        auto b = box(last);
        if ((!colon && !formula) || b.height < 24 || b.width < b.height)
            continue;
        auto roi = pad(b, std::clamp(b.height / 8, 4, 12), gray.size());
        cv::Mat ink, labels, stats, centers;
        cv::threshold(gray(roi), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        int n = cv::connectedComponentsWithStats(ink, labels, stats, centers);
        std::vector<cv::Rect> dots;
        int right = 0;
        for (int i = 1; i < n; ++i) {
            cv::Rect r(stats.at<int>(i, 0), stats.at<int>(i, 1),
                       stats.at<int>(i, 2), stats.at<int>(i, 3));
            r += roi.tl();
            if (r.x >= b.br().x - .27 * b.height && r.x < b.br().x &&
                r.height >= .055 * b.height && r.height <= .25 * b.height &&
                r.width >= .7 * r.height && r.width <= 1.35 * r.height &&
                stats.at<int>(i, cv::CC_STAT_AREA) >= .5 * r.area())
                dots.push_back(r);
            else
                right = std::max(right, r.br().x);
        }
        if (dots.empty() || dots.front().x - right < .045 * b.height)
            continue;
        if (colon && dots.size() == 1 && dots[0].br().y >= b.br().y - .12 * b.height) {
            last.text.back() = '.';
            out.decisions.push_back("one terminal dot confirmed");
        } else if (formula && dots.size() == 2 && std::abs(dots[0].x - dots[1].x) <= 2 &&
                   std::abs(dots[0].height - dots[1].height) <= 2 &&
                   std::abs(dots[0].y - dots[1].y) > .20 * b.height &&
                   std::abs(dots[0].y - dots[1].y) < .68 * b.height) {
            last.suffix = ":";
            out.decisions.push_back("terminal colon confirmed");
        }
    }
}

// A projected mouse pointer has an outlined diagonal, a hollow centre
// and a short stem below the arrow. A low-confidence letter alone is not evidence.
bool pointerShape(const cv::Mat& gray, const OcrWord& word, bool isolated = false) {
    auto r = box(word) & cv::Rect({}, gray.size());
    if (word.kind != WordKind::Text || word.confidence >= 75 || word.text.size() > 2 ||
        r.height < 18 || r.height > gray.rows * .045 || r.width < .43 * r.height ||
        r.width > .78 * r.height)
        return false;
    cv::Mat tile;
    cv::resize(gray(r), tile, {10, 12}, 0, 0, cv::INTER_AREA);
    auto pixel = [&](int x, int y) { return int(tile.at<unsigned char>(y, x)); };
    if (!isolated && r.height >= 18 && pixel(3, 6) - pixel(0, 6) > 25 &&
        pixel(8, 1) - pixel(0, 1) > 25 && pixel(3, 5) - pixel(3, 10) > 25 &&
        pixel(4, 6) - pixel(4, 9) > 25 && pixel(2, 11) - pixel(6, 11) >= 12 &&
        pixel(0, 6) > 120 && pixel(3, 6) > 175)
        return true;
    if ((isolated || word.text == "ь" || word.text == "Oo") && pixel(3, 6) - pixel(0, 6) > 38 &&
        pixel(8, 1) - pixel(0, 1) > 38 && pixel(3, 5) - pixel(3, 10) > 50 &&
        pixel(4, 6) - pixel(4, 9) > 50 && pixel(2, 11) - pixel(6, 11) >= 12)
        return true;
    // The bottom of a higher resolution arrow can end in empty
    // space under its left half. Check the narrowing triangular opening.
    if (isolated && pixel(3, 6) - pixel(0, 6) > 50 && pixel(8, 1) - pixel(0, 1) > 35 &&
        pixel(4, 6) - pixel(4, 9) > 50 && pixel(2, 11) - pixel(6, 11) > 45 &&
        pixel(7, 3) - pixel(7, 6) > 25)
        return true;
    if (pixel(3, 6) - pixel(0, 6) < 55 || pixel(4, 6) - pixel(4, 9) < 55 ||
        pixel(2, 11) - pixel(6, 11) < 45)
        return false;
    int diagonal = 0;
    for (int y = 2; y <= 6; ++y) {
        const int edge = std::min(pixel(y + 1, y), pixel(y + 2, y));
        diagonal += pixel(y + 3, y - 1) - edge > 38;
    }
    return diagonal >= 4;
}

// A cursor between two words can be segmented as an extra letter.
// Only split if two neural readings agree on every other character and
// the suspected letter is a hollow arrow in the original image.
void splitOccludedWords(OcrResult& out, const cv::Mat& gray, LocalModels& models) {
    int budget = 2;
    for (auto& line : out.blocks) {
        if (line.light || line.kind != BlockKind::Body)
            continue;
        for (auto& word : line.words) {
            if (!budget || !models.enabled())
                return;
            const auto& text = word.text;
            if (word.kind != WordKind::Text || word.confidence >= 80 || text.size() < 14 ||
                text.size() > 64 || text.size() % 2 || !word.exponent.empty() || !word.suffix.empty())
                continue;
            const auto r = box(word);
            if (!lowerRussian(text) || r.height < 18 || r.width < 3*r.height ||
                (r & cv::Rect({}, gray.size())) != r)
                continue;
            auto roi = pad(r, 5, gray.size());
            cv::Mat mask, labels, stats, centers;
            auto threshold = cv::threshold(gray(roi), mask, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
            cv::threshold(gray(roi), mask, threshold + 12, 255, cv::THRESH_BINARY_INV);
            auto count = cv::connectedComponentsWithStats(mask, labels, stats, centers);
            for (int k = 1; k < count; ++k) {
                cv::Rect part(stats.at<int>(k, cv::CC_STAT_LEFT), stats.at<int>(k, cv::CC_STAT_TOP),
                              stats.at<int>(k, cv::CC_STAT_WIDTH), stats.at<int>(k, cv::CC_STAT_HEIGHT));
                part += roi.tl();
                double position = (part.x + .5*part.width - r.x) / r.width;
                if (position < .17 || position > .83 || part.height >= .87*r.height ||
                    !pointerShape(gray, OcrWord{"", bounds(part), 0}, true))
                    continue;
                --budget;
                auto read = [&](int margin) {
                    return models.read('H', gray(pad(r, margin, gray.size())), "");
                };
                auto joined = read(4);
                if (joined.size() + 2 == text.size() && joined == read(8)) {
                    for (size_t pos = 6; pos + 8 <= text.size(); pos += 2) {
                        if (std::abs(position - (pos+1.) / text.size()) > .12 ||
                            joined != text.substr(0, pos) + text.substr(pos+2))
                            continue;
                        word.text = joined.substr(0, pos) + " " + joined.substr(pos);
                        word.reason = "cursor between confirmed words";
                        out.decisions.push_back(word.reason);
                        break;
                    }
                }
                break;
            }
        }
    }
}

// Navigation controls form groups of short parallel strokes. Only
// suppress text directly overlapping one of several such groups.
void discardControls(OcrResult& out, const cv::Mat& gray) {
    const int top = int(.96 * gray.rows);
    const int left = gray.cols / 2;
    const auto band = gray(cv::Range(top, gray.rows), cv::Range(left, gray.cols));
    cv::Mat ink, labels, stats, centers;
    cv::threshold(band, ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
    std::vector<cv::Rect> groups;
    for (int k = 1; k < count; ++k) {
        cv::Rect dash(left + stats.at<int>(k, cv::CC_STAT_LEFT), top + stats.at<int>(k, cv::CC_STAT_TOP),
                      stats.at<int>(k, cv::CC_STAT_WIDTH), stats.at<int>(k, cv::CC_STAT_HEIGHT));
        if (dash.width < .005 * gray.cols || dash.width > .02 * gray.cols ||
            dash.width < 3 * dash.height || dash.height < 2)
            continue;
        auto found = std::find_if(groups.begin(), groups.end(), [&](const auto& g) {
            return std::abs(g.x - dash.x) <= .6 * dash.width;
        });
        if (found == groups.end())
            groups.push_back(dash);
        else
            *found |= dash;
        if (groups.size() > 32)
            return;
    }
    groups.erase(std::remove_if(groups.begin(), groups.end(), [](const auto& g) {
        return g.height < .6 * g.width || g.height > 3 * g.width;
    }), groups.end());
    if (groups.size() < 3)
        return;
    for (auto& line : out.blocks) {
        auto& words = line.words;
        words.erase(std::remove_if(words.begin(), words.end(), [&](const OcrWord& w) {
            const auto r = box(w) & cv::Rect({}, gray.size());
            if (r.empty() || w.kind != WordKind::Text || w.text.size() > 5 || r.y < top ||
                r.width > .035 * gray.cols || r.height > .024 * gray.rows || w.confidence >= 90)
                return false;
            double low;
            cv::minMaxLoc(gray(r), &low);
            return low > 100 && std::any_of(groups.begin(), groups.end(), [&](const auto& g) {
                return (pad(g, g.width / 2, gray.size()) & r).area() > .6 * r.area();
            });
        }), words.end());
    }
    prune(out.blocks);
}

// An isolated review crop may be an arrow. Keep it unless there is
// exactly one foreground object and it has the outline of a cursor.
bool reviewPointer(const OcrBlock& line, const cv::Mat& gray) {
    if (line.words.size() != 1 || line.words[0].kind != WordKind::Review)
        return false;
    const auto r = box(line.words[0]) & cv::Rect({}, gray.size());
    if (r.empty() || r.width > r.height || r.height > .065 * gray.rows)
        return false;
    cv::Mat ink;
    cv::threshold(gray(r), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::Mat labels;
    if (cv::connectedComponents(ink, labels) != 2)
        return false;
    auto glyph = cv::boundingRect(ink);
    if (glyph.x == 0 || glyph.y == 0 || glyph.br().x >= r.width || glyph.br().y >= r.height)
        return false;
    return pointerShape(gray, OcrWord{"", bounds(glyph + r.tl()), 0}, true);
}

void discardProjectionArtifacts(OcrResult& out, const cv::Mat& gray) {
    for (auto& line : out.blocks) {
        auto& words = line.words;
        auto r = extent(line) & cv::Rect({}, gray.size());
        if (!line.light) {
            const bool prose = words.size() >= 3;
            words.erase(std::remove_if(words.begin(), words.end(), [&](const auto& w) {
                if (w.kind != WordKind::Text || w.text != "|" || w.bounds.width >= .008*gray.cols ||
                    w.bounds.x < .85 * gray.cols)
                    return false;
                const auto patch = box(w) & cv::Rect({}, gray.size());
                if (patch.empty())
                    return false;
                double low, high;
                cv::minMaxLoc(gray(patch), &low, &high);
                if (high >= 175 || high - low >= 45)
                    return false;
                if (prose && patch.height >= 4 * patch.width)
                    return true;
                // Require a continuous narrow shadow beyond both ends
                // of a short OCR fragment, including standalone marks.
                const int gap = std::max(gray.rows / 20, patch.width * 3);
                if (patch.y < gap || patch.br().y + gap > gray.rows)
                    return false;
                const auto band = gray(cv::Rect(patch.x, patch.y-gap, patch.width, patch.height+2*gap));
                cv::Mat rowMean;
                cv::reduce(band, rowMean, 1, cv::REDUCE_AVG);
                return cv::countNonZero(rowMean > high+10) == 0;
            }), words.end());
            if (words.empty())
                continue;
            r = extent(line) & cv::Rect({}, gray.size());
        }
        if (r.empty() || !std::all_of(words.begin(), words.end(), [](const auto& w) {
                return w.kind == WordKind::Text;
            }))
            continue;
        // A rounded panel corner can look like a detached parenthesis.
        // Its left edge is bright, and the shadow fills the entire right edge.
        if (words.size() == 1 && words.front().text == ")" && confidence(line) < 75 &&
            r.x > .88 * gray.cols && r.height < .05 * gray.rows && r.width >= 6) {
            cv::Mat grid;
            cv::resize(gray(r), grid, {3, 3}, 0, 0, cv::INTER_AREA);
            double left, right;
            cv::minMaxLoc(grid.col(0), &left, nullptr);
            cv::minMaxLoc(grid.col(2), nullptr, &right);
            if (left - right > 25 && grid.at<uchar>(0, 1) - grid.at<uchar>(2, 1) > 20) {
                words.clear();
                out.decisions.push_back("panel corner");
                continue;
            }
        }
        // Strips of a panel border have nearly uniform rows even when
        // their top and bottom have very different colours.
        if (!line.light && confidence(line) < 45 && r.height < .04 * gray.rows &&
            ((r.y == 0 && r.width < .05 * gray.cols) || (r.width > 8 * r.height && r.height < .01 * gray.rows) ||
             (words.size() >= 2 && r.width < r.height && r.x < .15 * gray.cols))) {
            cv::Mat rowMean, residual;
            cv::reduce(gray(r), rowMean, 1, cv::REDUCE_AVG);
            cv::absdiff(gray(r), cv::repeat(rowMean, 1, r.width), residual);
            if (cv::mean(residual)[0] < 4 && cv::mean(gray(r))[0] < 210) {
                words.clear();
                out.decisions.push_back("uniform border rows");
                continue;
            }
        }
        // The small navigation buttons are clustered at the lower right.
        // Exclude numbers, single symbols and high-contrast ink.
        auto faintIcon = [&] {
            const auto& text = words.front().text;
            const auto letters = std::count_if(text.begin(), text.end(), [](unsigned char c) {
                return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == 0xd0 || c == 0xd1;
            });
            if (letters < 2 || letters > 3 || text.find_first_of("0123456789=+-%") != std::string::npos)
                return false;
            double low, high;
            cv::minMaxLoc(gray(r), &low, &high);
            if (low <= 75 || high - low <= 40 || high - low >= 155)
                return false;
            // Keep a faint label when separate letter bodies are visible.
            cv::Mat components, stats, centers;
            int count = cv::connectedComponentsWithStats(gray(r) < (low + high) / 2,
                                                          components, stats, centers);
            int bodies = 0;
            for (int i = 1; i < count; ++i)
                if (stats.at<int>(i, cv::CC_STAT_HEIGHT) >= .55 * r.height)
                    ++bodies;
            return bodies < 2;
        };
        const bool navigation = r.x > .63 * gray.cols && r.y > .95 * gray.rows &&
            r.width < .045 * gray.cols && r.height < .022 * gray.rows &&
            words.size() == 1 && confidence(line) < 78 && r.width <= 1.7 * r.height &&
            faintIcon();
        const bool rule = !line.light && confidence(line) < 42 && r.height < .018 * gray.rows &&
            cv::mean(gray(r))[0] < 105 && (r.width > 8 * r.height || r.height < .006 * gray.rows);
        // Some panel edges are reported as tiny text, even percentages.
        // Confirm there is no visible ink before removing such a box.
        bool flat = false;
        if (words.size() == 1 && r.height < .006 * gray.rows && confidence(line) < 65) {
            double low, high;
            cv::minMaxLoc(gray(r), &low, &high);
            flat = high < 135 && high - low < 24;
        }
        // A strip of frame can produce several apparent letters, all in
        // one solid component. Keep real text with separate letter bodies.
        if (!line.light && confidence(line) < 45 && r.height < .035 * gray.rows &&
            (r.width > 5*r.height || (r.width < r.height*1.25 && r.height < .014*gray.rows) ||
             (words.size() > 1 && r.width < r.height)) &&
            std::none_of(words.begin(), words.end(), [](const auto& w) {
                return w.text.find_first_of("0123456789=+-") != std::string::npos;
            })) {
            cv::Mat ink, labels, stats, centers;
            cv::threshold(gray(r), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
            int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
            for (int i = 1; i < count; ++i) {
                if (stats.at<int>(i, cv::CC_STAT_WIDTH) >= .98 * r.width &&
                    stats.at<int>(i, cv::CC_STAT_AREA) > .43 * r.area() &&
                    (r.width > 5*r.height || words.size() > 1 || words.front().text.size() > 1))
                    flat = true;
            }
        }
        if (navigation || rule || flat) {
            words.clear();
            out.decisions.push_back(navigation ? "projection controls" : "thin panel border");
            continue;
        }
        if (words.size() > 2 && words.front().text == "|" && line.light &&
            words.front().bounds.width * 4 < words.front().bounds.height)
            words.erase(words.begin());
        const auto& last = words.back();
        if ((words.size() == 1 || last.text == "ь" || last.bounds.x - box(words[words.size() - 2]).br().x > last.bounds.height) &&
            pointerShape(gray, last, words.size() == 1)) {
            words.pop_back();
            out.decisions.push_back("projected cursor");
        }
    }
    prune(out.blocks);
}

void clean(OcrResult& out) {
    for (auto& line : out.blocks) {
        auto& words = line.words;
        auto r = extent(line);
        // A re-read banner can leave an isolated piece of the panel edge.
        if (!line.light && confidence(line) < 35 && words.size() <= 2 &&
            std::all_of(words.begin(), words.end(),
                        [](auto& w) {
                            return w.kind == WordKind::Text && w.text.size() == 1 &&
                                   (w.bounds.width > 1.8 * w.bounds.height || w.text == "\\");
                        }) &&
            std::any_of(out.blocks.begin(), out.blocks.end(), [&](auto& b) {
                if (b.kind != BlockKind::Heading || !b.light)
                    return false;
                const auto title = extent(b);
                return std::abs(center(title) - center(r)) < .45 * title.height &&
                       r.x - title.br().x > title.height * 1.5;
            })) {
            out.decisions.push_back("isolated panel edge beside heading");
            words.clear();
            continue;
        }
        if (!line.light && std::all_of(words.begin(), words.end(), [](const OcrWord& w) {
                return w.kind == WordKind::Text &&
                       (w.text.find_first_not_of("—_-") == std::string::npos ||
                        w.bounds.height > 6 * w.bounds.width ||
                        (w.confidence < 35 && w.bounds.width > 15 * w.bounds.height));
            })) {
            words.clear();
            continue;
        }
        // A single vertical stroke at a prose boundary may be the panel side.
        // Leave matching bars, code and mathematical expressions alone.
        if (words.size() >= 3 && (words.front().text == "|" || words.back().text == "|") &&
            std::count_if(words.begin(), words.end(),
                          [](const auto& w) { return w.text.find('|') != std::string::npos; }) == 1) {
            const bool leading = words.front().text == "|";
            const auto& bar = leading ? words.front() : words.back();
            const auto& near = words[leading ? 1 : words.size() - 2];
            if (bar.kind == WordKind::Text && near.kind == WordKind::Text && near.text.size() >= 6 &&
                near.text.find_first_of("\xd0\xd1") != std::string::npos &&
                (bar.bounds.width * 4 < bar.bounds.height ||
                 (bar.confidence < 65 && bar.bounds.height < near.bounds.height * .6)))
                words.erase(leading ? words.begin() : words.end() - 1);
        }
        // Short, very uncertain OCR fragments between a panel and its title.
        // Require an implausibly wide single glyph and a compressed neighbour.
        if (words.size() == 2 && confidence(line) < 20 && r.width < out.imageWidth * .12 &&
            words.front().kind == WordKind::Text && words.back().kind == WordKind::Text &&
            words.front().text.size() <= 2 && words.front().bounds.width > 4 * words.front().bounds.height &&
            words.back().text.size() >= 4 && words.back().bounds.width < 1.6 * words.back().bounds.height &&
            std::any_of(
                out.blocks.begin(), out.blocks.end(),
                [&](const auto& b) {
                    return b.kind == BlockKind::Heading && extent(b).width > r.width * 2 &&
                           std::abs(center(extent(b)) - center(r)) < 4 * r.height;
                })) {
            words.clear();
            continue;
        }
        if (words.size() > 2 && words.back().text == "|" &&
            words.back().bounds.width * 8 < words.back().bounds.height &&
            words[words.size() - 2].text.find_first_of(".,;:") != std::string::npos)
            words.pop_back();
        bool edge = r.y < out.imageHeight * .07 || r.br().y > out.imageHeight * .91;
        // A sloping edge can yield one extremely wide glyph and a detached dash.
        if (edge && words.size() == 2 && r.y < .02 * out.imageHeight && words[0].kind == WordKind::Text &&
            words[1].kind == WordKind::Text && words[0].bounds.x < .01 * out.imageWidth &&
            words[0].bounds.width > 16 * words[0].bounds.height &&
            words[0].bounds.width > .35 * out.imageWidth && words[0].confidence < 50 &&
            words[1].bounds.height < .3 * r.height && words[1].text == "—") {
            out.decisions.push_back("slanted frame at page edge");
            words.clear();
            continue;
        }
        if (edge && confidence(line) < 40 &&
            (words.size() >= 3 || (r.width > out.imageWidth * .92 && r.width > 18 * r.height)) &&
            (r.width > out.imageWidth * .4 || r.height < out.imageHeight * .02) &&
            std::all_of(words.begin(), words.end(), [](auto& w) { return w.kind == WordKind::Text; })) {
            out.decisions.push_back("low-confidence frame line");
            words.clear();
            continue;
        }
        words.erase(std::remove_if(words.begin(), words.end(),
                                   [&](auto& w) {
                                       if (w.kind != WordKind::Text)
                                           return false;
                                       auto b = box(w);
                                       bool lineArtifact = b.width > 10 * b.height && w.confidence < 42 &&
                                                           (w.text.find("——") != std::string::npos ||
                                                            w.text.find("___") != std::string::npos);
                                       if (lineArtifact)
                                           out.decisions.push_back("decorative rule");
                                       return lineArtifact;
                                   }),
                    words.end());
    }
    prune(out.blocks);
}

void markers(OcrResult& out, const cv::Mat& gray, tesseract::TessBaseAPI& api) {
    for (auto& line : out.blocks) {
        if (line.words.size() < 2 || line.light)
            continue;
        auto& word = line.words.front();
        auto r = box(word);
        const bool split = r.width < .7 * r.height && line.words.size() > 2 &&
                           line.words[1].kind == WordKind::Text &&
                           line.words[1].bounds.width < .5 * r.height &&
                           std::abs(line.words[1].bounds.y - r.y) < .2 * r.height;
        if (split)
            r |= box(line.words[1]);
        // Repeated left-aligned variables are not numbered list markers.
        if (line.words[split ? 2 : 1].text == "=")
            continue;
        if (word.kind != WordKind::Text || r.width < .7 * r.height || r.width > 1.45 * r.height ||
            r.height < 14 || r.width > gray.cols * .08 || line.words[split ? 2 : 1].bounds.x < r.br().x)
            continue;
        const auto outer = pad(r, r.height / 4, gray.size());
        if (cv::mean(gray(outer))[0] - cv::mean(gray(r))[0] < 22)
            continue;
        if (std::none_of(out.blocks.begin(), out.blocks.end(), [&](auto& other) {
                if (&other == &line || other.words.size() < 2)
                    return false;
                auto a = box(other.words.front());
                return std::abs(a.x - r.x) < r.width * .45 && std::abs(a.width - r.width) < .35 * r.width;
            }))
            continue;
        line.kind = BlockKind::Item;
        if (split) {
            line.words.erase(line.words.begin() + 1);
            word.bounds = bounds(r);
        }
        word.text = "•";
        cv::Rect inner(r.x + r.width * .21, r.y + r.height * .17, r.width * .58, r.height * .66);
        cv::Mat digit;
        cv::resize(gray(inner), digit, {136, 160}, 0, 0, cv::INTER_CUBIC);
        double lo, hi;
        cv::minMaxLoc(digit, &lo, &hi);
        if (hi - lo < 100 || out.retries >= retryLimit)
            continue;
        cv::threshold(digit, digit, lo + .65 * (hi - lo), 255, cv::THRESH_BINARY_INV);
        // A highlight on a solid bullet is smaller than the numeral.
        cv::Mat labels, stats, centers;
        const int count = cv::connectedComponentsWithStats(255 - digit, labels, stats, centers);
        int largest = 0;
        for (int i = 1; i < count; ++i)
            if (!largest || stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(largest, cv::CC_STAT_AREA))
                largest = i;
        if (!largest || stats.at<int>(largest, cv::CC_STAT_HEIGHT) < digit.rows * .43)
            continue;
        cv::Mat stroke = labels == largest;
        cv::Rect ink = cv::boundingRect(stroke);
        cv::Mat columns;
        cv::reduce(stroke(ink), columns, 0, cv::REDUCE_SUM, CV_32S);
        double stem;
        cv::minMaxLoc(columns, nullptr, &stem);
        // A narrow glyph with a continuous vertical stem cannot be a diagonal seven.
        const bool straight = stem / 255. >= .90 * ink.height && ink.width < .7 * ink.height;
        api.SetPageSegMode(tesseract::PSM_SINGLE_CHAR);
        api.SetVariable("tessedit_char_whitelist", "0123456789");
        api.SetImage(digit.data, digit.cols, digit.rows, 1, static_cast<int>(digit.step));
        ++out.retries;
        std::unique_ptr<char[]> number(api.GetUTF8Text());
        api.SetVariable("tessedit_char_whitelist", "");
        if (number && number[0] >= '0' && number[0] <= '9' && number[1] == '\n')
            word.text = std::string(1, number[0] == '7' && straight ? '1' : number[0]) + ".";
    }
}

// A persistent gutter with at least two lines on each side distinguishes
// columns from centered headings or an isolated short line.
void orderBlocks(std::vector<OcrBlock>& blocks, int width) {
    std::stable_sort(blocks.begin(), blocks.end(),
                     [](auto& a, auto& b) { return center(extent(a)) < center(extent(b)); });
    auto start = blocks.begin();
    while (start != blocks.end()) {
        auto side = [width](const OcrBlock& b) {
            auto r = extent(b);
            if (r.br().x < width * .48)
                return 1;
            if (r.x > width * .52)
                return 2;
            return 0;
        };
        auto end = std::find_if(start, blocks.end(), [&](auto& b) { return !side(b); });
        auto left = std::count_if(start, end, [&](auto& b) { return side(b) == 1; });
        if (left >= 2 && end - start - left >= 2) {
            for (auto it = start; it != end; ++it)
                it->column = side(*it);
            std::stable_sort(start, end, [](auto& a, auto& b) { return a.column < b.column; });
        }
        if (end == blocks.end())
            break;
        start = end + 1;
    }
    // Merge consecutive lines of a light heading only when their gap is small.
    for (size_t i = 1; i < blocks.size();) {
        auto& a = blocks[i - 1];
        auto& b = blocks[i];
        if (a.words.front().reason != "PP-OCRv5 panel" && b.words.front().reason != "PP-OCRv5 panel" &&
            a.kind == BlockKind::Heading && b.kind == a.kind && b.column == a.column &&
            extent(b).y - extent(a).br().y < 1.1 * extent(b).height) {
            a.words.insert(a.words.end(), b.words.begin(), b.words.end());
            blocks.erase(blocks.begin() + i);
        } else
            ++i;
    }
}

// Look in the space between recognized lines for parallel display rows
// missed by both word OCR and relation detection. A pointer can connect
// the two rows in a contour mask, so group by horizontal ink density.
// Never replace recognized content or invent a transcription.
void preserveUncoveredRows(OcrResult& out, const cv::Mat& gray) {
    if (gray.cols < 500 || out.blocks.size() < 2)
        return;
    std::vector<cv::Rect> lines;
    for (const auto& b : out.blocks)
        if (!b.words.empty())
            lines.push_back(extent(b) & cv::Rect({}, gray.size()));
    std::sort(lines.begin(), lines.end(), [](auto a, auto b) { return a.y < b.y; });
    int top = 0;
    for (auto line : lines) {
        const int y = top;
        top = std::max(top, line.br().y);
        const int gap = line.y - y;
        if (!y || gap < gray.cols / 12 || gap > gray.rows / 2)
            continue;
        const int margin = gray.cols / 12;
        auto area = cv::Rect(margin, y, gray.cols - 2 * margin, gap);
        auto paper = gray(area);
        cv::Mat bg, ink;
        int window = std::max(9, gray.cols / 50);
        cv::blur(paper, bg, {window, window});
        // Use the paper level over the gap, since a bold stroke can itself
        // lower its local mean below the light-background threshold.
        if (cv::mean(paper)[0] < 145)
            continue;
        ink = bg - paper > 28;
        std::vector<cv::Rect> rows;
        for (int j = 0; j < gap; ++j) {
            if (cv::countNonZero(ink.row(j)) < .025 * paper.cols)
                continue;
            if (rows.empty() || j - rows.back().br().y > gray.cols / 120)
                rows.emplace_back(0, j, paper.cols, 1);
            else
                rows.back().height = j - rows.back().y + 1;
        }
        if (rows.size() != 2)
            continue;
        for (auto& row : rows)
            row = cv::boundingRect(ink(row)) + row.tl();
        auto a = rows.front(), b = rows.back();
        const int h = std::max(a.height, b.height);
        if (h < gray.cols / 60 || std::min(a.height, b.height) < .7 * h || b.y - a.br().y > 2 * h ||
            a.width < paper.cols * .3 || a.width < 5 * h || std::abs(a.width - b.width) > h ||
            std::abs(a.x - b.x) > h || std::abs(a.x + a.width / 2 - paper.cols / 2) > paper.cols / 10 ||
            std::min(a.x, b.x) < h || std::max(a.br().x, b.br().x) > paper.cols - h || a.y < h / 4 ||
            gap - b.br().y < h / 4)
            continue;
        for (auto row : rows) {
            auto r = row + area.tl();
            OcrWord mark{"[?]", bounds(r), 0, WordKind::Review, {}, {}, {}, "uncovered paired display"};
            if (cv::imencode(".png", gray(pad(r, h / 6, gray.size())), mark.crop))
                out.blocks.push_back({{std::move(mark)}, BlockKind::DisplayMath});
        }
    }
}

// Treat short ambiguous tokens as images only when the page itself contains
// mathematical notation. Never infer a variable from a similar-looking digit.
void protectInlineMath(OcrResult& out, const cv::Mat& gray, LocalModels* models) {
    std::string confirmed;
    bool math = false;
    for (const auto& line : out.blocks) {
        math |= line.kind == BlockKind::DisplayMath;
        for (const auto& w : line.words)
            if (w.kind == WordKind::Formula) {
                math = true;
                confirmed += " " + w.text;
            }
    }
    // A definition can contain only inline functions, possibly enclosed
    // in another set of parentheses and separated by a conjunction.
    auto functionShape = [](const std::string& token) {
        const auto start = token.rfind("(", 0) == 0 ? 1u : 0u;
        const auto left = token.find('(', start);
        if (left == std::string::npos || left <= start || left > start + 3)
            return false;
        const auto right = token.find(')', left + 1);
        return right != std::string::npos && right > left + 1 && right <= left + 5 &&
               token.find_first_not_of(").,;:!?", right) == std::string::npos;
    };
    if (!math) {
        for (const auto& line : out.blocks)
            if (std::count_if(line.words.begin(), line.words.end(), [&](const auto& w) {
                    return w.kind == WordKind::Text && w.confidence < 90 && functionShape(w.text);
                }) >= 2)
                math = true;
    }
    if (!math)
        return;
    auto prose = [](const OcrWord& w) {
        return w.kind == WordKind::Text && w.text.size() >= 6 &&
               w.text.find_first_of("\xd0\xd1") != std::string::npos;
    };
    for (auto& line : out.blocks) {
        auto& words = line.words;
        if (line.kind == BlockKind::DisplayMath || words.size() < 2 ||
            !std::any_of(words.begin(), words.end(), prose))
            continue;
        for (size_t i = 0; i < words.size(); ++i) {
            auto& w = words[i];
            if (w.kind != WordKind::Text || w.text.empty() || w.text.size() > 10 || !w.exponent.empty() ||
                !w.suffix.empty())
                continue;
            const auto r = box(w);
            if (r.empty() || (r & cv::Rect({}, gray.size())) != r || r.width > 5 * r.height)
                continue;
            const auto t = w.text;
            const auto stem = t.substr(0, t.find_first_of(".,;:!?"));
            const bool function = functionShape(t) && (w.confidence < 92 ||
                                                       stem.find_first_of("0123456789") != std::string::npos);
            // In a pair of inline variables, preserve an uncertain second
            // symbol with a detached accent instead of emitting a prose word.
            const bool paired = i >= 2 && words[i-1].text == "и" &&
                words[i-2].kind != WordKind::Text && w.confidence < 75 &&
                stem.size() <= 4 && t.size() == stem.size()+1 &&
                t.find_first_of(".,;:") == stem.size() && r.width < 1.6*r.height;
            if (!function && !paired && (!i || !prose(words[i - 1])))
                continue;
            const bool straySign = (stem == "©" || stem == "®" || stem == "&") && w.confidence < 80;
            const bool broken = !stem.empty() && stem.size() <= 2 && t.size() >= stem.size() + 2 &&
                                t.find_first_not_of(".,;:", stem.size()) == std::string::npos &&
                                t.substr(stem.size()) != "..." && w.confidence < 70;
            const bool fragment = i + 1 == words.size() && stem.size() <= 3 && !stem.empty() &&
                                  stem.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") == std::string::npos &&
                                  w.confidence < 65 && t.size() > stem.size();
            const bool digits = !stem.empty() && stem.size() <= 2 &&
                                stem.find_first_not_of("0123456789") == std::string::npos &&
                                (stem == t || stem.size() + 1 == t.size());
            const bool joined = w.confidence < 75 && i+1 < words.size() &&
                words[i+1].kind == WordKind::Formula && t.size() > 2 &&
                t.compare(t.size()-2, 2, "и") == 0;
            const bool dangling = w.confidence < 85 && t.size() >= 3 &&
                t[t.size()-2] == '-' && t.find_first_of(".,;:!?") == t.size()-1 &&
                stem.size() <= 3 && !std::isdigit(static_cast<unsigned char>(t[0]));
            if (!function && !broken && !fragment && !digits && !straySign && !paired && !joined && !dangling)
                continue;
            cv::Mat crop = gray(pad(r, std::max(3, r.height / 9), gray.size())).clone();
            if (cv::mean(crop)[0] < 145)
                cv::bitwise_not(crop, crop);
            cv::Mat ink;
            cv::threshold(crop, ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
            if (cv::countNonZero(ink) < .02 * ink.total())
                continue;
            if (digits || paired || joined) {
                // A detached accent or a glyph at lower-case height contradicts
                // a full-height digit. Do not mask ordinary counts or decimals.
                auto prev = box(words[i - 1]);
                bool accent = false;
                for (int y = ink.rows / 5; y < ink.rows / 2; ++y)
                    if (!cv::countNonZero(ink.row(y)) &&
                        cv::countNonZero(ink.rowRange(0, y)) > .025 * ink.total() &&
                        cv::countNonZero(ink.rowRange(y, ink.rows)) > .08 * ink.total())
                        accent = true;
                const bool small = r.height <= prev.height * 1.08 && r.width >= .76 * r.height &&
                                   r.width <= 1.24 * r.height && w.confidence < 94;
                bool lowered = false;
                if (digits && w.confidence < 50 && i+1 < words.size() && words[i+1].text == "—") {
                    // A second substantial body below the first baseline
                    // contradicts the purported decimal point.
                    cv::Mat labels, stats, centers;
                    const int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
                    for (int k = 1; k < count; ++k)
                        if (stats.at<int>(k, cv::CC_STAT_LEFT) > ink.cols * .5 &&
                            stats.at<int>(k, cv::CC_STAT_HEIGHT) > r.height * .5 &&
                            stats.at<int>(k, cv::CC_STAT_TOP) > ink.rows * .18)
                            lowered = true;
                }
                if (!accent && !lowered && (paired || joined || !small))
                    continue;
            }
            if (function && models && models->enabled() && !confirmed.empty() && stem == t &&
                std::count(t.begin(), t.end(), '(') == 1 && std::count(t.begin(), t.end(), ')') == 1) {
                auto value = models->read('F', crop, "");
                if (!value.empty() && value.find('(') != std::string::npos && value.back() == ')' &&
                    value.find_first_of("=<>0123456789") == std::string::npos &&
                    confirmed.find(value) != std::string::npos) {
                    w.text = value;
                    w.kind = WordKind::Formula;
                    w.reason = "inline function confirmed in equation and crop";
                    continue;
                }
            }
            // Preserve antialiasing while removing the projector tint.
            cv::normalize(crop, crop, 0, 255, cv::NORM_MINMAX);
            if (!cv::imencode(".png", crop, w.crop))
                continue;
            w.kind = WordKind::Review;
            w.text = "[?]";
            w.compactCrop = true;
            w.reason = "ambiguous inline notation";
            if (!broken && t.size() > stem.size() &&
                t.find_first_not_of(".,;:!?", stem.size()) == std::string::npos) {
                w.suffix = t.substr(stem.size());
                w.cropIncludesSuffix = true;
            }
        }
    }
}

} // namespace

bool confirmProse(OcrBlock& line, const std::string& first, const std::string& second) {
    auto& words = line.words;
    if (first.empty() || first != second || words.size() < 2)
        return false;
    auto russian = [](const std::string& text) {
        if (text.empty() || text.size() % 2)
            return false;
        for (size_t i = 0; i < text.size(); i += 2) {
            unsigned char hi = text[i], lo = text[i+1];
            if (!((hi == 0xd0 && (lo == 0x81 || (lo >= 0x90 && lo <= 0xbf))) ||
                  (hi == 0xd1 && ((lo >= 0x80 && lo <= 0x8f) || lo == 0x91))))
                return false;
        }
        return true;
    };
    if (line.kind == BlockKind::Body) {
        // Only a sentence prefix corroborated by two unchanged words.
        if (words.size() < 3 || words[0].text != "B" || words[0].kind != WordKind::Text ||
            !words[0].exponent.empty() || !words[0].suffix.empty() ||
            first != "В " + words[1].text + " " + words[2].text)
            return false;
        for (size_t i : {1u, 2u})
            if (words[i].kind != WordKind::Text || words[i].confidence < 85 ||
                words[i].text.size() < 8 || !russian(words[i].text))
                return false;
        words[0].text = "В";
        words[0].reason = "Cyrillic prefix confirmed by two neighbouring words";
        return true;
    }
    if (line.kind != BlockKind::Heading || !line.light)
        return false;
    std::istringstream input(first);
    std::vector<std::pair<size_t, std::string>> changes;
    std::string token;
    bool anchor = false;
    for (size_t i = 0; i < words.size(); ++i) {
        const auto& w = words[i];
        if (!(input >> token) || w.kind != WordKind::Text || !w.exponent.empty() || !w.suffix.empty())
            return false;
        if (token == w.text) {
            anchor |= token.size() >= 8 && russian(token);
            continue;
        }
        if (w.confidence >= 94 || token.size() != w.text.size() || token.size() < 8 ||
            !russian(w.text) || !russian(token))
            return false;
        size_t differences = 0;
        for (size_t j = 0; j < token.size(); j += 2)
            differences += token.compare(j, 2, w.text, j, 2) != 0;
        if (differences != 1)
            return false;
        changes.emplace_back(i, token);
    }
    if (!anchor || changes.empty() || changes.size() > 2 || changes.size() * 2 > words.size() ||
        input >> token)
        return false;
    for (const auto& [i, replacement] : changes) {
        words[i].text = replacement;
        words[i].reason = "heading verified by two crops and unchanged context";
    }
    return true;
}

std::string blockText(const OcrBlock& block) {
    std::string text;
    for (auto& w : block.words) {
        if (!text.empty())
            text += " ";
        text += w.text;
        if (!w.exponent.empty())
            text += (w.subscript ? "_{" : "^{") + w.exponent + "}";
        text += w.suffix;
    }
    return text;
}

void analyzePage(OcrResult& out, const ProcessedImage& page, tesseract::TessBaseAPI& api,
                 LocalModels* models, FormulaRegions* trace) {
    prune(out.blocks);
    cv::Mat full, gray;
    cv::cvtColor(page.fullSize, full, cv::COLOR_BGR2GRAY);
    cv::resize(full, gray, page.pixels.size(), 0, 0, cv::INTER_AREA);
    // Bound CV_32F mean and connected component label buffers for camera originals.
    const bool large = full.total() > 6000000;
    auto math = findMath(large ? gray : full);
    full.release();
    if (!math.hasAtlas)
        out.decisions.push_back("no math templates");
    if (page.perspectiveCorrected)
        discardPanelNoise(out, gray);
    recoverLines(out, gray, api);
    const ProcessedImage source{page.pixels, page.perspectiveCorrected, large ? page.pixels : page.fullSize};
    if (models)
        models->startPage();
    if (page.perspectiveCorrected)
        recoverDisplayRows(out, gray, models, &api, trace);
    auto covered = [&](const Formula& f) {
        if (!page.perspectiveCorrected)
            return false;
        const double scale = double(gray.cols) / source.fullSize.cols;
        cv::Rect r(cvRound(f.box.x * scale), cvRound(f.box.y * scale), cvRound(f.box.width * scale),
                   cvRound(f.box.height * scale));
        for (const auto& l : out.blocks)
            for (const auto& w : l.words) {
                auto overlap = (box(w) & r).area();
                if (f.review && w.kind == WordKind::Text && overlap > .35 * r.area() && w.confidence >= 70 &&
                    (w.text.find('%') != std::string::npos ||
                     (w.text.size() > 3 && w.text.find_first_of("=<>^") == std::string::npos &&
                      box(w).width > 2 * r.width)))
                    return true;
                if (overlap < .7 * r.area())
                    continue;
                if (l.kind == BlockKind::DisplayMath)
                    return true;
                // Do not reinterpret a digit inside a decimal as a separate equation.
                if (f.review && w.text.find_first_not_of("0123456789.,") == std::string::npos &&
                    w.text.find_first_of(",.") != std::string::npos && w.text.size() > 4)
                    return true;
            }
        return false;
    };
    for (auto& f : math.formulas) {
        if (covered(f))
            continue;
        if (trace)
            trace->push_back({"template", f.box, pad(f.box, 5, source.fullSize.size()), source.fullSize.size()});
        if (models && models->enabled())
            checkFormula(f, source.fullSize, *models, out);
        insertMath(out, source, f, trace);
    }
    std::optional<std::vector<cv::Rect>> detected;
    if (models && models->useDetector()) {
        detected = detectFormulas(page.fullSize, gray.size(), *models);
        out.decisions.push_back(detected ? "MFD active" : "MFD unavailable: geometry retained");
    }
    if (models && models->enabled()) {
        // Panel masks and symbol checks use local OCR independently of MFD.
        recoverPanels(out, page.pixels, gray, *models, false, true);
        recoverPanels(out, page.pixels, gray, *models, true, true);
    }
    if (page.perspectiveCorrected)
        discardProjectionArtifacts(out, gray);
    for (auto& f : math.definitions)
        if (!covered(f))
            insertMath(out, source, f, trace, true);
    clean(out);
    markers(out, gray, api);
    // Rule out broken panel edges, but retain real punctuation in sentences.
    for (auto& line : out.blocks) {
        if (line.kind != BlockKind::Body)
            continue;
        if (line.words.size() == 1) {
            auto& word = line.words.front();
            auto r = box(word);
            if (word.kind == WordKind::Text &&
                ((word.text == "=" && r.height > 2 * r.width) ||
                 (word.text == "|" && r.width < gray.cols / 120) ||
                 (!word.text.empty() && word.text.size() <= 3 && word.confidence < 42 &&
                  r.width > 4 * r.height && r.y > gray.rows * .6 && cv::mean(gray(r))[0] > 135 &&
                  word.text.find_first_not_of(word.text[0]) == std::string::npos)))
                line.words.clear();
        }
    }
    prune(out.blocks);
    readExpressions(out, gray, models, trace);
    // Fallback for math-like regions the template parser could not resolve.
    for (auto& line : out.blocks) {
        if (line.kind != BlockKind::Body)
            continue;
        auto& words = line.words;
        for (size_t i = 0; i < words.size(); ++i) {
            if (words[i].kind != WordKind::Text)
                continue;
            const auto& t = words[i].text;
            const bool number = t.find_first_of("0123456789") != std::string::npos;
            auto op = [](const std::string& token) {
                return token == "<" || token == ">" || token == "≤" || token == "≥";
            };
            const bool chain = number && i + 4 < words.size() && op(words[i + 1].text) &&
                               op(words[i + 3].text) &&
                               words[i + 4].text.find_first_of("0123456789") != std::string::npos;
            const bool raised = number && t.find("“") == std::string::npos && t.front() != '"' &&
                                (t.find("”") != std::string::npos || t.find('"') != std::string::npos);
            // Unicode superscript and subscript digits, including legacy Latin-1 forms.
            static const char* indices[] = {"¹", "²", "³", "⁰", "ⁱ", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹",
                                            "ⁿ", "₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"};
            const bool index = std::any_of(std::begin(indices), std::end(indices),
                                           [&](const char* v) { return t.find(v) != std::string::npos; });
            const bool special = index || t.find("√") != std::string::npos ||
                                 t.find("≠") != std::string::npos || t.find("±") != std::string::npos ||
                                 t.find("≤") != std::string::npos || t.find("≥") != std::string::npos;
            if (index && models && models->enabled() && confirmIndex(words[i], gray, *models)) {
                if (trace)
                    trace->push_back({"index", box(words[i]), pad(box(words[i]), 5, gray.size()), gray.size()});
                continue;
            }
            if (!chain && !raised && !special)
                continue;
            size_t start = i, end = chain ? i + 4 : i;
            if ((raised || special) && words.size() <= 3 &&
                std::all_of(words.begin(), words.end(), [](auto& w) { return w.kind == WordKind::Text; })) {
                start = 0;
                end = words.size() - 1;
            }
            cv::Rect area;
            for (size_t k = start; k <= end; ++k)
                area |= box(words[k]);
            if (trace)
                trace->push_back({"symbol", area, pad(area, 5, gray.size()), gray.size()});
            if (models && models->enabled()) {
                std::string context;
                for (size_t k = start; k <= end; ++k)
                    context += words[k].text + " ";
                auto reply = models->read('F', gray(pad(area, 5, gray.size())), context);
                if (!reply.empty() && reply == t && start == end) {
                    words[i].kind = WordKind::Formula;
                    words[i].reason = "symbol confirmed by RapidLaTeXOCR";
                    continue;
                }
            }
            OcrWord mark{"[?]", bounds(area), 0, WordKind::Review, {}, {}, {}, "ambiguous math in OCR"};
            // The OCR-only box includes punctuation. Keep it in linear text
            // and let the crop paint it exactly once in notes.
            const auto& last = words[end].text;
            const auto pos = last.find_last_not_of(").,;:!?");
            if (pos != std::string::npos && pos + 1 < last.size()) {
                mark.suffix = last.substr(pos + 1);
                mark.cropIncludesSuffix = true;
            }
            cv::imencode(".png", page.pixels(pad(area, 3, page.pixels.size())), mark.crop);
            words.erase(words.begin() + start, words.begin() + end + 1);
            words.insert(words.begin() + start, std::move(mark));
            i = start;
        }
    }
    if (detected && models->enabled()) {
        recoverDetected(out, *detected, gray, *models, api, trace);
        recoverPanelBody(out, gray, *models);
    }
    retryMixedScript(out, gray, api);
    if (models)
        checkText(out, gray, *models);
    if (models)
        out.decisions.push_back("math worker replies: " + std::to_string(models->mathReplies()));
    if (page.perspectiveCorrected)
        checkTerminalDots(out, gray);
    if (page.perspectiveCorrected)
        preserveUncoveredRows(out, gray);
    orderBlocks(out.blocks, out.imageWidth);
    if (page.perspectiveCorrected) {
        discardControls(out, gray);
        for (auto& line : out.blocks) {
            if (reviewPointer(line, gray)) {
                line.words.clear();
                out.decisions.push_back("isolated projected cursor");
            } else if (panelShadow(line, gray)) {
                line.words.clear();
                out.decisions.push_back("continuous panel shadow");
            }
        }
        prune(out.blocks);
    }
    // A wide crop containing just a continuous horizontal stroke below
    // a verified equation is a separator. Never drop a fraction with ink
    // on either side of the rule, or a standalone unresolved expression.
    for (auto& line : out.blocks) {
        if (line.kind != BlockKind::DisplayMath || line.words.size() != 1 ||
            line.words.front().kind != WordKind::Review)
            continue;
        const auto r = extent(line) & cv::Rect({}, gray.size());
        if (r.empty() || r.width < 10 * r.height)
            continue;
        cv::Mat mask;
        cv::threshold(gray(r), mask, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        // A sloping edge need not fill any horizontal scanline. Require
        // exactly one uninterrupted run in every column instead. Ink above
        // or below a fraction bar, or two bars of an equals sign, fails.
        int minThickness = r.height, maxThickness = 0;
        for (int x = 0; x < mask.cols; ++x) {
            const auto column = mask.col(x);
            const int thickness = cv::countNonZero(column);
            if (!thickness || cv::boundingRect(column).height != thickness) {
                minThickness = 0;
                break;
            }
            minThickness = std::min(minThickness, thickness);
            maxThickness = std::max(maxThickness, thickness);
        }
        if (!minThickness || maxThickness > 2 * minThickness || maxThickness == mask.rows)
            continue;
        if (std::any_of(out.blocks.begin(), out.blocks.end(), [&](const auto& other) {
                if (other.kind != BlockKind::DisplayMath || other.words.empty() ||
                    other.words.front().kind != WordKind::Formula)
                    return false;
                const auto b = extent(other);
                const int gap = r.y - b.br().y;
                return gap >= 0 && gap < b.height &&
                       std::abs(r.x + r.width / 2 - b.x - b.width / 2) < b.height;
            })) {
            out.decisions.push_back("separator below equation");
            line.words.clear();
        }
    }
    prune(out.blocks);
    resolveDisplayRows(out, gray);
    // After two adjacent review boxes are reunited, the original pixels
    // may now contain the complete quotient. Keep its annotation separate.
    for (auto& line : out.blocks) {
        for (size_t j = 1; models && models->enabled() && j < line.words.size(); ++j) {
            auto& word = line.words[j-1];
            const auto& next = line.words[j];
            if (word.kind != WordKind::Review || word.reason != "contiguous original review span" ||
                next.kind != WordKind::Text || next.text.find("%)") == std::string::npos ||
                next.text.front() != '(' || box(next).x < box(word).br().x ||
                box(next).x - box(word).br().x > box(word).height ||
                std::abs(center(box(next)) - center(box(word))) > box(word).height * .4)
                continue;
            auto value = models->read('Q', gray(pad(box(word), 3, gray.size())), next.text);
            if (!value.empty() && value.find_first_not_of("0123456789.,/=") == std::string::npos &&
                std::count(value.begin(), value.end(), '=') == 1 && std::count(value.begin(), value.end(), '/') == 1)
                word = {value, word.bounds, 95, WordKind::Formula, {}, {}, {}, "formula OCR agreement"};
        }
    }
    // A standalone OCR fragment entirely inside an existing review
    // image would duplicate the same pixels as unverified text.
    for (auto& line : out.blocks) {
        if (line.words.size() != 1 || line.words[0].kind != WordKind::Text ||
            line.words[0].confidence >= 60 || line.light)
            continue;
        const auto r = box(line.words[0]);
        for (const auto& other : out.blocks) {
            if (std::any_of(other.words.begin(), other.words.end(), [&](const auto& item) {
                    return item.kind == WordKind::Review && !item.crop.empty() &&
                        box(item).width > 2*r.width && (r & box(item)) == r;
                })) {
                line.words.clear();
                out.decisions.push_back("fragment already covered by review crop");
                break;
            }
        }
    }
    prune(out.blocks);
    if (models && models->enabled()) {
        verifyProseRuns(out, gray, page.pixels, *models);
        splitOccludedWords(out, gray, *models);
    }
    protectInlineMath(out, gray, models);
    out.text.clear();
    for (auto& l : out.blocks) {
        if (models && models->enabled() && l.kind == BlockKind::DisplayMath && l.words.size() == 1 &&
            l.words.front().kind == WordKind::Formula && l.words.front().exponent.empty() &&
            l.words.front().suffix.empty() &&
            // The path-only renderer has no Cyrillic glyphs. Let Pango
            // typeset expressions with connecting words directly.
            l.words.front().text.find_first_of("\xd0\xd1") == std::string::npos) {
            l.drawing = models->read('R', {}, l.words.front().text);
            if (!l.drawing.empty())
                out.decisions.push_back("MathJax paths received");
        }
        out.text += blockText(l) + "\n";
        out.words.insert(out.words.end(), l.words.begin(), l.words.end());
    }
}
} // namespace lecture2pdf
