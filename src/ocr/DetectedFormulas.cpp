#include "RegionReading.h"
#include "ocr/LocalModels.h"

#include <algorithm>
#include <memory>
#include <sstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tesseract/baseapi.h>

namespace lecture2pdf {
using namespace regions;

std::optional<std::vector<cv::Rect>> detectFormulas(const cv::Mat& color, cv::Size size, LocalModels& models) {
    cv::Mat preview;
    const double scale = 768. / std::max(color.cols, color.rows);
    cv::resize(color, preview, {std::max(1, cvRound(color.cols * scale)),
                                std::max(1, cvRound(color.rows * scale))});
    std::istringstream reply(models.read('D', preview, ""));
    std::string status;
    if (!(reply >> status) || status != "OK")
        return std::nullopt;
    std::vector<cv::Rect> proposals;
    cv::Rect p;
    while (reply >> p.x >> p.y >> p.width >> p.height) {
        if (p.x < 0 || p.y < 0 || p.width <= 0 || p.height <= 0 ||
            p.width > preview.cols - p.x || p.height > preview.rows - p.y)
            continue;
        const double sx = double(size.width) / preview.cols, sy = double(size.height) / preview.rows;
        cv::Rect r(cv::Point(cvFloor(p.x * sx), cvFloor(p.y * sy)),
                   cv::Point(cvCeil(p.br().x * sx), cvCeil(p.br().y * sy)));
        r &= cv::Rect({}, size);
        if (r.height < 10 || r.width < 8 || r.height > size.height / 3)
            continue;
        proposals.push_back(r);
    }
    return proposals;
}

// Geometry has already had its turn. Never overwrite confirmed formulas or
// headings. A detector hit is a location, not evidence for a transcription.
void recoverDetected(OcrResult& out, const std::vector<cv::Rect>& proposals, const cv::Mat& gray,
                     LocalModels& models, tesseract::TessBaseAPI& api, FormulaRegions* trace) {
    auto read = [&](cv::Rect r, std::string hint) {
        if (hint.empty()) {
            auto patch = gray(expand(r, 5, 5, gray.size()));
            api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
            api.SetImage(patch.data, patch.cols, patch.rows, 1, static_cast<int>(patch.step));
            std::unique_ptr<char[]> text(api.GetUTF8Text());
            if (text) {
                hint = text.get();
                hint.erase(hint.find_last_not_of(" \r\n\t") + 1);
            }
        }
        auto word = recognize(out, gray, &models, r, hint, false, nullptr);
        if (word.kind == WordKind::Review)
            cv::imencode(".png", gray(expand(r, 3, 3, gray.size())), word.crop);
        return word;
    };
    // A condition belongs to its expression. If either side is uncertain,
    // retain the original row, including the connector and punctuation.
    auto completeRow = [&](std::vector<OcrWord> words) {
        if (words.size() != 3 || (words.front().kind == WordKind::Formula &&
                                  words.back().kind == WordKind::Formula))
            return words;
        auto r = box(words.front()) | box(words.back());
        OcrWord original{"[?]", bounds(r), 0, WordKind::Review, {}, {}, {}, "condition review"};
        cv::imencode(".png", gray(expand(r, 3, 3, gray.size())), original.crop);
        out.decisions.push_back("MFD: complete conditional row retained");
        return std::vector<OcrWord>{std::move(original)};
    };
    auto split = [&](cv::Rect r) -> std::vector<OcrWord> {
        if (r.height < 20 || r.width < 5 * r.height || !models.enabled())
            return {};
        std::istringstream parts(models.read('S', gray(r), ""));
        int left, right;
        std::string link;
        if (!(parts >> left >> right >> link) || (link != "или" && link != "при") ||
            left < r.height || left >= right || right > r.width - r.height)
            return {};
        auto a = read({r.x, r.y, left, r.height}, {});
        auto b = read({r.x + right, r.y, r.width - right, r.height}, {});
        return {a, {link, bounds({r.x + left, r.y, right - left, r.height}), 95}, b};
    };
    // Two aligned conditions can arrive as one box. A fraction also has
    // horizontal gaps, so require a verified connector on BOTH rows.
    auto stacked = [&](cv::Rect r) -> std::vector<OcrBlock> {
        if (r.height < 50 || r.width < 3 * r.height || r.width > 12 * r.height)
            return {};
        cv::Mat ink;
        cv::threshold(gray(r), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
        std::vector<cv::Rect> rows;
        for (int y = 0; y < ink.rows; ++y) {
            if (cv::countNonZero(ink.row(y)) < .012 * r.width)
                continue;
            if (rows.empty() || y + r.y - rows.back().br().y > 3)
                rows.emplace_back(r.x, y + r.y, r.width, 1);
            else
                rows.back().height = y + r.y - rows.back().y + 1;
        }
        rows.erase(std::remove_if(rows.begin(), rows.end(), [&](auto row) {
            return row.height < .04 * r.height;
        }), rows.end());
        if (rows.size() != 2 || rows[0].height < .2 * r.height || rows[1].height < .2 * r.height ||
            rows[1].y - rows[0].br().y < .08 * r.height)
            return {};
        auto first = split(rows[0]);
        if (first.empty())
            return {};
        auto second = split(rows[1]);
        if (second.empty() || first[1].text != second[1].text ||
            std::abs(first[1].bounds.x - second[1].bounds.x) > .05 * r.width)
            return {};
        out.decisions.push_back("MFD: two paired rows");
        return {{completeRow(std::move(first)), BlockKind::DisplayMath},
                {completeRow(std::move(second)), BlockKind::DisplayMath}};
    };
    for (auto& line : out.blocks) {
        if (line.words.size() == 1 && line.words.front().kind == WordKind::Review &&
            line.words.front().suffix.empty()) {
            auto pair = split(box(line.words.front()) & cv::Rect({}, gray.size()));
            if (!pair.empty())
                line.words = completeRow(std::move(pair));
        }
    }
    for (auto r : proposals) {
        if (!models.enabled())
            break;
        if (trace)
            trace->push_back({"mfd", r, r, gray.size()});
        OcrBlock* target = nullptr;
        size_t first = 0, last = 0;
        std::string hint;
        bool conflict = false;
        for (auto& line : out.blocks) {
            for (size_t i = 0; i < line.words.size(); ++i) {
                const auto& w = line.words[i];
                auto b = box(w);
                const auto overlap = (b & r).area();
                if (overlap < .15 * std::min(b.area(), r.area()) || !overlap)
                    continue;
                if (line.light || line.kind == BlockKind::Heading || w.kind == WordKind::Formula ||
                    !w.suffix.empty() || !w.exponent.empty() || overlap < .65 * b.area() ||
                    (target && (target != &line || last != i)) ||
                    (w.kind == WordKind::Text && prose(w.text) && w.confidence >= 65)) {
                    conflict = true;
                    break;
                }
                if (!target)
                    first = i;
                target = &line;
                last = i + 1;
                if (w.kind == WordKind::Text)
                    hint += w.text + " ";
            }
            if (conflict)
                break;
        }
        if (conflict)
            continue;
        // Preserve prose punctuation (a dash before a decimal is not a negative sign).
        if (hint.find("—") != std::string::npos || hint.find("–") != std::string::npos)
            continue;
        if (!target) {
            auto rows = stacked(r);
            if (!rows.empty()) {
                for (auto& row : rows)
                    out.blocks.push_back(std::move(row));
                continue;
            }
        }
        auto words = completeRow(split(r));
        if (words.empty()) {
            auto word = read(r, hint);
            if (word.kind == WordKind::Review && target)
                continue;
            words.push_back(std::move(word));
        }
        if (target) {
            auto& ws = target->words;
            ws.erase(ws.begin() + first, ws.begin() + last);
            ws.insert(ws.begin() + first, words.begin(), words.end());
        } else {
            out.blocks.push_back({std::move(words), BlockKind::DisplayMath});
        }
        out.decisions.push_back("MFD: region added");
    }
}

} // namespace lecture2pdf
