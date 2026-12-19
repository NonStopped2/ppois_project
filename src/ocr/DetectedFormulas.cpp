#include "RegionReading.h"
#include "ocr/LocalModels.h"

#include <algorithm>
#include <cctype>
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

namespace {
// Presentation controls can look like a subscript. Only suppress a new
// isolated proposal at the very edge, never a region containing existing text.
bool navigationStrip(const cv::Mat& gray, cv::Rect r) {
    if (r.x < .85 * gray.cols || r.y < .95 * gray.rows || r.height > .04 * gray.rows ||
        r.width > .08 * gray.cols || r.width < 2 * r.height)
        return false;
    double lo, hi;
    cv::minMaxLoc(gray(r), &lo, &hi);
    if (hi - lo > 100)
        return false;
    cv::Mat ink, labels, stats, centers;
    cv::threshold(gray(r), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    int count = cv::connectedComponentsWithStats(ink, labels, stats, centers);
    int icons = 0;
    for (int i = 1; i < count; ++i) {
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (h >= .48 * r.height && w >= .8 * h && w <= 1.4 * h)
            ++icons;
    }
    return icons >= 3;
}

// A proposal may include a surrounding parenthesis, dash or conjunction.
// Recheck the word's own pixels without deleting any neighbouring text.
void retryInline(OcrResult& out, const std::vector<cv::Rect>& proposals, const cv::Mat& gray,
                 LocalModels& models, tesseract::TessBaseAPI& api) {
    for (auto& line : out.blocks) {
        if (line.light && line.words.size() >= 2 && models.enabled()) {
            auto& tail = line.words.back();
            auto r = box(tail);
            if (tail.kind == WordKind::Text && tail.confidence < 65 && tail.text.size() == 4 &&
                tail.text[1] == '(' && tail.text.back() == ')' && r.height >= 20 &&
                r.width < 3*r.height && r.width >= r.height) {
                cv::Mat inverted;
                cv::bitwise_not(gray(expand(r, 3, 3, gray.size())), inverted);
                auto value = models.read('F', inverted, "");
                if ((value.rfind("δ(", 0) == 0 || value.rfind("Δ(", 0) == 0) &&
                    value.size() <= 8 && value.back() == ')') {
                    tail.text = value;
                    tail.reason = "light formula suffix verified";
                }
            }
        }
        if (line.light || line.kind != BlockKind::Body || line.words.size() < 2)
            continue;
        for (auto& word : line.words) {
            // In italic fonts an isolated x can be read as a digit.
            // Require the crossing, a full pair of arms, a detector proposal or a surrounding sentence
            // and agreement of the math reader on the tight crop.
            if (word.kind == WordKind::Text && (word.text == "©" ||
                (word.text.size() == 1 && std::isdigit(static_cast<unsigned char>(word.text[0])))) &&
                &word != &line.words.front() && &word != &line.words.back()) {
                const auto r = box(word);
                if (r.height >= 18 && r.width >= .85*r.height && r.width < 1.2*r.height &&
                    (r & cv::Rect({}, gray.size())) == r &&
                    (std::any_of(proposals.begin(), proposals.end(), [&](auto q) {
                        return q.area() < 7*r.area() && (q & r).area() > .65*r.area();
                    }) || (line.words.size() >= 5 && prose(line.words.front().text)))) {
                    cv::Mat ink, grid;
                    cv::threshold(gray(r), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
                    cv::resize(ink, grid, {5, 5}, 0, 0, cv::INTER_AREA);
                    auto at = [&](int x, int y) { return grid.at<unsigned char>(y, x); };
                    const bool crossed = at(0, 0) > 50 && at(4, 0) > 50 && at(0, 4) > 50 && at(4, 4) > 50;
                    const bool italic = at(4, 0) > 180 && at(0, 4) > 180 && at(2, 0) > 150 &&
                                        at(2, 4) > 150 && at(0, 1) + at(0, 0) > 35 && at(4, 3) > 45;
                    if (at(2, 2) > 150 && at(0, 2) < 70 && at(4, 2) < 70 && (crossed || italic) &&
                        models.read('F', gray(expand(r, 6, 6, gray.size())), "") == "x" &&
                        (crossed || models.read('F', gray(expand(r, 8, 8, gray.size())), "") == "x")) {
                        word = {"x", bounds(r), 95, WordKind::Formula, {}, {}, {}, "crossing verified in prose"};
                        continue;
                    }
                }
            }
            if (!models.enabled() || word.kind != WordKind::Text || !word.exponent.empty() ||
                !word.suffix.empty() || word.confidence >= 85)
                continue;
            const auto b = box(word);
            if (b.height < 18 || b.width > 3 * b.height || (b & cv::Rect({}, gray.size())) != b)
                continue;
            // A small function in prose can fall outside detector proposals.
            // Verify two margins and require a hatted variable, never a digit.
            if (word.confidence < 70 && b.width > 1.3 * b.height && b.width < 2.4 * b.height &&
                (word.text.rfind("А(", 0) == 0 || word.text.rfind("д(", 0) == 0 ||
                 word.text.rfind("0(", 0) == 0) && word.text.back() == ')' &&
                std::any_of(line.words.begin(), line.words.end(), [](const auto& w) { return prose(w.text); })) {
                auto value = models.read('F', gray(expand(b, 5, 5, gray.size())), "");
                if ((value.rfind("δ(", 0) == 0 || value.rfind("Δ(", 0) == 0) && value.size() == 7 &&
                    std::isalpha(static_cast<unsigned char>(value[3])) && value.substr(4) == "̂)" &&
                    models.read('F', gray(expand(b, 8, 8, gray.size())), "") == value) {
                    word = {value, bounds(b), 95, WordKind::Formula, {}, {}, {}, "inline function verified"};
                    continue;
                }
            }
            auto hit = std::find_if(proposals.begin(), proposals.end(), [&](auto r) {
                return r.height <= 2 * b.height && r.width < 3 * b.width &&
                       (r & b).area() > .4 * b.area();
            });
            if (hit == proposals.end())
                continue;
            cv::Rect glyph = b;
            std::string prefix, suffix;
            auto text = word.text;
            if (text.rfind("(А(", 0) == 0)
                text.replace(1, 2, "A");
            const bool digit = text.size() == 1 && std::isdigit(static_cast<unsigned char>(text[0])) &&
                               word.confidence < 60 && b.width > .78 * b.height && hit->contains(b.tl());
            const bool joined = word.confidence < 65 && text.size() == 3 && text.back() == '.' &&
                                text.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") == 2 &&
                                hit->x > b.x + b.width / 3 && b.width > 2 * b.height;
            if (joined) {
                // A visible gap must separate a short Russian word from a
                // final variable. Read both parts from the original raster.
                cv::Mat ink;
                cv::threshold(gray(b), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
                const int split = hit->x - b.x;
                if (split <= 0 || split >= b.width)
                    continue;
                auto left = cv::boundingRect(ink.colRange(0, split));
                auto right = cv::boundingRect(ink.colRange(split, b.width));
                if (left.empty() || right.empty() || split + right.x - left.br().x < .35 * b.height)
                    continue;
                auto patch = gray(expand(left + b.tl(), 5, 5, gray.size()));
                api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
                api.SetImage(patch.data, patch.cols, patch.rows, 1, static_cast<int>(patch.step));
                std::unique_ptr<char[]> result(api.GetUTF8Text());
                if (!result || api.MeanTextConf() < 78)
                    continue;
                prefix = result.get();
                prefix.erase(prefix.find_last_not_of(" \t\r\n") + 1);
                if (prefix == "И" && &word != &line.words.front() &&
                    line.words.front().text.find_first_of("\xd0\xd1") != std::string::npos)
                    prefix = "и";
                if (prefix != "и" && prefix != "а" && prefix != "в" && prefix != "с")
                    continue;
                prefix += " ";
                glyph = right + cv::Point(b.x + split, b.y);
            } else if (!digit) {
                auto pos = text.find('(', 1);
                if ((pos != 1 && pos != 2) || pos + 2 >= text.size() || text[pos + 2] != ')' ||
                    (pos == 2 && text[0] != '(') || !std::isalnum(static_cast<unsigned char>(text[pos-1])) ||
                    !std::isalnum(static_cast<unsigned char>(text[pos+1])))
                    continue;
                prefix = text.substr(0, pos - 1);
                suffix = text.substr(pos + 3);
                if (suffix.find_first_not_of(").,") != std::string::npos || suffix.size() > 2)
                    continue;
                cv::Mat ink;
                cv::threshold(gray(b), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
                auto trim = [&](bool start) {
                    int i = start ? 0 : ink.cols - 1;
                    const int step = start ? 1 : -1;
                    auto move = [&](bool filled) {
                        while (i >= 0 && i < ink.cols && (cv::countNonZero(ink.col(i)) > 0) == filled)
                            i += step;
                    };
                    move(false);
                    move(true);
                    move(false);
                    int width = start ? i : ink.cols - i - 1;
                    if (width <= 0 || width >= ink.cols / 2)
                        return false;
                    glyph.x += start ? width : 0;
                    glyph.width -= width;
                    ink = ink.colRange(start ? width : 0, start ? ink.cols : ink.cols - width);
                    return true;
                };
                if ((!prefix.empty() && !trim(true)) || (!suffix.empty() && !trim(false)) ||
                    (suffix.size() == 2 && !trim(false)))
                    continue;
            }
            auto symbol = models.read('F', gray(expand(glyph, 5, 5, gray.size())), text);
            if (digit || joined) {
                if (symbol.size() != (joined ? 2 : 1) || !std::isalpha(static_cast<unsigned char>(symbol[0])) ||
                    (joined && symbol.back() != '.'))
                    continue;
            } else if ((symbol.rfind("Δ(", 0) != 0 && symbol.rfind("δ(", 0) != 0) ||
                       symbol.back() != ')' || symbol.size() > 8)
                continue;
            word = {prefix + symbol + suffix, bounds(b), 95, WordKind::Formula, {}, {}, {},
                    "inline symbol verified within word"};
            out.decisions.push_back(word.reason);
        }
    }
}
} // namespace

// Geometry has already had its turn. Never overwrite confirmed formulas or
// headings. A detector hit is a location, not evidence for a transcription.
bool isProsePrefix(const OcrBlock& line) {
    if (line.kind != BlockKind::Body || line.light || line.words.size() < 3)
        return false;
    const auto& w = line.words.front();
    if (w.kind != WordKind::Text || w.confidence < 90 || !w.exponent.empty() || !w.suffix.empty() ||
        (w.text != "В" && w.text != "С" && w.text != "К" && w.text != "О"))
        return false;
    // Keep an already confident Cyrillic preposition. A detector hit over
    // this word alone cannot distinguish it from a Latin math variable.
    for (size_t i : {1u, 2u}) {
        const auto& next = line.words[i];
        if (next.kind != WordKind::Text || next.confidence < 85 || next.text.size() < 8 ||
            !next.exponent.empty() || !next.suffix.empty() || next.text.size() % 2)
            return false;
        for (size_t j = 0; j < next.text.size(); j += 2) {
            unsigned char hi = next.text[j], lo = next.text[j+1];
            if (!((hi == 0xd0 && lo >= 0xb0 && lo <= 0xbf) ||
                  (hi == 0xd1 && ((lo >= 0x80 && lo <= 0x8f) || lo == 0x91))))
                return false;
        }
    }
    return true;
}

void recoverDetected(OcrResult& out, const std::vector<cv::Rect>& proposals, const cv::Mat& gray,
                     LocalModels& models, tesseract::TessBaseAPI& api, FormulaRegions* trace) {
    retryInline(out, proposals, gray, models, api);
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
        if (line.words.size() != 1 || !line.words.front().suffix.empty())
            continue;
        const auto& w = line.words.front();
        // Full-row OCR may swallow a short conjunction between two equations.
        // Check the pixels even on an accepted multi-equation row.
        if (w.kind == WordKind::Review || (w.kind == WordKind::Formula &&
            std::count(w.text.begin(), w.text.end(), '=') >= 2 && w.text.find("⟧") != std::string::npos)) {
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
        if (conflict || (target && first == 0 && last == 1 && isProsePrefix(*target)))
            continue;
        // Preserve prose punctuation (a dash before a decimal is not a negative sign).
        if (hint.find("—") != std::string::npos || hint.find("–") != std::string::npos)
            continue;
        if (!target) {
            if (navigationStrip(gray, r)) {
                out.decisions.push_back("MFD: ignored navigation icons");
                continue;
            }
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
