#include "RegionReading.h"
#include "ocr/SlideRegions.h"
#include "ocr/LocalModels.h"
#include "ocr/PageAnalysis.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <memory>
#include <tesseract/baseapi.h>
#include <cctype>

namespace lecture2pdf {
using namespace regions;
namespace {
void prune(OcrResult& out) {
    auto& lines = out.blocks;
    lines.erase(std::remove_if(lines.begin(), lines.end(), [](auto& l) { return l.words.empty(); }),
                lines.end());
}
bool inside(cv::Rect r, cv::Rect b) {
    return (r & b).area() > .53 * b.area();
}

std::vector<cv::Rect> fractions(const cv::Mat& gray) {
    // Look for a long horizontal stroke with compact ink directly on BOTH sides.
    // OCR often reports three unrelated lines, or misses the denominator entirely.
    const int unit = std::max(10, gray.cols / 60);
    cv::Mat mean, ink;
    cv::blur(gray, mean, {unit | 1, unit | 1});
    ink = mean - gray > 36;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(ink, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> bars, parts, rows;
    for (auto& c : contours) {
        const auto r = cv::boundingRect(c);
        if (r.width > 2 * unit && r.width > 10 * r.height && r.width < gray.cols * .65 && r.y > unit * 2 &&
            r.br().y < gray.rows - 2 * unit && cv::mean(mean(r))[0] > 125)
            bars.push_back(r);
        if (r.height >= unit / 10 && r.height < 3.6 * unit && r.width < 3.6 * unit)
            parts.push_back(r);
    }
    // A descender touching the bar fuses both components. Recover the
    // horizontal core without losing the tilted bars detected above.
    cv::Mat horizontal;
    cv::morphologyEx(ink, horizontal, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, {unit * 2 + 1, 1}));
    cv::findContours(horizontal, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (auto& c : contours) {
        auto r = cv::boundingRect(c);
        if (r.width < gray.cols * .65 && r.width > 12 * r.height && r.y > unit * 2 &&
            r.br().y < gray.rows - 2 * unit && cv::mean(mean(r))[0] > 125 &&
            std::none_of(bars.begin(), bars.end(), [&](auto b) { return !(b & r).empty(); }))
            bars.push_back(r);
        if (bars.size() > 120)
            return {};
    }
    if (bars.size() > 120 || parts.size() > 12000)
        return {};
    for (auto bar : bars) {
        const int cy = bar.y + bar.height / 2;
        cv::Rect above, below;
        int n = 0, m = 0;
        for (auto b : parts) {
            int d = b.y + b.height / 2 - cy;
            if (b.x < bar.x - unit / 3 || b.br().x > bar.br().x + unit / 3 || b.height < unit * .32 ||
                std::abs(d) > 1.60 * unit || std::abs(d) < .18 * unit)
                continue;
            if (d < 0) {
                above |= b;
                ++n;
            } else {
                below |= b;
                ++m;
            }
        }
        if (!n || !m || above.br().y < cy - .95 * unit || below.y > cy + .95 * unit)
            continue;
        // A single letter or a narrow absolute value can be shorter than
        // one unit. Require a centred pair with a wider opposite term so
        // dividers, underlines and isolated dashes don't acquire nearby text.
        if (n < 2 || m < 2 || std::min(above.width, below.width) < unit) {
            auto centred = [&](cv::Rect term) {
                return std::abs(term.x + term.width * .5 - bar.x - bar.width * .5) <= .15 * bar.width &&
                       term.width >= .32 * unit && term.height >= .36 * unit;
            };
            if (bar.width > 6 * unit || !centred(above) || !centred(below) ||
                std::max(n, m) < 2 || std::max(above.width, below.width) < .6 * bar.width)
                continue;
        }
        cv::Rect region = bar | above | below;
        auto found = std::find_if(rows.begin(), rows.end(), [&](auto r) {
            return std::abs(r.y + r.height / 2 - cy) < .65 * unit &&
                   (expand(r, 4 * unit, 0, gray.size()) & bar).area();
        });
        if (found != rows.end())
            *found |= region;
        else
            rows.push_back(region);
    }
    for (auto& r : rows) {
        int cy = r.y + r.height / 2;
        // Include adjacent terms on the same baseline, without crossing a column gutter.
        for (int pass = 0; pass < 8; pass++) {
            auto old = r;
            auto search = expand(r, unit * 3, 0, gray.size());
            for (auto b : parts) {
                if ((b & search).empty() || std::abs(b.y + b.height / 2 - cy) > unit * 1.35 ||
                    b.y < cy - 2 * unit || b.br().y > cy + 2 * unit)
                    continue;
                r |= b;
            }
            if (r == old)
                break;
        }
    }
    return rows;
}

} // namespace

bool regions::prose(const std::string& s) {
    if (s.size() <= 64 && s.find_first_of("=^") != std::string::npos &&
        s.find_first_of("\xd0\xd1") == std::string::npos)
        return false;
    int letters = 0;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == 0xd0 || c == 0xd1)
            ++letters;
        else if (c < 128)
            letters = 0;
        if (letters >= 3)
            return true;
    }
    return s == "и" || s == "в" || s == "с" || s == "на" || s == "то" || s == "из" || s == "по" ||
           s == "до" || s == "от" || s == "не" || s == "что" || s == "and" || s == "is" || s == "of";
}
namespace {
bool strong(const std::string& s) {
    for (auto term : {"=", "≤", "≥", "±", "≠", "≈", "√", "×", "Δ", "δ", "∑",
                      "∫", "∞", "→", "∂", "^", "_", "∏", "π", "·", "−"})
        if (s.find(term) != std::string::npos)
            return true;
    return false;
}
bool mathematical(const std::vector<OcrWord>& words, size_t i, size_t end) {
    int ops = 0;
    bool symbol = false, number = false;
    for (size_t j = i; j < end; ++j) {
        auto& t = words[j].text;
        if (t.size() == 3 && t.find_first_of("+-*/<>") == 1 && t != "C++" &&
            std::isalnum(static_cast<unsigned char>(t[0])) && std::isalnum(static_cast<unsigned char>(t[2])))
            return true;
        if (strong(t) && t.find_first_not_of("_—−-") != std::string::npos)
            return true;
        symbol |= (t.find('@') != std::string::npos && (t.size() > 1 || (j > 0 && words[j].confidence < 85)));
        number |= t.find_first_of("0123456789") != std::string::npos;
        ops += t.find_first_of("+-<>|*/") != std::string::npos && t != "C++";
    }
    return symbol || (ops && (end - i >= 3 || (number && words[i].text.size() > 2))) ||
           (end - i >= 3 && number && words[i + 1].text == "—" && words[i].text.size() <= 3);
}

// Use a confirmed same-page assignment as a visual reference. The base
// and the subscript must match separately, including the vertical offset.
struct IndexSample {
    std::string name;
    cv::Mat base, digit;
};

IndexSample indexSample(const cv::Mat& gray, const cv::Rect& area, const std::string& name = {}) {
    cv::Mat ink, labels, stats, centers;
    cv::threshold(gray(area), ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    int n = cv::connectedComponentsWithStats(ink, labels, stats, centers);
    std::vector<cv::Rect> parts;
    for (int i = 1; i < n; ++i)
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= 5)
            parts.emplace_back(stats.at<int>(i, 0), stats.at<int>(i, 1),
                               stats.at<int>(i, 2), stats.at<int>(i, 3));
    if (parts.size() < 2 || (name.empty() && parts.size() != 2))
        return {};
    std::sort(parts.begin(), parts.end(), [](auto a, auto b) { return a.x < b.x; });
    auto a = parts[0], b = parts[1];
    if (a.height < 10 || b.height < 8 || b.x < a.br().x || b.x > a.br().x + a.height / 2 ||
        b.br().y < a.br().y + a.height / 7 || b.y >= a.br().y)
        return {};
    return {name, gray(area)(a), gray(area)(b)};
}

std::string matchIndex(const std::vector<IndexSample>& samples, const cv::Mat& gray, cv::Rect area) {
    auto token = indexSample(gray, area);
    if (token.base.empty())
        return {};
    auto matches = [](const cv::Mat& ref, const cv::Mat& part) {
        if (std::abs(ref.cols - part.cols) > ref.cols * .22 ||
            std::abs(ref.rows - part.rows) > ref.rows * .22)
            return false;
        cv::Mat scaled, score;
        cv::resize(part, scaled, ref.size());
        cv::matchTemplate(scaled, ref, score, cv::TM_CCOEFF_NORMED);
        return score.at<float>(0, 0) >= .9f;
    };
    std::string result;
    for (const auto& sample : samples)
        if (matches(sample.base, token.base) && matches(sample.digit, token.digit)) {
            if (!result.empty() && result != sample.name)
                return {};
            result = sample.name;
        }
    return result;
}

bool continuesBelow(const OcrResult& out, cv::Rect area, const std::string& value) {
    std::string relation;
    for (const std::string sign : {"=", "≤", "≥"})
        if (value.size() >= sign.size() && value.compare(value.size() - sign.size(), sign.size(), sign) == 0)
            relation = sign;
    if (relation.empty())
        return true;
    for (const auto& line : out.blocks) {
        if (line.light || line.words.empty())
            continue;
        auto& first = line.words.front();
        auto b = box(first);
        if (b.y < area.br().y - area.height / 5 || b.y > area.br().y + area.height ||
            b.x < area.x - area.width / 2 || b.x > area.br().x)
            continue;
        if (first.text.rfind(relation, 0) == 0 || (relation == "≤" && first.text == "<") ||
            (relation == "≥" && first.text == ">"))
            return true;
    }
    return false;
}

} // namespace

OcrWord regions::recognize(OcrResult& out, const cv::Mat& gray, LocalModels* models, cv::Rect r,
                  const std::string& context, bool fraction, FormulaRegions* trace) {
    // Scale padding with glyphs, but never span the gap to another row.
    const int horizontal = std::clamp(r.height / 5, 4, std::max(4, gray.cols / 160));
    const int vertical = std::clamp(r.height / 4, 3, std::max(4, gray.cols / (fraction ? 150 : 240)));
    auto rect = expand(r, horizontal, vertical, gray.size());
    // Avoid feeding adjacent prose to the recognizer. Keep the unpadded PDF box.
    for (const auto& line : out.blocks)
        for (const auto& word : line.words) {
            const auto neighbor = box(word);
            if (!prose(word.text) || word.confidence < 70 || !(neighbor & r).empty() ||
                (neighbor & rect).empty())
                continue;
            if (neighbor.br().y <= r.y) {
                const int top = std::max(rect.y, neighbor.br().y);
                rect.height = rect.br().y - top;
                rect.y = top;
            } else if (neighbor.y >= r.br().y)
                rect.height = std::min(rect.height, neighbor.y - rect.y);
            else if (neighbor.br().x <= r.x) {
                const int left = std::max(rect.x, neighbor.br().x);
                rect.width = rect.br().x - left;
                rect.x = left;
            } else if (neighbor.x >= r.br().x)
                rect.width = std::min(rect.width, neighbor.x - rect.x);
        }
    if (trace)
        trace->push_back({fraction ? "fraction" : "expression", r, rect, gray.size()});
    cv::Mat image = gray(rect);
    if (image.total() > 1100000) {
        double scale = std::sqrt(1100000. / image.total());
        cv::resize(image, image, {}, scale, scale, cv::INTER_AREA);
    }
    auto value = models ? models->read('F', image, context) : std::string();

    const bool valid = !value.empty() && (!fraction || value.find("⟦") != std::string::npos) &&
                       (context.find('=') == std::string::npos || value.find('=') != std::string::npos);
    const bool accepted = valid && continuesBelow(out, r, value);
    out.decisions.push_back(accepted ? "expression: dual model reading" : "expression: original retained");
    if (accepted)
        return {value, bounds(r), 95, WordKind::Formula, {}, {}, {}, "formula OCR agreement"};
    OcrWord word{"[?]", bounds(r), 0,  WordKind::Review,
                 {},    {},        {}, fraction ? "fraction review" : "expression review"};
    if (valid)
        word.pendingContinuation = std::move(value);
    // Remove projector grey only in the review copy. Preserve the untouched
    // input for recognition and keep very low-contrast fragments as-is.
    double lo, hi;
    cv::minMaxLoc(image, &lo, &hi);
    cv::Mat paper;
    if (hi - lo > 45 && cv::mean(image)[0] > 135) {
        const auto white = cv::mean(image)[0] + 3;
        image.convertTo(paper, CV_8U, 240. / (white - lo), 15. - 240. * lo / (white - lo));
    } else
        paper = image;
    cv::imencode(".png", paper, word.crop);
    return word;
}

// The row beneath a derivation can itself require math OCR. Revisit
// pending candidates in reading order, after both passes have finished.
void resolveDisplayRows(OcrResult& out, const cv::Mat& gray) {
    auto& rows = out.blocks;
    for (size_t i = rows.size(); i-- > 0;) {
        auto& row = rows[i];
        if (row.words.empty())
            continue;
        auto& w = row.words.front();
        if (row.words.size() == 1 && w.kind == WordKind::Review &&
            !w.pendingContinuation.empty() && i+1 < rows.size()) {
            const auto& next = rows[i+1];
            if (next.column == row.column && !next.light && !next.words.empty() &&
                next.words.front().kind == WordKind::Formula) {
                const auto& rhs = next.words.front();
                const auto a = box(w), b = box(rhs);
                const auto gap = b.y - a.br().y;
                for (const std::string sign : {"≤", "≥", "="}) {
                    auto& lhs = w.pendingContinuation;
                    if (lhs.size() <= sign.size() || lhs.compare(lhs.size()-sign.size(), sign.size(), sign) ||
                        rhs.text.size() <= sign.size() || rhs.text.compare(0, sign.size(), sign) ||
                        gap < -a.height/5 || gap > 2*std::max(a.height, b.height) ||
                        b.x >= a.br().x || b.br().x <= a.x)
                        continue;
                    w = {lhs, w.bounds, 95, WordKind::Formula, {}, {}, {}, "confirmed continuation"};
                    out.decisions.push_back("display relation confirmed by following equation");
                    break;
                }
            }
        }
        for (auto& word : row.words)
            word.pendingContinuation.clear();
    }
    // Two review boxes can omit ink between them, including a leading
    // zero or decimal separator. Keep the whole original interval in one
    // bitmap. Never absorb an accepted word, punctuation or a different row.
    for (auto& row : rows) {
        auto& words = row.words;
        for (size_t j = 1; j < words.size();) {
            auto& left = words[j-1];
            const auto& right = words[j];
            const auto a = box(left), b = box(right);
            const int gap = b.x - a.br().x;
            const int h = std::max(a.height, b.height);
            const int shared = std::min(a.br().y, b.br().y) - std::max(a.y, b.y);
            const auto both = a | b;
            if (left.kind != WordKind::Review || right.kind != WordKind::Review ||
                left.crop.empty() || right.crop.empty() || !left.suffix.empty() || !right.suffix.empty() ||
                !left.exponent.empty() || !right.exponent.empty() || left.cropIncludesSuffix || right.cropIncludesSuffix ||
                gap < 0 || gap > 1.5*h || shared < .6*std::min(a.height, b.height) ||
                both.width > 18*h || both.area() > 1100000 ||
                (both & cv::Rect({}, gray.size())) != both) {
                ++j;
                continue;
            }
            const auto patch = expand(both, 3, 3, gray.size());
            std::vector<unsigned char> original;
            if (!cv::imencode(".png", gray(patch), original)) {
                ++j;
                continue;
            }
            left.bounds = bounds(both);
            left.crop = std::move(original);
            left.reason = "contiguous original review span";
            words.erase(words.begin()+j);
        }
    }
    // A small overlapping detector proposal may be a single glyph from
    // an already verified display. Keep neighbouring or partial crops.
    for (auto& row : rows) {
        if (row.words.size() != 1 || row.words.front().kind != WordKind::Review)
            continue;
        const auto r = box(row.words.front());
        if (r.empty())
            continue;
        for (const auto& other : rows) {
            if (other.words.size() != 1 || other.words.front().kind != WordKind::Formula)
                continue;
            const auto& formula = other.words.front();
            const auto area = box(formula);
            if (formula.text.find('=') != std::string::npos && area.width > 4*r.width &&
                (area & r).area() >= .94*r.area()) {
                row.words.clear();
                out.decisions.push_back("nested glyph already covered by equation");
                break;
            }
        }
    }
    prune(out);
}

// Recover isolated display rows before template matching. In a perspective-
// corrected photo a fraction can generate separate OCR lines (or none at all).
// Work in a fixed coordinate system so these distances are independent of DPI.
void recoverDisplayRows(OcrResult& out, const cv::Mat& gray, LocalModels* models,
                        tesseract::TessBaseAPI* api, FormulaRegions* trace) {
    if (gray.cols < 500 || gray.rows < gray.cols / 4 || gray.rows > gray.cols * 1.2)
        return;
    const double scale = gray.cols / 1200.;
    cv::Mat small, mean, ink;
    cv::resize(gray, small, {1200, cvRound(gray.rows / scale)}, 0, 0, cv::INTER_AREA);
    cv::blur(small, mean, {23, 23});
    ink = (mean - small > 28) & (mean > 145);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(ink, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Rect> parts;
    for (const auto& c : contours) {
        auto b = cv::boundingRect(c);
        if (b.width > 1 && b.width < 200 && b.height < 100 && b.area() > 10)
            parts.push_back(b);
    }
    if (parts.size() > 4000)
        return;
    std::sort(parts.begin(), parts.end(), [](auto a, auto b) { return a.y < b.y; });
    cv::Rect previous;
    for (size_t i = 0; i < parts.size();) {
        auto start = i;
        auto row = parts[i++];
        while (i < parts.size() && parts[i].y <= row.br().y + 7)
            row |= parts[i++];
        if (i - start < 5 || row.width < 105 || row.height < 22 || row.height > 165 ||
            row.y < small.rows * .16 || std::abs(row.x + row.width / 2 - 600) > 55 || row.x < 95 ||
            cv::mean(small(row))[0] < 155)
            continue;
        bool equals = false, fraction = false;
        for (auto k = start; k < i; ++k) {
            auto a = parts[k];
            if (a.width < 13 || a.width < 3 * a.height)
                continue;
            if (a.width > 55 && a.height * 8 < a.width && row.height > 65 &&
                std::abs(a.y - row.y - row.height / 2) < row.height * .2)
                fraction = true;
            for (auto m = k + 1; m < i && parts[m].y <= a.y + 19; ++m) {
                auto b = parts[m];
                if (b.y > a.br().y && std::abs(a.x - b.x) < 4 && std::abs(a.width - b.width) < 4 &&
                    b.width > 3 * b.height)
                    equals = true;
            }
        }
        auto r = expand({cvRound(row.x * scale), cvRound(row.y * scale), cvRound(row.width * scale),
                         cvRound(row.height * scale)},
                        3, 3, gray.size());
        std::string context;
        bool conflict = false;
        for (const auto& l : out.blocks)
            for (const auto& w : l.words) {
                if (!inside(r, box(w)))
                    continue;
                if (l.light || w.kind != WordKind::Text ||
                    (w.confidence > 75 && prose(w.text) && w.text != "при" && w.text != "или" &&
                     w.text != "и"))
                    conflict = true;
                context += w.text + " ";
            }
        // The second row of paired inequalities is sometimes completely
        // absent from the OCR. Require matching extents and line spacing.
        const bool pair = context.empty() && previous.width > 300 && std::abs(previous.x - row.x) < 8 &&
                          std::abs(previous.width - row.width) < 12 &&
                          std::abs(previous.height - row.height) < 8 && row.y - previous.br().y < row.height;
        if (conflict || (!equals && !fraction && !pair && context.find_first_of("=<>") == std::string::npos))
            continue;
        previous = row;
        // Match the single-line hint used by the crop benchmark when the
        // full-page engine missed a relation or split a display across lines.
        if (api && models && models->enabled() && context.find('=') == std::string::npos) {
            auto line = gray(expand(r, 6, 6, gray.size()));
            api->SetPageSegMode(tesseract::PSM_SINGLE_LINE);
            api->SetImage(line.data, line.cols, line.rows, 1, static_cast<int>(line.step));
            std::unique_ptr<char[]> hint(api->GetUTF8Text());
            if (hint) {
                std::string text = hint.get();
                text.erase(text.find_last_not_of(" \r\n\t") + 1);
                if (text.find_first_of("\r\n") == std::string::npos &&
                    (context.empty() || text.find('=') != std::string::npos))
                    context = text;
            }
        }
        for (auto& l : out.blocks) {
            auto& ws = l.words;
            ws.erase(std::remove_if(ws.begin(), ws.end(), [&](auto& w) { return inside(r, box(w)); }),
                     ws.end());
        }
        out.blocks.push_back({{recognize(out, gray, models, r, context, fraction, trace)}, BlockKind::DisplayMath});
    }
    prune(out);
}

void readExpressions(OcrResult& out, const cv::Mat& gray, LocalModels* models, FormulaRegions* trace) {
    for (auto r : fractions(gray)) {
        if (std::any_of(out.blocks.begin(), out.blocks.end(), [&](const auto& line) {
                return line.kind == BlockKind::DisplayMath && !line.words.empty() &&
                       (box(line.words.front()) & r).area() > .5 * r.area();
            }))
            continue;
        for (auto& line : out.blocks)
            for (auto& w : line.words) {
                auto b = box(w);
                if (!line.light && std::abs((b.y + .5 * b.height) - (r.y + .5 * r.height)) < .42 * r.height &&
                    b.height < 1.2 * r.height && !prose(w.text) &&
                    !(expand(r, r.height, 0, gray.size()) & b).empty())
                    r |= b;
            }
        std::string context;
        bool conflict = false;
        for (auto& l : out.blocks)
            for (auto& w : l.words)
                if (inside(r, box(w))) {
                    conflict |= l.light || w.kind != WordKind::Text ||
                                (prose(w.text) && w.confidence > 85 && w.text.size() > 6);
                    context += w.text + " ";
                }
        if (conflict)
            continue;
        for (auto& l : out.blocks) {
            auto& ws = l.words;
            ws.erase(std::remove_if(ws.begin(), ws.end(), [&](auto& w) { return inside(r, box(w)); }),
                     ws.end());
        }
        out.blocks.push_back({{recognize(out, gray, models, r, context, true, trace)}, BlockKind::DisplayMath});
    }
    prune(out);
    for (auto& l : out.blocks) {
        if (l.light || l.kind == BlockKind::Heading)
            continue;
        auto& words = l.words;
        // An overlapping low-confidence box can span a mathematical
        // condition and the following word. Restrict it to its neighbours.
        if (words.size() >= 5 && prose(words.front().text) && prose(words.back().text) &&
            words.front().confidence >= 85 && words.back().confidence >= 85) {
            const auto left = box(words.front()).br().x, right = box(words.back()).x;
            bool overlaps = false, number = false, sentence = false;
            for (size_t j = 1; j + 1 < words.size(); ++j) {
                auto& w = words[j];
                overlaps |= w.confidence < 30 && box(w).br().x > right;
                number |= w.text.find_first_of("0123456789") != std::string::npos;
                sentence |= w.kind != WordKind::Text || (w.confidence > 65 && prose(w.text));
            }
            if (overlaps && number && !sentence && right > left + 40) {
                auto area = box(words[1]);
                std::string hint;
                for (size_t j = 1; j + 1 < words.size(); ++j) {
                    area |= box(words[j]);
                    hint += words[j].text + " ";
                }
                area &= cv::Rect(left, 0, right - left, gray.rows);
                if (area.width > area.height * 2) {
                    auto math = recognize(out, gray, models, area, hint, false, trace);
                    words.erase(words.begin() + 1, words.end() - 1);
                    words.insert(words.begin() + 1, std::move(math));
                }
            }
        }
        auto eligible = [](auto& w) {
            return w.kind == WordKind::Text &&
                   (!prose(w.text) || (w.confidence < 65 && w.text.size() < 7 &&
                                       w.text.find_first_of("()@|®") != std::string::npos));
        };
        for (size_t i = 0; i < words.size();) {
            if (!eligible(words[i])) {
                ++i;
                continue;
            }
            size_t end = i + 1;
            while (end < words.size() && eligible(words[end]))
                ++end;
            // Keep a noisy parenthesised variable with the preceding equation.
            if (end < words.size() && words[end].confidence < 70 &&
                words[end].text.find('(') != std::string::npos &&
                words[end].text.find(')') != std::string::npos && words[end].text.size() <= 10 &&
                std::any_of(
                    words.begin() + i, words.begin() + end,
                    [](auto& w) { return w.text.find('=') != std::string::npos; }))
                ++end;
            if ((!models && end - i == 1 && words[i].text.find(' ') != std::string::npos) ||
                !mathematical(words, i, end)) {
                i = end;
                continue;
            }
            cv::Rect r;
            std::string context;
            for (size_t j = i; j < end; j++) {
                r |= box(words[j]);
                context += words[j].text + " ";
            }
            if (r.width < 8 || r.height < 6 || r.width < r.height * .3) {
                i = end;
                continue;
            }
            auto math = recognize(out, gray, models, r, context, false, trace);
            words.erase(words.begin() + i, words.begin() + end);
            words.insert(words.begin() + i, std::move(math));
            if (words.size() == 1)
                l.kind = BlockKind::DisplayMath;
            ++i;
        }
    }
    // Recheck small isolated tokens only on pages that have established an
    // indexed variable. A spelling correction must never invent a new index.
    std::vector<std::string> indexed;
    std::vector<IndexSample> samples;
    for (auto& l : out.blocks)
        for (auto& w : l.words) {
            if (w.kind != WordKind::Formula || w.text.size() < 4 || w.text[0] < 'a' || w.text[0] > 'z')
                continue;
            if (w.text.substr(1, 3) < "₀" || w.text.substr(1, 3) > "₉")
                continue;
            indexed.push_back(w.text.substr(0, 4));
            if (w.text.size() > 4 && w.text[4] == '=') {
                auto sample = indexSample(gray, expand(box(w), 5, 6, gray.size()), indexed.back());
                if (!sample.base.empty())
                    samples.push_back(sample);
            }
        }
    if (models && !indexed.empty()) {
        for (auto& l : out.blocks)
            for (auto& w : l.words) {
                if (w.kind != WordKind::Text || w.confidence >= 90 || w.text.size() > 3 || w.text.empty() ||
                    w.bounds.width < 1.1 * w.bounds.height || w.bounds.width > 2 * w.bounds.height || l.light)
                    continue;
                auto rect = expand(box(w), 5, 6, gray.size());
                if (trace)
                    trace->push_back({"index", box(w), rect, gray.size()});
                auto text = models->read('F', gray(rect), w.text);
                const bool fallback = text.empty() && !samples.empty();
                if (fallback)
                    text = matchIndex(samples, gray, rect);
                if (std::find(indexed.begin(), indexed.end(), text) != indexed.end()) {
                    w.text = text;
                    w.kind = WordKind::Formula;
                    w.reason = fallback ? "same-page index shape" : "repeated neural index";
                } else if (w.text.front() == '$' || w.text.back() == ':' ||
                           (w.text.size() == 2 && static_cast<unsigned char>(w.text[0]) >= 192)) {
                    w.kind = WordKind::Review;
                    w.text = "[?]";
                    w.reason = "possible index";
                    cv::imencode(".png", gray(rect), w.crop);
                }
            }
    }
}

// Read each line of a saturated panel separately. A title need not have
// survived the first OCR pass. Never replace a panel with a partial reading.
void recoverPanels(OcrResult& out, const cv::Mat& color, const cv::Mat& gray, LocalModels& models,
                   bool detected, bool checkSymbols) {
    cv::Mat hsv, mask;
    cv::cvtColor(color, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(32, 78, 60), cv::Scalar(140, 255, 255), mask);
    // Preserve the normal panel pass. Retry only uncovered panels where
    // saturation alone joined the header to a pale projected background.
    if (detected) {
        cv::inRange(hsv, cv::Scalar(95, 32, 60), cv::Scalar(140, 255, 185), mask);
        mask &= gray < 175;
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {13, 19}));
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {19, 19}));
    }
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (auto& c : contours) {
        if (!models.enabled() || cv::contourArea(c) < gray.total() * .006)
            continue;
        auto band = cv::minAreaRect(c);
        if (band.size.width < band.size.height) {
            std::swap(band.size.width, band.size.height);
            band.angle -= 90;
        }
        int w = cvRound(band.size.width), h = cvRound(band.size.height);
        if (w < .32 * gray.cols || h < 23 || w < 7 * h || std::abs(band.angle) > 7 ||
            cv::contourArea(c) < .76 * w * h)
            continue;
        auto area = band.boundingRect() & cv::Rect({}, gray.size());
        if (detected && std::any_of(out.blocks.begin(), out.blocks.end(), [&](const auto& line) {
                return std::any_of(line.words.begin(), line.words.end(), [&](const auto& w) {
                    return inside(area, box(w)) && (w.kind != WordKind::Text ||
                           w.reason == "PP-OCRv5 panel" || (w.confidence >= 80 && prose(w.text)));
                });
            }))
            continue;
        auto rot = cv::getRotationMatrix2D(band.center, band.angle, 1);
        rot.at<double>(0, 2) += w * .5 - band.center.x;
        rot.at<double>(1, 2) += h * .5 - band.center.y;
        cv::Mat flat, bright;
        cv::warpAffine(gray, flat, rot, {w, h}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        cv::threshold(flat, bright, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        // Ignore highlights where a rounded panel meets the projection background.
        const int edge = std::max(h / 9, w / 105);
        bright.colRange(0, edge).setTo(0);
        bright.colRange(w - edge, w).setTo(0);
        bright.rowRange(0, std::max(3, h / 13)).setTo(0);
        bright.rowRange(h - std::max(3, h / 13), h).setTo(0);
        std::vector<std::vector<cv::Point>> noise;
        cv::findContours(bright, noise, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (auto& part : noise) {
            auto r = cv::boundingRect(part);
            if (r.height < h * .055 || (r.br().x >= w - edge && r.width < w * .012))
                cv::drawContours(bright, std::vector<std::vector<cv::Point>>{part}, 0, cv::Scalar(0),
                                 cv::FILLED);
        }
        std::vector<cv::Rect> lines;
        for (int y = 0; y < h; y++) {
            if (cv::countNonZero(bright.row(y)) < std::max(5, w / 160))
                continue;
            if (lines.empty() || y - lines.back().br().y > h * .04)
                lines.emplace_back(0, y, w, 1);
            else
                lines.back().height = y - lines.back().y + 1;
        }
        std::string title;
        for (auto line : lines) {
            if (line.height < h * .19)
                continue;
            auto ink = cv::boundingRect(bright(line));
            if (ink.width < h || ink.x + ink.width > w - edge - 1) {
                title.clear();
                break;
            }
            ink.y += line.y;
            auto roi = expand(ink, line.height / 4, line.height / 6, flat.size());
            cv::Mat crop;
            cv::bitwise_not(flat(roi), crop);
            auto text = models.read('H', crop, "");
            // The text recognizer can omit a trailing symbol even when
            // it confidently reads every word. Check an isolated suffix
            // against the inverted source and require a verified prefix.
            if (checkSymbols && line == lines.back()) {
                const int gap = std::max(4, line.height / 4);
                for (int x = ink.br().x - line.height / 4; x > ink.x + 2 * line.height &&
                     x > ink.br().x - 3 * line.height; --x) {
                    if (cv::countNonZero(bright(cv::Rect(x - gap, ink.y, gap, ink.height))))
                        continue;
                    auto suffix = cv::boundingRect(bright(cv::Rect(x, ink.y, ink.br().x - x, ink.height)));
                    if (suffix.height < .54 * line.height || suffix.width < .25 * line.height)
                        break;
                    const auto padded = expand(ink, line.height / 4, line.height * 3 / 8, flat.size());
                    cv::Mat letters;
                    cv::bitwise_not(flat(padded).colRange(0, x - padded.x - gap / 2), letters);
                    auto prefix = models.read('H', letters, "");
                    if (!prefix.empty() && (text.empty() || text == prefix)) {
                        suffix += cv::Point(x, ink.y);
                        cv::Mat glyph;
                        // The projection threshold may discard the ascender of a
                        // thin glyph. Keep a margin from the original grey band.
                        int dy = suffix.height < .85 * line.height ? line.height / 3 : 5;
                        cv::bitwise_not(flat(expand(suffix, 5, dy, flat.size())), glyph);
                        auto symbol = models.read('F', glyph, "");
                        if (symbol == "δ" || symbol == "Δ" || symbol == "α" || symbol == "β" || symbol == "π" ||
                            ((symbol.rfind("Δ(", 0) == 0 || symbol.rfind("δ(", 0) == 0) &&
                             symbol.back() == ')' && symbol.size() <= 8))
                            text = prefix + " " + symbol;
                    }
                    break;
                }
            }
            if (text.empty()) {
                title.clear();
                break;
            }
            if (!title.empty())
                title += " ";
            title += text;
        }
        if (title.empty())
            continue;
        bool keep = false;
        for (auto& l : out.blocks) {
            int bytes = 0;
            for (auto& v : l.words)
                if (inside(area, box(v))) {
                    bytes += v.text.size();
                    if (v.kind != WordKind::Text || strong(v.text))
                        keep = true;
                }
            if (bytes > int(title.size() * 1.14) + 4)
                keep = true;
            if (bytes && std::any_of(l.words.begin(), l.words.end(), [&](const auto& v) {
                    return v.confidence > 75 && v.text.size() > 4 && !inside(area, box(v)) &&
                           std::abs(box(v).y + .5 * box(v).height - band.center.y) < .45 * h;
                }))
                keep = true;
        }
        if (keep)
            continue;
        // Test actual rotated panel coordinates. The bounding rectangle can
        // overlap the text immediately below a tilted panel.
        for (auto& l : out.blocks) {
            auto& ws = l.words;
            ws.erase(std::remove_if(ws.begin(), ws.end(),
                                    [&](auto& v) {
                                        if (v.kind != WordKind::Text)
                                            return false;
                                        auto b = box(v);
                                        double x = b.x + .5 * b.width, y = b.y + .5 * b.height;
                                        double ly = rot.at<double>(1, 0) * x + rot.at<double>(1, 1) * y +
                                                    rot.at<double>(1, 2);
                                        return ly >= -h * .08 && ly < h * 1.11 && x >= area.x - h * .55 &&
                                               x < area.br().x + h * .75;
                                    }),
                     ws.end());
        }
        out.blocks.push_back({{{title, bounds(area), 95, WordKind::Text, {}, {}, {}, "PP-OCRv5 panel"}},
                              BlockKind::Heading,
                              0,
                              true});
        out.decisions.push_back("PP-OCRv5 panel");
    }
    prune(out);
}
} // namespace lecture2pdf
