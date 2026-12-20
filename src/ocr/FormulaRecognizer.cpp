#include "ocr/FormulaRecognizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>

namespace lecture2pdf {
namespace {
struct Sample {
    const char* symbol;
    double ratio;
    std::array<unsigned char, 576> pixels;
};
constexpr Sample samples[] = {
#include "math_samples.inc"
    {nullptr, 0, {}}};

struct Glyph {
    cv::Rect box;
    std::string symbol;
    double best = 0, second = 0;
    int right() const { return box.x + box.width; }
    int bottom() const { return box.y + box.height; }
    double cy() const { return box.y + box.height * .5; }
    bool digit() const { return symbol.size() == 1 && symbol[0] >= '0' && symbol[0] <= '9'; }
    bool letter() const { return symbol.size() == 1 && symbol[0] >= 'a' && symbol[0] <= 'z'; }
    bool angle() const { return symbol == "<" || symbol == ">"; }
};

// Compare only pixels of this component. Use area integration also when
// upsampling small marks: nearest-neighbour scaling changes the runner-up.
Glyph classify(const cv::Mat& labels, int id, cv::Rect box) {
    Glyph g{box, {}};
    const int w = box.width, h = box.height;
    if (h < 7 || w < 4 || w >= 3 * h || !samples[0].symbol)
        return g;
    std::array<float, 576> a{};
    for (int j = 0; j < h; ++j) {
        auto row = labels.ptr<int>(j + box.y) + box.x;
        for (int i = 0; i < w; ++i)
            if (row[i] == id) {
                int x = i * 24, y = j * 24;
                for (int v = y / h; v <= (y + 23) / h; v++)
                    for (int u = x / w; u <= (x + 23) / w; u++)
                        a[v * 24 + u] += (std::min(x + 24, (u + 1) * w) - std::max(x, u * w)) *
                                         (std::min(y + 24, (v + 1) * h) - std::max(y, v * h)) / float(w * h);
            }
    }
    double aa = 0;
    for (float f : a)
        aa += f * f;
    std::map<std::string, double> scores;
    for (const auto& s : samples) {
        if (!s.symbol)
            break;
        double shape = std::abs(std::log(w / double(h) / s.ratio));
        if (shape > .85)
            continue;
        double dot = 0, bb = 0;
        for (size_t k = 0; k < a.size(); k++) {
            dot += a[k] * s.pixels[k];
            bb += s.pixels[k] * s.pixels[k];
        }
        auto& score = scores[s.symbol];
        score = std::max(score, dot / std::sqrt(aa * bb + 1e-9) - .16 * shape);
    }
    for (const auto& [key, score] : scores) {
        if (score > g.best) {
            g.second = g.best;
            g.best = score;
            g.symbol = key;
        } else
            g.second = std::max(score, g.second);
    }
    return g;
}

std::vector<Glyph> components(const cv::Mat& gray, const cv::Mat& mean, int delta) {
    cv::Mat diff, mask, labels, stats, centers;
    cv::subtract(mean, gray, diff, cv::noArray(), CV_32F);
    cv::compare(diff, delta, mask, cv::CMP_GT);
    std::vector<Glyph> result;
    int count = cv::connectedComponentsWithStats(mask, labels, stats, centers);
    for (int id = 1; id < count; ++id) {
        const int* p = stats.ptr<int>(id);
        if (p[4] < 7 || p[2] > gray.cols / 5 || p[3] > gray.rows / 5)
            continue;
        if (result.size() >= 2500)
            break;
        result.push_back(classify(labels, id, {p[0], p[1], p[2], p[3]}));
    }
    std::sort(result.begin(), result.end(), [](auto& a, auto& b) { return a.box.x < b.box.x; });
    return result;
}

// A second parallel stroke distinguishes an equals sign from a definition dash.
bool pairedStroke(const cv::Rect& d, const std::vector<Glyph>& glyphs) {
    return std::any_of(glyphs.begin(), glyphs.end(), [&](const Glyph& g) {
        const auto b = g.box;
        const int distance = std::abs(d.y - b.y);
        return distance > 0 && distance < .52 * d.width && b.height < .30 * d.width &&
               std::abs(b.x - d.x) < .2 * d.width && std::abs(b.width - d.width) < .25 * d.width;
    });
}

// Italic variables can be split into several disconnected strokes.
// Match their union only where a horizontal definition dash follows.
void splitLetters(const cv::Mat& gray, const cv::Mat& mean, const std::vector<Glyph>& glyphs,
                  std::vector<Formula>& definitions) {
    for (auto& dash : glyphs) {
        const auto d = dash.box;
        if (d.width < 10 || d.width < 4 * d.height || d.width > gray.cols / 12 || pairedStroke(d, glyphs))
            continue;
        cv::Rect box;
        int parts = 0;
        for (auto& g : glyphs) {
            if (g.right() >= d.x || d.x - g.right() > 1.55 * d.width ||
                std::abs(g.cy() - dash.cy()) > .28 * d.width || g.box.height < .56 * d.width ||
                g.box.height > 1.3 * d.width)
                continue;
            box |= g.box;
            ++parts;
        }
        if (parts < 2 || parts > 4 || box.width > 1.45 * d.width || box.width < .7 * d.width)
            continue;
        cv::Mat mask;
        cv::subtract(mean(box), gray(box), mask, cv::noArray(), CV_32F);
        cv::compare(mask, 23, mask, cv::CMP_GT);
        mask.convertTo(mask, CV_32S);
        auto g = classify(mask, 255, {0, 0, box.width, box.height});
        if (g.letter() && g.best > .75 && g.best - g.second > .02)
            definitions.push_back({box | d, g.symbol + " —", {}, false, "split letter and dash"});
    }
}

std::string comparison(const Glyph& angle, const std::vector<Glyph>& glyphs, double height, Formula& f) {
    if (!angle.angle() || angle.best < .74)
        return {};
    f.box |= angle.box;
    const auto& b = angle.box;
    for (const auto& d : glyphs) {
        int overlap = std::min(d.right(), angle.right()) - std::max(d.box.x, b.x);
        if (d.box.y < angle.bottom() || d.box.y - angle.bottom() > .4 * height || overlap < .5 * b.width ||
            d.box.height > .24 * height)
            continue;
        if (overlap < .75 * b.width || d.box.width > 1.25 * b.width || d.box.width < 4 * d.box.height) {
            f.review = true;
            continue;
        }
        f.box |= d.box;
        return angle.symbol == "<" ? "≤" : "≥";
    }
    if (angle.best < .77 || b.height > 1.12 * height)
        f.review = true;
    return angle.symbol;
}

std::vector<Formula> parse(const std::vector<Glyph>& glyphs, std::vector<Formula>* definitions) {
    std::vector<Formula> result;
    for (const auto& anchor : glyphs) {
        if (definitions && anchor.letter() && anchor.best > .78) {
            // A standalone italic letter followed by a horizontal dash.
            for (const auto& d : glyphs) {
                double h = anchor.box.height;
                if (d.box.x < anchor.right() + .18 * h || d.box.x > anchor.right() + 1.6 * h ||
                    std::abs(d.cy() - anchor.cy()) > .35 * h || d.box.width < .65 * h ||
                    d.box.width > 1.6 * h || d.box.height > .25 * h || pairedStroke(d.box, glyphs))
                    continue;
                definitions->push_back(
                    {anchor.box | d.box, anchor.symbol + " —", {}, false, "letter and dash"});
                break;
            }
        }
        if (!anchor.digit() || anchor.best < .79 || anchor.box.height < 12)
            continue;
        const double H = anchor.box.height;
        std::vector<const Glyph*> row;
        auto start = std::lower_bound(glyphs.begin(), glyphs.end(), anchor.box.x - 5 * H,
                                      [](auto& g, double x) { return g.box.x < x; });
        for (auto it = start; it != glyphs.end() && it->box.x < anchor.box.x + 18 * H; ++it) {
            // Ascenders of small italic superscripts can extend beyond the normal row.
            const bool raised = it->box.x > anchor.box.x && it->box.height < .74 * H &&
                                it->bottom() > anchor.box.y && it->cy() < anchor.cy() &&
                                anchor.cy() - it->cy() < .68 * H;
            if ((raised || std::abs(it->cy() - anchor.cy()) < .45 * H) && it->box.height >= .28 * H &&
                it->box.height < 1.72 * H)
                row.push_back(&*it);
        }
        size_t i = std::find(row.begin(), row.end(), &anchor) - row.begin();
        if (i > 0 && anchor.box.x - row[i - 1]->right() < .32 * H && row[i - 1]->digit())
            continue;
        Formula f{anchor.box, {}, {}, false, {}};
        auto gap = [&](size_t k) { return row[k]->box.x - row[k - 1]->right(); };
        auto number = [&](size_t& j) {
            std::string value;
            while (j < row.size()) {
                const Glyph& g = *row[j];
                if (!g.digit() || g.box.height < .75 * H || g.best < .76 ||
                    (!value.empty() && gap(j) > .34 * H))
                    break;
                value += g.symbol;
                f.box |= g.box;
                ++j;
            }
            return value;
        };
        size_t j = i;
        std::string left = number(j);
        if (left.empty() || j == row.size())
            continue;
        auto& next = *row[j];
        if (gap(j) < .34 * H && gap(j) >= -.08 * H && next.box.height < .74 * H &&
            next.bottom() < anchor.bottom() - .24 * H && next.box.width > .19 * H) {
            f.base = left;
            f.box |= next.box;
            f.review = next.best < .78 || next.best - next.second < .04 || !(next.letter() || next.digit());
            f.exponent = next.symbol;
            if (i >= 2 && row[i - 1]->symbol == "×" && gap(i) < H && gap(i - 1) < H) {
                auto& v = *row[i - 2];
                f.review |= !v.letter() || v.best < .78 || row[i - 1]->best < .8;
                f.base = v.symbol + " × " + left;
                f.box |= v.box | row[i - 1]->box;
            }
            result.push_back(f);
            continue;
        }
        if (gap(j) > H)
            continue;
        auto first = comparison(next, glyphs, H, f);
        if (first.empty())
            continue;
        ++j;
        int bars = 0;
        std::string middle;
        while (j < row.size() && j <= i + 7 && gap(j) <= H) {
            const auto& g = *row[j];
            if (g.angle())
                break;
            if (g.box.height > H && g.box.width < .24 * H) {
                ++bars;
                middle += "|";
            } else if (g.letter() && g.best > .76) {
                // Three thresholds can agree on the wrong variable if two
                // templates are nearly tied. Require independent confirmation.
                f.review |= g.best - g.second < .02;
                middle += g.symbol;
            } else
                break;
            f.box |= g.box;
            ++j;
        }
        if (j >= row.size() || middle.empty() || gap(j) > H)
            continue;
        auto second = comparison(*row[j], glyphs, H, f);
        if (second.empty())
            continue;
        if (bars != 0 && (bars != 2 || middle.front() != '|' || middle.back() != '|'))
            f.review = true;
        ++j;
        if (j >= row.size() || gap(j) > H)
            continue;
        const auto right = number(j);
        if (right.empty())
            continue;
        f.base = left + " " + first + " " + middle + " " + second + " " + right;
        result.push_back(f);
    }
    return result;
}

} // namespace

MathPage findMath(const cv::Mat& gray) {
    MathPage page;
    if (!samples[0].symbol || gray.empty())
        return page;
    page.hasAtlas = true;
    int radius = std::clamp(cvRound(gray.cols * .006), 5, 60);
    cv::Mat mean;
    cv::boxFilter(gray, mean, CV_32F, {2 * radius + 1, 2 * radius + 1});
    struct Vote {
        Formula f;
        int passes = 0;
        int matching = 1;
    };
    std::vector<Vote> votes;
    for (int delta : {20, 23, 26}) {
        auto glyphs = components(gray, mean, delta);
        if (delta == 23)
            splitLetters(gray, mean, glyphs, page.definitions);
        auto candidates = parse(glyphs, delta == 23 ? &page.definitions : nullptr);
        for (auto& c : candidates) {
            auto match = std::find_if(votes.begin(), votes.end(), [&](const Vote& v) {
                const double common = (v.f.box & c.box).area();
                return common > .7 * (v.f.box.area() + c.box.area() - common);
            });
            if (match == votes.end())
                votes.push_back({c, 1});
            else {
                auto& f = match->f;
                const bool agrees = f.base == c.base && f.exponent == c.exponent;
                if (agrees)
                    ++match->matching;
                f.review |= c.review || !agrees;
                f.box |= c.box;
                ++match->passes;
            }
        }
    }
    for (auto& vote : votes) {
        auto& f = vote.f;
        // A faint leading digit can disappear on one mask. Do not let the
        // resulting suffix replace the larger expression or its review crop.
        if (std::any_of(votes.begin(), votes.end(), [&](const Vote& other) {
                const auto& b = other.f.box;
                return b.area() > 1.15 * f.box.area() && (b & f.box).area() > .92 * f.box.area();
            }))
            continue;
        f.review |= vote.passes != 3;
        f.reason = f.review ? "ambiguous glyph or incomplete votes" : "three matching component passes";
        if (f.review) {
            if (vote.matching >= 2 && (!f.exponent.empty() || vote.matching == vote.passes)) {
                f.candidateBase = f.base;
                f.candidateExponent = f.exponent;
            }
            f.base.clear();
            f.exponent.clear();
        }
        page.formulas.push_back(f);
    }
    return page;
}
} // namespace lecture2pdf
