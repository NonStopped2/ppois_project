#include "processing/ImageProcessor.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <vector>
#include <utility>

namespace lecture2pdf {
namespace {

constexpr int preferredLongEdge = 1400;
constexpr int maximumLongEdge = 2400;
constexpr int detectionLongEdge = 1000;

using Corners = std::array<cv::Point2f, 4>;

cv::Mat readPage(const std::filesystem::path& path) {
    // IMREAD_UNCHANGED preserves PNG alpha but disables EXIF rotation on camera JPEGs.
    constexpr std::array<unsigned char, 8> pngSignature{137, 80, 78, 71, 13, 10, 26, 10};
    std::array<unsigned char, 8> signature{};
    std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(signature.data()), signature.size());
    if (signature != pngSignature) {
        return cv::imread(path.string(), cv::IMREAD_COLOR);
    }

    auto image = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (image.depth() == CV_16U) {
        image.convertTo(image, CV_8U, 1.0 / 257);
    }
    if (image.empty() || image.channels() == 3) {
        return image;
    }
    cv::Mat page;
    if (image.channels() == 1) {
        cv::cvtColor(image, page, cv::COLOR_GRAY2BGR);
        return page;
    }
    if (image.type() != CV_8UC4) {
        throw std::runtime_error("Unsupported PNG pixel format");
    }
    // Composite onto white paper before detecting edges and recognizing text.
    page.create(image.size(), CV_8UC3);
    for (int y = 0; y < image.rows; ++y) {
        const auto* source = image.ptr<cv::Vec4b>(y);
        auto* destination = page.ptr<cv::Vec3b>(y);
        for (int x = 0; x < image.cols; ++x) {
            const int alpha = source[x][3];
            for (int channel = 0; channel < 3; ++channel) {
                destination[x][channel] = 255 - ((255 - source[x][channel]) * alpha + 127) / 255;
            }
        }
    }
    return page;
}

int borderMargin(cv::Size size) {
    return std::max(5, std::min(size.width, size.height) / 50);
}

bool isPlausibleSlide(const std::vector<cv::Point>& corners, cv::Size imageSize, bool allowSides = false) {
    const int shortEdge = std::min(imageSize.width, imageSize.height);
    const int margin = borderMargin(imageSize);
    for (std::size_t index = 0; index < corners.size(); ++index) {
        const auto corner = corners[index];
        if ((!allowSides && (corner.x < margin || corner.x >= imageSize.width - margin)) || corner.y < margin ||
            corner.y >= imageSize.height - margin) {
            return false;
        }
        const cv::Point2d previous = corners[(index + 3) % 4] - corner;
        const cv::Point2d next = corners[(index + 1) % 4] - corner;
        const double sideLength = cv::norm(next);
        if (sideLength < shortEdge * 0.14 ||
            std::abs(previous.dot(next)) > 0.78 * cv::norm(previous) * sideLength) {
            return false;
        }
    }
    return true;
}

bool separatesSlideFromBackground(const cv::Mat& gray, const std::vector<cv::Point>& corners) {
    // Sample past the blurred edge so a drawn outline with similar regions on
    // either side does not count as a slide boundary.
    const int offset = borderMargin(gray.size());
    int brighterSides = 0;
    int darkerSides = 0;
    for (std::size_t index = 0; index < corners.size(); ++index) {
        const cv::Point2d start = corners[index];
        const cv::Point2d side = corners[(index + 1) % 4] - corners[index];
        const cv::Point2d normal = cv::Point2d(-side.y, side.x) * (offset / cv::norm(side));
        int brighterSamples = 0;
        int darkerSamples = 0;
        for (int sample = 2; sample <= 8; ++sample) {
            const auto center = start + side * (sample / 10.0);
            const int inside = gray.at<unsigned char>(cv::Point(center + normal));
            const int outside = gray.at<unsigned char>(cv::Point(center - normal));
            brighterSamples += inside - outside > 18;
            darkerSamples += outside - inside > 18;
        }
        brighterSides += brighterSamples >= 4;
        darkerSides += darkerSamples >= 4;
    }
    return brighterSides >= 3 || darkerSides >= 3;
}

// A bright slide body often has a darker title above it. Measure the
// coloured band in projective coordinates, excluding the browser bar.
std::optional<Corners> titledSlide(const cv::Mat& thumbnail, const cv::Mat& gray, bool muted = false) {
    cv::Mat body = gray > 165;
    cv::morphologyEx(body, body, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {7, 7}));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(body, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
        return std::nullopt;
    auto largest = std::max_element(contours.begin(), contours.end(), [](const auto& a, const auto& b) {
        return cv::contourArea(a) < cv::contourArea(b);
    });
    std::iter_swap(contours.begin(), largest);
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area < .10 * gray.total())
            continue;
        std::vector<cv::Point> q;
        cv::approxPolyDP(contour, q, .02 * cv::arcLength(contour, true), true);
        if (q.size() != 4 || !cv::isContourConvex(q) || !isPlausibleSlide(q, gray.size(), muted) ||
            std::abs(cv::contourArea(q) - area) > .06 * area)
            continue;
        if (cv::contourArea(q, true) < 0)
            std::reverse(q.begin(), q.end());
        std::rotate(
            q.begin(),
            std::min_element(q.begin(), q.end(), [](auto a, auto b) { return a.x + a.y < b.x + b.y; }),
            q.end());
        Corners src;
        std::copy(q.begin(), q.end(), src.begin());
        Corners dst{{{0, 80}, {400, 80}, {400, 320}, {0, 320}}};
        const auto transform = cv::getPerspectiveTransform(src.data(), dst.data());
        cv::Mat title, hsv, ink;
        cv::warpPerspective(thumbnail, title, transform, {400, 80});
        cv::cvtColor(title, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv, cv::Scalar(0, 82, 65), cv::Scalar(180, 255, 255), ink);
        // Some projectors produce a desaturated blue band. Only relax the
        // side margin for a wide, bright body with this continuous header.
        if (muted) {
            if (cv::contourArea(q) < .24 * gray.total() ||
                cv::norm(src[0] - src[1]) < .6 * gray.cols)
                continue;
            cv::inRange(hsv, cv::Scalar(95, 32, 65), cv::Scalar(140, 255, 175), ink);
        }
        int start = 80;
        for (int y = 75; y >= 0; --y) {
            if (cv::countNonZero(ink.row(y)) < 60)
                break;
            start = y;
        }
        if (start < 2 || start > (muted ? 56 : 66))
            continue;
        dst[0].y = dst[1].y = start - 1;
        cv::perspectiveTransform(dst, src, transform.inv());
        if (muted && src[1].x > gray.cols - 1 && src[1].x < gray.cols * 1.04)
            src[1].x = float(gray.cols - 1);
        if (src[0].y >= 0 && src[1].y >= 0 && src[0].x >= 0 && src[1].x < gray.cols)
            return src;
    }
    return std::nullopt;
}

// A nearly axis-aligned box on a white page can be a content panel.
// Preserve the surrounding page if a band outside the box contains text.
bool hasPageTextOutside(const cv::Mat& gray, const std::vector<cv::Point>& corners) {
    const auto rect = cv::boundingRect(corners);
    if (cv::contourArea(corners) < .96 * rect.area())
        return false;
    const int gap = std::max(3, gray.rows / 100);
    auto textBand = [&](int top, int bottom) {
        if (bottom - top < 2 * gap)
            return false;
        const auto band = gray.rowRange(top, bottom);
        if (cv::countNonZero(band > 230) < .80 * band.total())
            return false;
        std::vector<std::vector<cv::Point>> glyphs;
        cv::findContours(band < 155, glyphs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        return std::count_if(glyphs.begin(), glyphs.end(), [&](const auto& glyph) {
            const auto b = cv::boundingRect(glyph);
            return b.height >= gap && b.width >= 2 && b.width <= 5 * b.height &&
                   b.height < gray.rows / 8;
        }) >= 4;
    };
    return textBand(0, rect.y - gap) || textBand(rect.br().y + gap, gray.rows);
}

std::optional<Corners> findSlideCorners(const cv::Mat& pixels) {
    const double scale = std::min(1.0, static_cast<double>(detectionLongEdge) /
                                       std::max(pixels.rows, pixels.cols));
    const cv::Size size(cvRound(pixels.cols * scale), cvRound(pixels.rows * scale));
    if (std::min(size.width, size.height) < 100) {
        return std::nullopt;
    }
    cv::Mat thumbnail;
    cv::resize(pixels, thumbnail, size, 0, 0, cv::INTER_AREA);
    cv::Mat gray;
    cv::cvtColor(thumbnail, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, {5, 5}, 0);
    auto slide = titledSlide(thumbnail, gray);
    if (!slide && gray.rows > gray.cols)
        slide = titledSlide(thumbnail, gray, true);
    if (slide) {
        for (auto& pt : *slide) {
            pt.x *= float(pixels.cols) / size.width;
            pt.y *= float(pixels.rows) / size.height;
        }
        return slide;
    }
    cv::Mat edges;
    cv::Canny(gray, edges, 40, 120);
    cv::morphologyEx(edges, edges, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {5, 5}));

    cv::Mat hsv, screen;
    cv::cvtColor(thumbnail, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cv::Scalar(0,0,120), cv::Scalar(180,95,255), screen);
    cv::morphologyEx(screen, screen, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {13,13}));
    const double imageArea = size.area();
    std::vector<cv::Point> best;
    double bestScore = 0;
    for (const auto& map : {edges,screen}) {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(map, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& contour : contours) {
            const double outline = cv::contourArea(contour);
            if (outline < .09 * imageArea)
                continue;
            for (double epsilon : {.015,.025,.04}) {
                std::vector<cv::Point> polygon;
                cv::approxPolyDP(contour, polygon, epsilon * cv::arcLength(contour,true), true);
                if (polygon.size()!=4 || !cv::isContourConvex(polygon))
                    continue;
                const double area = cv::contourArea(polygon);
                if (area < .11*imageArea || area > .94*imageArea ||
                    std::abs(outline-area) > .14*area || !isPlausibleSlide(polygon,size) ||
                    !separatesSlideFromBackground(gray,polygon))
                    continue;
                cv::Mat mask=cv::Mat::zeros(size,CV_8U), ink;
                cv::fillConvexPoly(mask,polygon,cv::Scalar(255));
                cv::polylines(mask,polygon,true,cv::Scalar(0),borderMargin(size)*2);
                cv::bitwise_and(mask,edges,ink);
                const double density=cv::countNonZero(ink)/area;
                if (density < .001)
                    continue;
                const double score=std::sqrt(area/imageArea)*std::min(density,.045);
                if (score > bestScore && !hasPageTextOutside(gray, polygon)) {
                    best=polygon;
                    bestScore=score;
                }
            }
        }
    }
    if (best.empty())
        return std::nullopt;

    if (cv::contourArea(best, true) < 0) {
        std::reverse(best.begin(), best.end());
    }
    const auto topLeft = std::min_element(best.begin(), best.end(),
        [](const cv::Point& left, const cv::Point& right) {
            return left.x + left.y < right.x + right.y;
        });
    std::rotate(best.begin(), topLeft, best.end());
    Corners fullSize;
    for (std::size_t index = 0; index < fullSize.size(); ++index) {
        fullSize[index] = {static_cast<float>(best[index].x) * pixels.cols / size.width,
                           static_cast<float>(best[index].y) * pixels.rows / size.height};
    }
    return fullSize;
}

cv::Mat rectify(const cv::Mat& pixels, const Corners& source) {
    int width = cvRound(std::max(cv::norm(source[1] - source[0]), cv::norm(source[2] - source[3])));
    const int height = cvRound(std::max(cv::norm(source[3] - source[0]), cv::norm(source[2] - source[1])));
    // A side view foreshortens the horizontal axis. Limit the correction
    // to landscape projectors with a substantial difference in side lengths.
    const double shorter = std::min(cv::norm(source[3] - source[0]), cv::norm(source[2] - source[1]));
    if (shorter < .93 * height && width >= height && width < 1.30 * height)
        width = cvRound(std::min(1.30 * height, width * (height / shorter)));
    const auto right = static_cast<float>(width - 1);
    const auto bottom = static_cast<float>(height - 1);
    const Corners destination{{{0, 0}, {right, 0}, {right, bottom}, {0, bottom}}};
    cv::Mat corrected;
    cv::warpPerspective(pixels, corrected, cv::getPerspectiveTransform(source.data(), destination.data()),
                        {width, height});
    return corrected;
}

// If unreliable borders prevent a projective crop, deskew only when
// rafts of text baselines in independent bands agree; never crop this fallback.
cv::Mat deskewText(const cv::Mat& pixels) {
    const double scale = std::min(1.0, double(detectionLongEdge)/std::max(pixels.rows,pixels.cols));
    cv::Mat small, gray, ink;
    cv::resize(pixels,small,{},scale,scale,cv::INTER_AREA);
    if (std::min(small.cols,small.rows)<100)
        return pixels;
    cv::cvtColor(small,gray,cv::COLOR_BGR2GRAY);
    cv::morphologyEx(gray,ink,cv::MORPH_BLACKHAT,
                     cv::getStructuringElement(cv::MORPH_RECT,{17,7}));
    cv::threshold(ink,ink,20,255,cv::THRESH_BINARY);
    cv::dilate(ink,ink,cv::getStructuringElement(cv::MORPH_RECT,{11,3}));
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(ink,lines,1,CV_PI/180,45,ink.cols*.12,ink.cols*.035);
    std::vector<std::pair<double,int>> scores;
    for (const auto& l : lines) {
        const double a=std::atan2(double(l[3]-l[1]),double(l[2]-l[0]))*180/CV_PI;
        if (std::abs(a)<=23)
            scores.emplace_back(a,std::min(7,4*(l[1]+l[3])/ink.rows));
    }
    if (scores.size()<5)
        return pixels;
    std::sort(scores.begin(),scores.end());
    const double angle=scores[scores.size()/2].first;
    std::array<bool,8> bands{};
    for (const auto& score : scores)
        if (std::abs(score.first-angle)<=2)
            bands[score.second]=true;
    // Small rotations are already handled by line OCR; avoid a second resampling.
    if (std::abs(angle) < 3 || std::count(bands.begin(), bands.end(), true) < 3 ||
        scores[scores.size() * 3 / 4].first - scores[scores.size() / 4].first > 4)
        return pixels;
    const cv::Point2f center(pixels.cols*.5f,pixels.rows*.5f);
    const auto canvas=cv::RotatedRect(center,cv::Size2f(pixels.size()),float(angle)).boundingRect2f();
    auto transform=cv::getRotationMatrix2D(center,angle,1);
    transform.at<double>(0,2)+=(canvas.width-pixels.cols)*.5;
    transform.at<double>(1,2)+=(canvas.height-pixels.rows)*.5;
    cv::Mat result;
    cv::warpAffine(pixels,result,transform,{cvCeil(canvas.width),cvCeil(canvas.height)},
                   cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar(255,255,255));
    return result;
}

cv::Mat resizeForOcr(const cv::Mat& pixels) {
    const int longEdge = std::max(pixels.cols, pixels.rows);
    const int target = longEdge < preferredLongEdge
        ? std::min(preferredLongEdge, longEdge * 2)
        : std::min(maximumLongEdge, longEdge);
    if (target == longEdge) {
        return pixels;
    }
    const double scale = static_cast<double>(target) / longEdge;
    const cv::Size dimensions(std::max(1, cvRound(pixels.cols * scale)),
                              std::max(1, cvRound(pixels.rows * scale)));
    cv::Mat resized;
    cv::resize(pixels, resized, dimensions, 0, 0,
               scale < 1 ? cv::INTER_AREA : cv::INTER_CUBIC);
    return resized;
}

cv::Mat improveContrast(const cv::Mat& pixels) {
    cv::Mat lab;
    cv::cvtColor(pixels, lab, cv::COLOR_BGR2Lab);
    cv::Mat lightness;
    cv::extractChannel(lab, lightness, 0);
    cv::createCLAHE(2.0)->apply(lightness, lightness);
    cv::insertChannel(lightness, lab, 0);
    cv::Mat enhanced;
    cv::cvtColor(lab, enhanced, cv::COLOR_Lab2BGR);
    return enhanced;
}

} // namespace

ProcessedImage ImageProcessor::process(const std::filesystem::path& path) const {
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Image file is missing or unreadable: " + path.string());
    }
    const cv::Mat pixels = readPage(path);
    if (pixels.empty()) {
        throw std::runtime_error("Unsupported or damaged image: " + path.string());
    }
    return process(pixels);
}

ProcessedImage ImageProcessor::process(const cv::Mat& pixels) const {
    if (pixels.empty() || pixels.dims != 2 || pixels.type() != CV_8UC3) {
        throw std::invalid_argument("Image processing requires a non-empty 8-bit BGR image");
    }
    const auto corners = findSlideCorners(pixels);
    const auto page = corners ? rectify(pixels, *corners) : deskewText(pixels);
    return {improveContrast(resizeForOcr(page)), corners.has_value(), page};
}

} // namespace lecture2pdf
