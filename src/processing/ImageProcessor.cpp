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

bool isPlausibleSlide(const std::vector<cv::Point>& corners, cv::Size imageSize) {
    const int shortEdge = std::min(imageSize.width, imageSize.height);
    const int margin = borderMargin(imageSize);
    for (std::size_t index = 0; index < corners.size(); ++index) {
        const auto corner = corners[index];
        if (corner.x < margin || corner.y < margin || corner.x >= imageSize.width - margin ||
            corner.y >= imageSize.height - margin) {
            return false;
        }
        const cv::Point2d previous = corners[(index + 3) % 4] - corner;
        const cv::Point2d next = corners[(index + 1) % 4] - corner;
        const double sideLength = cv::norm(next);
        if (sideLength < shortEdge * 0.25 ||
            std::abs(previous.dot(next)) > 0.65 * cv::norm(previous) * sideLength) {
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
    cv::Mat edges;
    cv::Canny(gray, edges, 40, 120);
    cv::morphologyEx(edges, edges, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, {5, 5}));

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point> best;
    const double imageArea = static_cast<double>(size.area());
    double bestArea = 0.40 * imageArea;
    for (const auto& contour : contours) {
        const double outlineArea = cv::contourArea(contour);
        if (outlineArea < bestArea * 0.9) {
            continue;
        }
        std::vector<cv::Point> polygon;
        cv::approxPolyDP(contour, polygon, 0.02 * cv::arcLength(contour, true), true);
        if (polygon.size() != 4 || !cv::isContourConvex(polygon)) {
            continue;
        }
        const double signedArea = cv::contourArea(polygon, true);
        const double area = std::abs(signedArea);
        if (area <= bestArea || area > 0.94 * imageArea ||
            std::abs(outlineArea - area) > 0.10 * area || !isPlausibleSlide(polygon, size) ||
            !separatesSlideFromBackground(gray, polygon)) {
            continue;
        }

        best = polygon;
        bestArea = area;
    }
    if (best.empty()) {
        return std::nullopt;
    }

    // A filled panel can look like a slide. Ignore its border and a few stray
    // edges, but keep the full frame if cropping could discard a title or footer.
    cv::fillConvexPoly(edges, best, cv::Scalar(0));
    cv::polylines(edges, best, true, cv::Scalar(0), borderMargin(size));
    const int edgeBudget = std::max(size.width, size.height) / 5;
    if (cv::countNonZero(edges) > edgeBudget) {
        return std::nullopt;
    }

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
    const int width = cvRound(std::max(cv::norm(source[1] - source[0]), cv::norm(source[2] - source[3])));
    const int height = cvRound(std::max(cv::norm(source[3] - source[0]), cv::norm(source[2] - source[1])));
    const auto right = static_cast<float>(width - 1);
    const auto bottom = static_cast<float>(height - 1);
    const Corners destination{{{0, 0}, {right, 0}, {right, bottom}, {0, bottom}}};
    cv::Mat corrected;
    cv::warpPerspective(pixels, corrected, cv::getPerspectiveTransform(source.data(), destination.data()),
                        {width, height});
    return corrected;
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
    const auto page = corners ? rectify(pixels, *corners) : pixels;
    return {improveContrast(resizeForOcr(page)), corners.has_value(), page};
}

} // namespace lecture2pdf
