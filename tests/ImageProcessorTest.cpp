#include "processing/ImageProcessor.h"
#include "storage/FileStorage.h"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <array>
#include <fstream>
#include <stdexcept>

using namespace lecture2pdf;

TEST(ImageProcessor, LoadsImageByContentAndUpscalesKeepingProportions) {
    FileStorage storage;
    const auto path = storage.newPath(".jpg");
    std::ofstream(path, std::ios::binary) << "P6\n3 2\n255\nabcdefghijklmnopqr";

    const auto image = ImageProcessor{}.process(path);

    EXPECT_EQ(image.pixels.size(), cv::Size(6, 4));
    EXPECT_EQ(image.pixels.type(), CV_8UC3);
}

TEST(ImageProcessor, RejectsMissingAndUnsupportedInput) {
    FileStorage storage;
    EXPECT_THROW(ImageProcessor{}.process(storage.newPath(".jpg")), std::runtime_error);
    const auto path = storage.newPath(".jpg");
    std::ofstream(path) << "not an image";
    EXPECT_THROW(ImageProcessor{}.process(path), std::runtime_error);
    EXPECT_THROW(ImageProcessor{}.process(cv::Mat{}), std::invalid_argument);
    EXPECT_THROW(ImageProcessor{}.process(cv::Mat(10, 10, CV_8UC1)), std::invalid_argument);
}

TEST(ImageProcessor, BoundsOversizedInputsAndPreservesColor) {
    const cv::Mat original(1500, 3000, CV_8UC3, cv::Scalar(30, 80, 190));

    const auto image = ImageProcessor{}.process(original);
    EXPECT_EQ(image.pixels.size(), cv::Size(2400, 1200));
    const auto center = image.pixels.at<cv::Vec3b>(600, 1200);
    EXPECT_GT(center[2] - center[0], 100);
    EXPECT_EQ(original.at<cv::Vec3b>(750, 1500), cv::Vec3b(30, 80, 190));
}

TEST(ImageProcessor, ExpandsLocalLuminanceContrast) {
    cv::Mat original(800, 1400, CV_8UC3, cv::Scalar::all(150));
    original(cv::Rect(680, 380, 40, 40)).setTo(cv::Scalar::all(125));

    const auto image = ImageProcessor{}.process(original);

    const auto light = image.pixels.at<cv::Vec3b>(400, 730)[0];
    const auto dark = image.pixels.at<cv::Vec3b>(400, 700)[0];
    EXPECT_GT(light - dark, 25);
}

TEST(ImageProcessor, StraightensACompleteSlideAndKeepsItsContent) {
    cv::Mat photo(900, 1400, CV_8UC3, cv::Scalar::all(40));
    const std::array<cv::Point, 4> sheet{{{120, 110}, {1260, 200}, {1170, 770}, {245, 795}}};
    cv::fillConvexPoly(photo, sheet.data(), sheet.size(), cv::Scalar::all(220));
    cv::line(photo, {370, 391}, {1020, 407}, cv::Scalar(40, 60, 170), 14);

    const auto image = ImageProcessor{}.process(photo);

    ASSERT_TRUE(image.perspectiveCorrected);
    EXPECT_EQ(image.pixels.cols, 1400);
    EXPECT_NEAR(image.pixels.rows, 850, 35);
    EXPECT_GT(image.pixels.at<cv::Vec3b>(30, 30)[0], 150);
    cv::Mat coloredInk;
    cv::inRange(image.pixels, cv::Scalar(0, 0, 120), cv::Scalar(115, 120, 255), coloredInk);
    EXPECT_GT(cv::countNonZero(coloredInk), 1000);
}

TEST(ImageProcessor, KeepsUncertainAndClippedImagesAtTheirOriginalGeometry) {
    cv::Mat photo(800, 1400, CV_8UC3, cv::Scalar::all(55));
    cv::rectangle(photo, {350, 240}, {800, 580}, cv::Scalar::all(235), cv::FILLED);
    const auto smallRectangle = ImageProcessor{}.process(photo);
    EXPECT_FALSE(smallRectangle.perspectiveCorrected);
    EXPECT_EQ(smallRectangle.pixels.size(), photo.size());

    cv::rectangle(photo, {0, 80}, {1270, 710}, cv::Scalar::all(235), cv::FILLED);
    const auto clippedSlide = ImageProcessor{}.process(photo);
    EXPECT_FALSE(clippedSlide.perspectiveCorrected);
    EXPECT_EQ(clippedSlide.pixels.size(), photo.size());
}

TEST(ImageProcessor, DoesNotCropALargeDrawingOnTheSlide) {
    cv::Mat page(800, 1400, CV_8UC3, cv::Scalar::all(235));
    cv::rectangle(page, {120, 110}, {1260, 710}, cv::Scalar::all(20), 3);

    const auto image = ImageProcessor{}.process(page);

    EXPECT_FALSE(image.perspectiveCorrected);
    EXPECT_EQ(image.pixels.size(), page.size());
}

TEST(ImageProcessor, KeepsTextOutsideFilledPanels) {
    for (const int shade : {35, 215}) {
        SCOPED_TRACE(shade);
        cv::Mat page(1000, 1800, CV_8UC3, cv::Scalar::all(255));
        cv::rectangle(page, {125, 145}, {1675, 850}, cv::Scalar::all(shade), cv::FILLED);
        cv::putText(page, "LECTURE TITLE", {130, 95}, cv::FONT_HERSHEY_SIMPLEX, 1.5, {}, 3);
        cv::putText(page, "Conclusion and references", {120, 945},
                    cv::FONT_HERSHEY_SIMPLEX, 1.5, {}, 3);

        // An empty panel is already rejected by the density filter.
        cv::putText(page, "Example slide content", {330, 440}, cv::FONT_HERSHEY_SIMPLEX,
                    2.0, cv::Scalar::all(shade < 128 ? 255 : 0), 5);
        const auto image = ImageProcessor{}.process(page);

        EXPECT_FALSE(image.perspectiveCorrected);
        EXPECT_EQ(image.pixels.size(), page.size());
    }
}

TEST(ImageProcessor, FindsSmallSlideAmongClassroomEdges) {
    cv::Mat photo(900, 1400, CV_8UC3, cv::Scalar::all(50));
    cv::line(photo, {0, 100}, {1399, 190}, cv::Scalar::all(175), 4);
    cv::line(photo, {0, 720}, {1399, 760}, cv::Scalar::all(120), 6);
    const std::array<cv::Point, 4> slide{{{450, 280}, {1005, 335}, {940, 625}, {510, 645}}};
    cv::fillConvexPoly(photo, slide.data(), slide.size(), cv::Scalar::all(222));
    for (int i = 0; i < 4; ++i)
        cv::putText(photo, "Lecture Slide 123", {550, 395+45*i}, cv::FONT_HERSHEY_SIMPLEX,
                    0.8, cv::Scalar::all(30), 2);
    const auto fixed = ImageProcessor{}.process(photo);
    EXPECT_TRUE(fixed.perspectiveCorrected);
    EXPECT_LT(fixed.fullSize.cols, photo.cols / 2);
}

TEST(ImageProcessor, KeepsDarkTitleAboveBrightSlideBody) {
    cv::Mat photo(900, 1400, CV_8UC3, cv::Scalar::all(55));
    cv::rectangle(photo, {370, 220, 650, 80}, cv::Scalar(180, 80, 40), cv::FILLED);
    cv::rectangle(photo, {370, 300, 650, 400}, cv::Scalar::all(224), cv::FILLED);
    cv::putText(photo, "TITLE", {410, 275}, cv::FONT_HERSHEY_SIMPLEX, 1.5, cv::Scalar::all(255), 3);
    cv::putText(photo, "Content", {425, 400}, cv::FONT_HERSHEY_SIMPLEX, 1.1, cv::Scalar::all(25), 3);
    const auto fixed = ImageProcessor{}.process(photo);
    ASSERT_TRUE(fixed.perspectiveCorrected);
    ASSERT_NEAR(fixed.fullSize.rows, 480, 12);
    EXPECT_LT(fixed.fullSize.at<cv::Vec3b>(25, 15)[2], 80);
}

TEST(ImageProcessor, RecoversMutedHeaderNearPhotoEdgeOnlyWithColourEvidence) {
    cv::Mat photo(1000, 750, CV_8UC3, cv::Scalar::all(35));
    cv::rectangle(photo, {86, 330}, {749, 830}, cv::Scalar::all(227), cv::FILLED);
    EXPECT_FALSE(ImageProcessor{}.process(photo).perspectiveCorrected);
    cv::rectangle(photo, {86, 217}, {749, 329}, cv::Scalar(110, 82, 83), cv::FILLED);
    cv::putText(photo, "Lecture", {110, 275}, cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar::all(245), 2);
    auto slide = ImageProcessor{}.process(photo);
    ASSERT_TRUE(slide.perspectiveCorrected);
    EXPECT_NEAR(slide.fullSize.rows, 613, 12);
    EXPECT_LT(slide.fullSize.at<cv::Vec3b>(20, 50)[1], 120);
    EXPECT_GT(slide.fullSize.at<cv::Vec3b>(200, 50)[1], 200);
}
