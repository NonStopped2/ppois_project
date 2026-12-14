#include "processing/ImageProcessor.h"
#include "storage/FileStorage.h"

#include <gtest/gtest.h>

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
