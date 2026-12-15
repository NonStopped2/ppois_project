#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace lecture2pdf {
struct Formula {
    cv::Rect box;
    std::string base;
    std::string exponent;
    bool review = false;
    std::string reason;
    std::string candidateBase, candidateExponent;
};
struct MathPage {
    std::vector<Formula> formulas;
    std::vector<Formula> definitions;
    bool hasAtlas = false;
};
MathPage findMath(const cv::Mat& gray);
} // namespace lecture2pdf
