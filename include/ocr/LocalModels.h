#pragma once

#include <chrono>
#include <opencv2/core.hpp>
#include <string>

namespace lecture2pdf {

// One child per serial OCR engine. The same worker can process multiple slides.
// A failed or timed-out worker never invalidates the baseline OCR result.
class LocalModels {
  public:
    LocalModels();
    ~LocalModels();
    LocalModels(const LocalModels&) = delete;
    LocalModels& operator=(const LocalModels&) = delete;
    void startPage();
    std::string read(char mode, const cv::Mat& crop, const std::string& context);
    bool enabled() const;
    bool useDetector() const { return detector_ && enabled(); }
    int mathReplies() const {
        return math_;
    }

  private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point deadline_{}, retryAfter_{};
    std::string home_;
    bool detector_ = false;
    int seconds_ = 60;
    int channel_ = -1, pid_ = -1, math_ = 0, lines_ = 0;
    bool openWorker();
    void stop();
    bool transfer(void*, size_t, bool writing);
};
} // namespace lecture2pdf
