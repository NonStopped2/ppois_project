#include "ocr/LocalModels.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <opencv2/imgcodecs.hpp>

#if defined(__unix__) || defined(__APPLE__)
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace lecture2pdf {
using namespace std::chrono_literals;

LocalModels::LocalModels() {
    const char* mfd = std::getenv("LECTURE2PDF_MFD");
    detector_ = mfd && std::strcmp(mfd, "1") == 0;
    const char* dir = std::getenv("LECTURE2PDF_OCR_HOME");
    if (dir && *dir == '/')
        home_ = dir;
    if (const char* setting = std::getenv("LECTURE2PDF_OCR_SECONDS")) {
        int value = 0;
        const char* end = setting + std::strlen(setting);
        auto parsed = std::from_chars(setting, end, value);
        if (parsed.ec == std::errc{} && parsed.ptr == end && value >= 25 && value <= 120)
            seconds_ = value;
    }
}
LocalModels::~LocalModels() {
    stop();
}
void LocalModels::startPage() {
    deadline_ = Clock::now() + std::chrono::seconds(seconds_);
    math_ = lines_ = 0;
}
bool LocalModels::enabled() const {
    return !home_.empty() && Clock::now() >= retryAfter_ && Clock::now() < deadline_;
}
#if defined(__unix__) || defined(__APPLE__)
bool LocalModels::openWorker() {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
        return false;
    auto python = home_ + "/venv/bin/python", script = home_ + "/ocr_worker.py";
    char flags[] = "-IBu", omp[] = "OMP_NUM_THREADS=1", blas[] = "OPENBLAS_NUM_THREADS=1",
         parallel[] = "TOKENIZERS_PARALLELISM=false", utf[] = "LANG=C.UTF-8";
    char* argv[] = {python.data(), flags, script.data(), nullptr};
    // In particular, do not pass the Telegram credentials to the model process.
    auto budget = "LECTURE2PDF_OCR_SECONDS=" + std::to_string(seconds_);
    char* env[] = {omp, blas, parallel, utf, budget.data(), nullptr};
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) {
        close(fds[0]);
        close(fds[1]);
        return false;
    }
    pid_t pid;
    bool ok = fds[0] > 2 && fds[1] > 2 && fcntl(fds[0], F_SETFL, O_NONBLOCK) == 0 &&
              fcntl(fds[0], F_SETFD, FD_CLOEXEC) == 0 &&
              posix_spawn_file_actions_adddup2(&actions, fds[1], STDIN_FILENO) == 0 &&
              posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO) == 0 &&
              posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0) == 0 &&
              posix_spawn_file_actions_addclose(&actions, fds[1]) == 0;
#if defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 34)
    ok = ok && posix_spawn_file_actions_addclosefrom_np(&actions, 3) == 0;
#endif
#endif
    ok = ok && posix_spawn(&pid, python.c_str(), &actions, nullptr, argv, env) == 0;
    posix_spawn_file_actions_destroy(&actions);
    close(fds[1]);
    if (!ok) {
        close(fds[0]);
        return false;
    }
    channel_ = fds[0];
    pid_ = pid;
    return true;
}
void LocalModels::stop() {
    if (channel_ >= 0) {
        close(channel_);
        channel_ = -1;
    }
    if (pid_ > 0) {
        kill(pid_, SIGKILL);
        while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
        }
        pid_ = -1;
    }
}
bool LocalModels::transfer(void* bytes, size_t left, bool writing) {
    auto* p = static_cast<unsigned char*>(bytes);
    while (left) {
        auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline_ - Clock::now()).count();
        if (remaining <= 0)
            return false;
        pollfd event{channel_, static_cast<short>(writing ? POLLOUT : POLLIN), 0};
        const auto ready = poll(&event, 1, static_cast<int>(remaining));
        if (ready < 0 && errno == EINTR)
            continue;
        if (ready <= 0)
            return false;
        auto n = writing ? send(channel_, p, left, MSG_NOSIGNAL) : recv(channel_, p, left, 0);
        if (n < 0 && (errno == EINTR || errno == EAGAIN))
            continue;
        if (n <= 0)
            return false;
        p += n;
        left -= n;
    }
    return true;
}
std::string LocalModels::read(char mode, const cv::Mat& crop, const std::string& context) {
    const bool render = mode == 'R';
    if (!enabled() || (!render && crop.empty()) || crop.total() > 1200000 || context.size() > 4096 ||
        context.find_first_of("\r\n") != std::string::npos || ((mode == 'T' || mode == 'H') && ++lines_ > 12))
        return {};
    std::vector<unsigned char> png;
    if ((!render && !cv::imencode(".png", crop, png)) || png.size() + context.size() + 1 > 2097152)
        return {};
    std::string meta = context + "\n";
    uint32_t len = htonl(static_cast<uint32_t>(meta.size() + png.size()));
    if ((channel_ >= 0 || openWorker()) && transfer(&mode, 1, true) && transfer(&len, 4, true) &&
        transfer(meta.data(), meta.size(), true) && transfer(png.data(), png.size(), true) &&
        transfer(&len, 4, false) && ntohl(len) <= (render ? 524288u : 1024u)) {
        std::string result(ntohl(len), ' ');
        if (transfer(result.data(), result.size(), false)) {
            if (mode == 'M' || mode == 'F')
                ++math_;
            return result;
        }
    }
    stop();
    // A page timeout is local to this slide. Only back off on worker failure.
    if (Clock::now() + 1ms < deadline_)
        retryAfter_ = Clock::now() + 30s;
    return {};
}
#else
void LocalModels::stop() {}
std::string LocalModels::read(char, const cv::Mat&, const std::string&) {
    return {};
}
#endif
} // namespace lecture2pdf
