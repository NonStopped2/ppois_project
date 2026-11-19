#pragma once

#include <string>

class TelegramBot {
public:
    explicit TelegramBot(const std::string& token);
    void start();

private:
    std::string token_;
};
