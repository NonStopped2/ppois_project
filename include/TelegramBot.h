#pragma once

#include <string>

namespace TgBot {
class HttpClient;
}

class TelegramBot {
public:
    explicit TelegramBot(const std::string& token);
    void start();
    void start(const TgBot::HttpClient& client);

private:
    std::string token_;
};
