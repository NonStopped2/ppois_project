#include "TelegramBot.h"

#include <cstdlib>
#include <exception>
#include <iostream>

int main() {
    const char* token = std::getenv("TELEGRAM_BOT_TOKEN");
    if (token == nullptr || *token == '\0') {
        std::cerr << "Задайте TELEGRAM_BOT_TOKEN перед запуском.\n";
        return 1;
    }

    try {
        TelegramBot bot(token);
        bot.start();
    } catch (const std::exception&) {
        std::cerr << "Бот остановился. Проверьте токен, сеть и языки rus+eng в Tesseract.\n";
        return 1;
    }
}
