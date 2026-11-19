#include "TelegramBot.h"
#include "document/DocumentService.h"
#include "pdf/TesseractPdfBackend.h"
#include "storage/FileStorage.h"

#include <allheaders.h>
#include <tesseract/baseapi.h>
#include <tgbot/tgbot.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {
struct PixDeleter {
    void operator()(PIX* image) const { pixDestroy(&image); }
};

struct LectureSession {
    explicit LectureSession(lecture2pdf::IPdfBackend& backend) : document(backend, "Лекция") {}

    lecture2pdf::DocumentService document;
    std::filesystem::path pendingPdf;
};

using SessionKey = std::pair<std::int64_t, std::int64_t>;

SessionKey sessionKey(const TgBot::Message& message) {
    return {message.chat->id, message.from->id};
}

template <typename Handler>
auto forSender(const TgBot::Api& api, Handler handler) {
    return [&api, handler = std::move(handler)](TgBot::Message::Ptr message) {
        if (!message || !message->chat || !message->from || message->senderChat) {
            return;
        }
        try {
            handler(*message);
        } catch (const std::exception&) {
            std::cerr << "Не удалось обработать сообщение Telegram.\n";
            try {
                api.sendMessage(message->chat->id, "Произошла ошибка. Попробуйте ещё раз.");
            } catch (const std::exception&) {
                std::cerr << "Не удалось отправить ответ в Telegram.\n";
            }
        }
    };
}

void importPhoto(const TgBot::Api& api, const TgBot::PhotoSize& photo,
                 lecture2pdf::DocumentService& document) {
    const auto remote = api.getFile(photo.fileId);
    if (!remote || !remote->filePath || remote->filePath->empty()) {
        throw std::runtime_error("Telegram did not return a photo path");
    }
    const auto bytes = api.downloadFile(*remote->filePath);
    l_int32 format = IFF_UNKNOWN;
    l_int32 width = 0;
    l_int32 height = 0;
    if (bytes.empty() || pixReadHeaderMem(reinterpret_cast<const l_uint8*>(bytes.data()),
            bytes.size(), &format, &width, &height, nullptr, nullptr, nullptr) != 0) {
        throw std::runtime_error("Telegram did not return a readable image");
    }
    lecture2pdf::FileStorage download;
    const auto path = download.newPath(".jpg");
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
    document.addPage(path);
}
} // namespace

TelegramBot::TelegramBot(const std::string& token) : token_(token) {}

void TelegramBot::start() {
    tesseract::TessBaseAPI engine;
    if (engine.Init(nullptr, "rus+eng") != 0) {
        throw std::runtime_error("Cannot initialize rus+eng Tesseract data");
    }
    lecture2pdf::TesseractPdfBackend backend(engine,
        [](const lecture2pdf::Slide& slide, tesseract::TessBaseAPI& api) {
            std::unique_ptr<PIX, PixDeleter> image(pixRead(slide.imagePath().string().c_str()));
            if (!image) {
                throw std::runtime_error("Cannot decode slide");
            }
            api.SetImage(image.get());
            if (api.Recognize(nullptr) != 0) {
                throw std::runtime_error("OCR failed");
            }
        });
    std::map<SessionKey, LectureSession> sessions;
    TgBot::Bot bot(token_);
    const auto& api = bot.getApi();
    auto& events = bot.getEvents();

    events.onCommand("start", forSender(api, [&](const TgBot::Message& message) {
        api.sendMessage(message.chat->id,
            "Создайте лекцию командой /new, пришлите фотографии и нажмите /generate. "
            "Для отмены используйте /cancel.");
    }));

    events.onCommand("r", forSender(api, [&](const TgBot::Message& message) {
        api.sendMessage(message.chat->id, "Привет!");
    }));

    events.onCommand("poka", forSender(api, [&](const TgBot::Message& message) {
        api.sendMessage(message.chat->id, "Пока!");
    }));

    events.onCommand("new", forSender(api, [&](const TgBot::Message& message) {
        const bool created = sessions.try_emplace(sessionKey(message), backend).second;
        api.sendMessage(message.chat->id, created ? "Лекция создана. Пришлите фото слайдов."
            : "У вас уже есть лекция. Используйте /generate или /cancel.");
    }));

    events.onAnyMessage(forSender(api, [&](const TgBot::Message& message) {
        if (!message.photo || message.photo->empty() || !message.photo->back()) {
            return;
        }
        const auto session = sessions.find(sessionKey(message));
        if (session == sessions.end()) {
            api.sendMessage(message.chat->id, "Сначала создайте лекцию командой /new.");
            return;
        }
        auto& lecture = session->second;
        importPhoto(api, *message.photo->back(), lecture.document);
        lecture.pendingPdf.clear();
        api.sendMessage(message.chat->id, "Фото добавлено. Страниц: " +
            std::to_string(lecture.document.snapshot().pageCount()));
    }));

    events.onCommand("generate", forSender(api, [&](const TgBot::Message& message) {
        const auto session = sessions.find(sessionKey(message));
        if (session == sessions.end() || session->second.document.snapshot().pageCount() == 0) {
            api.sendMessage(message.chat->id, "Создайте лекцию через /new и добавьте хотя бы одно фото.");
            return;
        }
        auto& lecture = session->second;
        if (lecture.pendingPdf.empty()) {
            try {
                lecture.pendingPdf = lecture.document.generatePdf();
            } catch (const std::exception&) {
                api.sendMessage(message.chat->id,
                    "Не удалось создать PDF. Повторите /generate или начните заново через /cancel.");
                return;
            }
        }
        api.sendDocument(message.chat->id,
            TgBot::InputFile::fromFile(lecture.pendingPdf.string(), "application/pdf"));
        sessions.erase(session);
    }));

    events.onCommand("cancel", forSender(api, [&](const TgBot::Message& message) {
        const auto session = sessions.find(sessionKey(message));
        if (session == sessions.end()) {
            api.sendMessage(message.chat->id, "Нет активной лекции.");
            return;
        }
        session->second.document.close();
        sessions.erase(session);
        api.sendMessage(message.chat->id, "Лекция отменена, временные файлы удалены.");
    }));

    std::cout << "Бот запущен.\n";
    TgBot::TgLongPoll longPoll(bot);
    longPoll.startLoop();
}
