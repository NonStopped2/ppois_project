#include "TelegramBot.h"
#include "document/DocumentService.h"
#include "ocr/TesseractOcrEngine.h"
#include "pdf/TesseractPdfBackend.h"
#include "pdf/TextPdfBackend.h"
#include "storage/FileStorage.h"

#include <allheaders.h>
#include <opencv2/imgcodecs.hpp>
#include <tgbot/CurlHttpClient.h>
#include <tgbot/TgException.h>
#include <tgbot/tgbot.h>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <variant>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
volatile std::sig_atomic_t stopRequested = 0;

void requestStop(int) {
    stopRequested = 1;
}

bool addressedToBot(const TgBot::Message& message, std::string_view username) {
    if (!message.text || !message.text->starts_with('/')) {
        return true;
    }
    const std::string_view text = *message.text;
    const auto command = text.substr(0, text.find_first_of(" \t\r\n"));
    const auto at = command.find('@');
    if (at == std::string_view::npos) {
        return true;
    }
    const auto recipient = command.substr(at + 1);
    return std::equal(recipient.begin(), recipient.end(), username.begin(), username.end(),
                      [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); });
}

void pollUpdates(TgBot::Bot& bot) {
    using namespace std::chrono_literals;
    std::int32_t offset = 0;
    std::string username;
    int backoff = 1;
    while (!stopRequested) {
        std::vector<TgBot::Update::Ptr> updates;
        int retryAfter = 0;
        try {
            if (username.empty()) {
                const auto me = bot.getApi().getMe();
                if (!me || !me->username || me->username->empty()) {
                    throw std::runtime_error("Telegram did not return the bot username");
                }
                username = *me->username;
            }
            updates = bot.getApi().getUpdates(offset, 100, 10, {"message", "callback_query"});
            backoff = 1;
        } catch (const TgBot::TgException& error) {
            const auto code = static_cast<int>(error.errorCode);
            if (code >= 400 && code < 500 && code != 429 && code != 408) {
                std::cerr << "Telegram отклонил запрос обновлений (" << code << ").\n";
                throw;
            }
            if (error.parameters) {
                retryAfter = error.parameters->retryAfter.value_or(0);
            }
            retryAfter = std::max(retryAfter, backoff);
        } catch (const std::runtime_error&) {
            retryAfter = backoff;
        }
        if (retryAfter > 0) {
            std::cerr << "Сбой получения обновлений. Повтор через " << retryAfter << " с.\n";
            backoff = std::min(backoff * 2, 30);
            for (int second = 0; second < retryAfter && !stopRequested; ++second) {
                std::this_thread::sleep_for(1s);
            }
            continue;
        }
        // A failed poll must never replay the previously dispatched batch.
        for (const auto& update : updates) {
            if (stopRequested) {
                return;
            }
            if (!update || update->updateId < offset) {
                continue;
            }
            if (update->callbackQuery || (update->message && addressedToBot(*update->message, username))) {
                bot.getEventHandler().handleUpdate(update);
            }
            offset = update->updateId + 1;
        }
    }
}

struct LectureSession {
    explicit LectureSession(lecture2pdf::IPdfBackend& backend) : document(backend, "Лекция") {}

    lecture2pdf::DocumentService document;
    std::filesystem::path pendingPdf;
    std::string filename;
    std::int32_t menuId = 0;

    std::string status() const {
        return "Страниц: " + std::to_string(document.pageCount());
    }

    void invalidatePdf() {
        menuId = 0;
        if (!pendingPdf.empty()) {
            std::error_code ignored;
            std::filesystem::remove(pendingPdf, ignored);
            pendingPdf.clear();
        }
    }
};

using SessionKey = std::pair<std::int64_t, std::int64_t>;
using Sessions = std::map<SessionKey, LectureSession>;

struct PdfOption {
    const char* data;
    const char* title;
    const char* filename;
    lecture2pdf::IPdfBackend* backend;
};

void deliver(const TgBot::Api& api, Sessions& sessions, Sessions::iterator session) {
    auto& lecture = session->second;
    const auto chat = session->first.first;
    try {
        auto file = TgBot::InputFile::fromFile(lecture.pendingPdf.string(), "application/pdf");
        file->fileName = lecture.filename;
        api.sendDocument(chat, file);
    } catch (const std::exception&) {
        api.sendMessage(chat, "Не удалось отправить PDF. Лекция сохранена. Повторите /generate.");
        return;
    }
    sessions.erase(session);
}

void chooseMode(const TgBot::Api& api, Sessions& sessions, const std::vector<PdfOption>& modes,
                const TgBot::CallbackQuery& query) {
    const auto* message = query.message
        ? std::get_if<TgBot::Message::Ptr>(&query.message->value) : nullptr;
    if (!message || !*message || !(*message)->chat || !query.from || !query.data) {
        api.answerCallbackQuery(query.id, "Меню недоступно. Повторите /generate.");
        return;
    }
    const auto chat = (*message)->chat->id;
    const auto session = sessions.find({chat, query.from->id});
    const auto option = std::find_if(modes.begin(), modes.end(), [&](const PdfOption& item) {
        return *query.data == item.data;
    });
    if (session == sessions.end() || !session->second.menuId ||
        session->second.menuId != (*message)->messageId || option == modes.end()) {
        api.answerCallbackQuery(query.id, "Это чужое или устаревшее меню. Используйте /generate.");
        return;
    }

    auto& lecture = session->second;
    lecture.menuId = 0;
    try {
        api.answerCallbackQuery(query.id, "Собираю PDF…");
        api.editMessageText(std::string("Выбран режим «") + option->title + "».", chat,
                            (*message)->messageId);
    } catch (const std::exception&) {
        // A delayed callback can expire while another lecture is being rendered.
        std::cerr << "Не удалось обновить меню Telegram.\n";
    }

    try {
        lecture.filename = option->filename;
        lecture.pendingPdf = lecture.document.generatePdf(*option->backend);
    } catch (const lecture2pdf::NoRecognizedText&) {
        api.sendMessage(chat, "Текст не распознан. Повторите /generate и выберите «Оригинал» "
                              "или пришлите более чёткий снимок.");
        return;
    } catch (const std::exception&) {
        api.sendMessage(chat, "Не удалось создать PDF. Повторите /generate или начните заново через /cancel.");
        return;
    }
    deliver(api, sessions, session);
}

SessionKey sessionKey(const TgBot::Message& message) {
    return {message.chat->id, message.from->id};
}

bool readPage(std::istream& input, std::size_t count, std::size_t& number) {
    std::string argument;
    if (!(input >> argument)) {
        return false;
    }
    const auto end = argument.data() + argument.size();
    const auto result = std::from_chars(argument.data(), end, number);
    return result.ec == std::errc{} && result.ptr == end && number > 0 && number <= count;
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
                api.sendMessage(message->chat->id, "Произошла ошибка. Проверьте лекцию через /status.");
            } catch (const std::exception&) {
                std::cerr << "Не удалось отправить ответ в Telegram.\n";
            }
        }
    };
}

const TgBot::PhotoSize* largestPhoto(const TgBot::Message& message) {
    const TgBot::PhotoSize* best = nullptr;
    std::int64_t largestArea = 0;
    if (message.photo) {
        for (const auto& photo : *message.photo) {
            if (!photo || photo->fileId.empty() || photo->width <= 0 || photo->height <= 0) {
                continue;
            }
            const auto area = static_cast<std::int64_t>(photo->width) * photo->height;
            if (area > largestArea) {
                best = photo.get();
                largestArea = area;
            }
        }
    }
    return best;
}

struct ImageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

constexpr std::int64_t maxImageBytes = 20 * 1024 * 1024;
constexpr std::int64_t maxPixels = 24'000'000;

void importPhoto(const TgBot::Api& api, const std::string& fileId,
                 lecture2pdf::DocumentService& document) {
    const auto remote = api.getFile(fileId);
    if (!remote || !remote->filePath || remote->filePath->empty()) {
        throw std::runtime_error("Telegram did not return a photo path");
    }
    if (remote->fileSize.value_or(0) > maxImageBytes) {
        throw ImageError("Размер файла превышает 20 МБ. Отправьте слайд как фото.");
    }
    const auto bytes = api.downloadFile(*remote->filePath);
    l_int32 format = IFF_UNKNOWN;
    l_int32 width = 0;
    l_int32 height = 0;
    if (bytes.empty() || bytes.size() > maxImageBytes ||
        pixReadHeaderMem(reinterpret_cast<const l_uint8*>(bytes.data()), bytes.size(),
                         &format, &width, &height, nullptr, nullptr, nullptr) != 0 ||
        (format != IFF_JFIF_JPEG && format != IFF_PNG) || width <= 0 || height <= 0) {
        throw ImageError("Не удалось прочитать изображение. Пришлите JPEG или PNG.");
    }
    if (static_cast<std::int64_t>(width) * height > maxPixels) {
        throw ImageError("Снимок больше 24 Мп. Уменьшите его или отправьте как фото.");
    }
    lecture2pdf::FileStorage download;
    const auto path = download.newPath(format == IFF_PNG ? ".png" : ".jpg");
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
    // A valid header alone does not guarantee that the OCR decoder can read the page.
    if (cv::imread(path.string(), cv::IMREAD_COLOR).empty()) {
        throw ImageError("Файл повреждён. Пришлите изображение заново.");
    }
    document.addPage(path);
}
} // namespace

TelegramBot::TelegramBot(const std::string& token) : token_(token) {}

void TelegramBot::start() {
    TgBot::CurlHttpClient client;
    std::signal(SIGINT, requestStop);
    std::signal(SIGTERM, requestStop);
    start(client);
}

void TelegramBot::start(const TgBot::HttpClient& client) {
    lecture2pdf::TesseractOcrEngine engine;
    lecture2pdf::TesseractPdfBackend backend(engine);
    using TextPdf = lecture2pdf::TextPdfBackend;
    TextPdf plain(engine, TextPdf::Layout::Plain);
    TextPdf notes(engine, TextPdf::Layout::Notes);
    const std::vector<PdfOption> modes{
        {"pdf:original", "Оригинал", "Lecture.pdf", &backend},
        {"pdf:text", "Только текст", "Lecture-text.pdf", &plain},
        {"pdf:notes", "Конспект", "Lecture-notes.pdf", &notes}
    };
    Sessions sessions;
    TgBot::Bot bot(token_, client);
    const auto& api = bot.getApi();
    auto& events = bot.getEvents();

    const auto help = forSender(api, [&](const TgBot::Message& message) {
        api.sendMessage(message.chat->id,
            "Начните с /new и пришлите слайды как фото или файлы JPEG/PNG.\n"
            "/status — количество страниц\n"
            "/remove 2 — удалить вторую страницу\n"
            "/move 3 1 — поставить третью страницу первой\n"
            "/generate — выбрать формат PDF и получить файл\n"
            "/cancel — отменить лекцию");
    });
    events.onCommand("start", help);
    events.onCommand("help", help);
    events.onUnknownCommand(forSender(api, [&](const TgBot::Message& message) {
        if (message.chat->type == TgBot::Chat::Type::Private) {
            api.sendMessage(message.chat->id, "Неизвестная команда. Список команд — /help.");
        }
    }));

    events.onCommand("r", forSender(api, [&](const TgBot::Message& message) {
        api.sendMessage(message.chat->id, "Привет!");
    }));

    events.onCommand("poka", forSender(api, [&](const TgBot::Message& message) {
        api.sendMessage(message.chat->id, "Пока!");
    }));

    events.onCommand("new", forSender(api, [&](const TgBot::Message& message) {
        const auto [session, created] = sessions.try_emplace(sessionKey(message), backend);
        api.sendMessage(message.chat->id, created ? "Лекция создана. Пришлите фото или файлы JPEG/PNG."
            : "Лекция уже открыта. " + session->second.status() + ". Добавьте слайды или выберите /cancel.");
    }));

    events.onCommand("status", forSender(api, [&](const TgBot::Message& message) {
        const auto session = sessions.find(sessionKey(message));
        api.sendMessage(message.chat->id, session == sessions.end()
            ? "Нет активной лекции. Начните с /new." : session->second.status());
    }));

    const auto editPages = [&](bool move) {
        return forSender(api, [&, move](const TgBot::Message& message) {
            const auto session = sessions.find(sessionKey(message));
            if (session == sessions.end()) {
                api.sendMessage(message.chat->id, "Нет активной лекции. Начните с /new.");
                return;
            }
            auto& lecture = session->second;
            const auto count = lecture.document.pageCount();
            if (count == 0) {
                api.sendMessage(message.chat->id, "В лекции пока нет страниц. Пришлите слайд.");
                return;
            }
            std::istringstream input(message.text.value_or(""));
            std::string command, extra;
            std::size_t from = 0;
            std::size_t to = 0;
            input >> command;
            if (!readPage(input, count, from) || (move && !readPage(input, count, to)) || input >> extra) {
                const std::string usage = move ? "Используйте /move <откуда> <куда>. "
                                               : "Используйте /remove <номер>. ";
                api.sendMessage(message.chat->id, usage + "Нумерация с 1. " + lecture.status());
                return;
            }
            if (move) {
                lecture.document.movePage(from - 1, to - 1);
            } else {
                lecture.document.removePage(from - 1);
            }
            lecture.invalidatePdf();
            api.sendMessage(message.chat->id, (move ? "Страница перемещена. " : "Страница удалена. ")
                + lecture.status());
        });
    };
    events.onCommand("remove", editPages(false));
    events.onCommand("move", editPages(true));

    events.onNonCommandMessage(forSender(api, [&](const TgBot::Message& message) {
        if (!message.photo && !message.document) {
            if (message.chat->type == TgBot::Chat::Type::Private) {
                api.sendMessage(message.chat->id, "Пришлите фото или файл JPEG/PNG. Справка — /help.");
            }
            return;
        }
        const auto session = sessions.find(sessionKey(message));
        if (session == sessions.end()) {
            api.sendMessage(message.chat->id, "Сначала создайте лекцию командой /new.");
            return;
        }
        const auto* photo = largestPhoto(message);
        if (!photo && (!message.document || message.document->fileId.empty())) {
            api.sendMessage(message.chat->id, "Пришлите фото или файл JPEG/PNG.");
            return;
        }
        if (!photo && message.document->fileSize.value_or(0) > maxImageBytes) {
            api.sendMessage(message.chat->id, "Файл больше 20 МБ. Отправьте слайд как фото.");
            return;
        }
        auto& lecture = session->second;
        try {
            importPhoto(api, photo ? photo->fileId : message.document->fileId, lecture.document);
        } catch (const ImageError& error) {
            api.sendMessage(message.chat->id, error.what());
            return;
        } catch (const std::exception&) {
            api.sendMessage(message.chat->id, "Фото не добавлено. Попробуйте отправить его ещё раз.");
            return;
        }
        lecture.invalidatePdf();
        api.sendMessage(message.chat->id, "Фото добавлено. " + lecture.status() + ". Собрать PDF — /generate.");
    }));

    events.onCommand("generate", forSender(api, [&](const TgBot::Message& message) {
        const auto session = sessions.find(sessionKey(message));
        if (session == sessions.end()) {
            api.sendMessage(message.chat->id, "Нет активной лекции. Начните с /new.");
            return;
        }
        auto& lecture = session->second;
        if (lecture.document.pageCount() == 0) {
            api.sendMessage(message.chat->id, "В лекции пока нет страниц. Пришлите слайд.");
            return;
        }
        if (!lecture.pendingPdf.empty()) {
            deliver(api, sessions, session);
            return;
        }

        auto keyboard = std::make_shared<TgBot::InlineKeyboardMarkup>();
        for (const auto& mode : modes) {
            auto button = std::make_shared<TgBot::InlineKeyboardButton>();
            button->text = mode.title;
            button->callbackData = mode.data;
            keyboard->inlineKeyboard.push_back({button});
        }
        const auto menu = api.sendMessage(message.chat->id,
            "Как оформить PDF?\n\n"
            "Оригинал — фотографии с поиском по тексту.\n"
            "Только текст — распознанный текст на белых страницах.\n"
            "Конспект — текст с заголовками, абзацами и списками.",
            nullptr, nullptr, keyboard);
        if (!menu || !menu->messageId) {
            throw std::runtime_error("Telegram did not return the menu message");
        }
        lecture.menuId = menu->messageId;
    }));

    events.onCallbackQuery([&](const TgBot::CallbackQuery::Ptr& query) {
        if (!query) {
            return;
        }
        try {
            chooseMode(api, sessions, modes, *query);
        } catch (const std::exception&) {
            std::cerr << "Не удалось отправить ответ на выбор режима PDF.\n";
        }
    });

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
    pollUpdates(bot);
}
