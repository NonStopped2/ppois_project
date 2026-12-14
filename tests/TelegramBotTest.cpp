#include "TelegramBot.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tgbot/HttpClient.h>
#include <tgbot/TgException.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;
using Fields = std::span<const TgBot::HttpFormField>;

const TgBot::HttpFormField& field(Fields fields, const std::string& name) {
    for (const auto& item : fields) {
        if (item.name == name) {
            return item;
        }
    }
    throw std::logic_error("Missing field " + name);
}

Json message(int sender, Json content) {
    content["from"] = {{"id", sender}, {"is_bot", false}, {"first_name", "Test"}};
    content["chat"] = {{"id", 100}, {"type", "group"}};
    content["date"] = 1;
    return content;
}

Json command(int sender, const std::string& text) {
    return message(sender, {{"text", text}});
}

Json photo(int sender) {
    Json large = {{"file_id", "large"}, {"file_unique_id", "a"}, {"width", 1400}, {"height", 800}};
    Json small = {{"file_id", "small"}, {"file_unique_id", "b"}, {"width", 90}, {"height", 50}};
    return message(sender, {{"photo", Json::array({large, small})}});
}

Json click(int sender, int menu, const std::string& data) {
    return {{"callback_query", {
        {"id", "query-" + std::to_string(menu)}, {"data", data}, {"chat_instance", "test"},
        {"from", {{"id", sender}, {"is_bot", false}, {"first_name", "Test"}}},
        {"message", message(1000, {{"message_id", menu}, {"text", "PDF"}})}
    }}};
}

// Use the real TgBot parser, dispatcher, OCR and PDF renderer. Only HTTP is replaced.
struct TelegramApi final : TgBot::HttpClient {
    std::vector<Json> messages;
    mutable std::vector<std::string> replies;
    mutable std::vector<std::string> downloads;
    mutable std::vector<std::string> uploads;
    mutable std::vector<std::filesystem::path> paths;
    mutable int polls = 0;
    mutable int menus = 0;
    mutable int answers = 0;
    mutable std::vector<std::string> filenames;
    bool failFirst = true;

    std::string makeRequest(const std::string& url, Fields fields) const override {
        const auto method = url.substr(url.rfind('/') + 1);
        Json result;
        if (method == "getMe") {
            result = {{"id", 1000}, {"is_bot", true}, {"first_name", "Lecture"}, {"username", "LectureBot"}};
        } else if (method == "getUpdates") {
            ++polls;
            EXPECT_NE(std::get<std::string>(field(fields, "allowed_updates").value).find("callback_query"),
                      std::string::npos);
            if (polls == 2) {
                return R"({"ok":false,"error_code":502,"description":"temporary outage"})";
            }
            if (polls > 3) {
                // A permanent error must leave the polling loop.
                return R"({"ok":false,"error_code":401,"description":"invalid token"})";
            }
            result = Json::array();
            if (polls == 3) {
                EXPECT_EQ(std::get<std::string>(field(fields, "offset").value), "103");
            }
            for (std::size_t i = 0; i < messages.size(); ++i) {
                if ((i < 2) == (polls == 1)) {
                    auto item = messages[i];
                    if (item.contains("callback_query")) {
                        item["update_id"] = 101 + i;
                        result.push_back(item);
                        continue;
                    }
                    item["message_id"] = i + 1;
                    result.push_back({{"update_id", 101 + i}, {"message", item}});
                }
            }
        } else if (method == "getFile") {
            const auto& id = std::get<std::string>(field(fields, "file_id").value);
            downloads.push_back(id);
            result = {{"file_id", id}, {"file_unique_id", id}, {"file_path", id}};
        } else if (method == "large" || method == "damaged") {
            cv::Mat slide(800, 1400, CV_8UC3, cv::Scalar::all(255));
            cv::putText(slide, "Example", {120, 350}, cv::FONT_HERSHEY_SIMPLEX, 2.5,
                        cv::Scalar::all(0), 5, cv::LINE_AA);
            std::vector<unsigned char> png;
            cv::imencode(".png", slide, png);
            return {reinterpret_cast<const char*>(png.data()), method == "damaged" ? 100 : png.size()};
        } else if (method == "sendMessage") {
            replies.push_back(std::get<std::string>(field(fields, "text").value));
            int id = 99;
            if (replies.back().starts_with("Как оформить")) {
                id = 200 + menus++;
                const auto keyboard = Json::parse(std::get<std::string>(
                    field(fields, "reply_markup").value)).at("inline_keyboard");
                EXPECT_EQ(keyboard.size(), 3u);
                EXPECT_EQ(keyboard.at(0).at(0).at("callback_data"), "pdf:original");
                EXPECT_EQ(keyboard.at(1).at(0).at("callback_data"), "pdf:text");
                EXPECT_EQ(keyboard.at(2).at(0).at("callback_data"), "pdf:notes");
            }
            result = message(1, {{"message_id", id}});
        } else if (method == "answerCallbackQuery") {
            ++answers;
            result = true;
        } else if (method == "editMessageText") {
            result = message(1000, {{"message_id", 200}});
        } else if (method == "sendDocument") {
            const auto& file = std::get<TgBot::HttpFile>(field(fields, "document").value);
            filenames.push_back(file.fileName);
            paths.emplace_back(file.filePath.value());
            std::ifstream input(paths.back(), std::ios::binary);
            uploads.emplace_back(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
            if (failFirst && uploads.size() == 1) {
                return R"({"ok":false,"error_code":503,"description":"retry upload"})";
            }
            result = message(1, {{"message_id", 100}});
        } else {
            throw std::logic_error("Unexpected Telegram method " + method);
        }
        return Json{{"ok", true}, {"result", result}}.dump();
    }
};

TEST(TelegramBot, PreservesSessionsAndRetriesFailedDeliveryAfterPollingOutage) {
    TelegramApi api;
    api.messages = {
        command(1, "/new@lecturebot"), photo(1), command(2, "/new"), command(2, "/cancel"),
        command(1, "/cancel@AnotherBot"),
        message(1, {{"document", {{"file_id", "damaged"}, {"file_unique_id", "bad"}}}}),
        command(1, "/status"), command(1, "/generate"), click(1, 200, "pdf:text"), command(1, "/generate"),
        command(1, "/status")
    };

    EXPECT_THROW(TelegramBot("local").start(api), TgBot::TgException);
    EXPECT_EQ(api.polls, 4);
    EXPECT_EQ(api.downloads, (std::vector<std::string>{"large", "damaged"}));
    ASSERT_EQ(api.replies.size(), 9u);
    EXPECT_EQ(api.filenames, (std::vector<std::string>{"Lecture-text.pdf", "Lecture-text.pdf"}));
    EXPECT_NE(api.replies[4].find("повреждён"), std::string::npos);
    EXPECT_EQ(api.replies[5], "Страниц: 1");
    EXPECT_NE(api.replies[7].find("/generate"), std::string::npos);
    EXPECT_NE(api.replies[8].find("/new"), std::string::npos);
    ASSERT_EQ(api.uploads.size(), 2u);
    EXPECT_TRUE(api.uploads[0].starts_with("%PDF-"));
    EXPECT_EQ(api.uploads[0], api.uploads[1]);
    EXPECT_EQ(api.paths[0], api.paths[1]);
    EXPECT_FALSE(std::filesystem::exists(api.paths[0]));
}

TEST(TelegramBot, ValidatesEditsAndRegeneratesAfterRemovingAPage) {
    TelegramApi api;
    api.messages = {
        command(1, "/new"), photo(1), photo(1), command(1, "/remove 2x"),
        command(1, "/move 1 -2"), command(1, "/status"), command(1, "/move 2 1"),
        command(1, "/generate"), click(1, 200, "pdf:original"), command(1, "/remove 1"),
        command(1, "/generate"), click(1, 201, "pdf:original")
    };

    EXPECT_THROW(TelegramBot("local").start(api), TgBot::TgException);
    ASSERT_EQ(api.replies.size(), 11u);
    EXPECT_NE(api.replies[3].find("/remove"), std::string::npos);
    EXPECT_NE(api.replies[4].find("/move"), std::string::npos);
    EXPECT_EQ(api.replies[5], "Страниц: 2");
    EXPECT_NE(api.replies[6].find("перемещена"), std::string::npos);
    EXPECT_NE(api.replies[9].find("Страниц: 1"), std::string::npos);
    ASSERT_EQ(api.paths.size(), 2u);
    EXPECT_NE(api.paths[0], api.paths[1]);
    EXPECT_GT(api.uploads[0].size(), api.uploads[1].size());
}

TEST(TelegramBot, ButtonsBelongToOneUserAndOneRevisionOfTheLecture) {
    TelegramApi api;
    api.failFirst = false;
    api.messages = {
        command(1, "/new"), photo(1), command(1, "/generate"),
        command(2, "/new"), photo(2), command(2, "/generate"),
        click(2, 200, "pdf:original"), click(1, 200, "pdf:bad"),
        photo(1), click(1, 200, "pdf:original"),
        command(1, "/generate"), click(1, 202, "pdf:notes"),
        click(1, 202, "pdf:notes"), click(2, 201, "pdf:text")
    };
    EXPECT_THROW(TelegramBot("local").start(api), TgBot::TgException);
    EXPECT_EQ(api.answers, 6);
    EXPECT_EQ(api.menus, 3);
    EXPECT_EQ(api.filenames, (std::vector<std::string>{"Lecture-notes.pdf", "Lecture-text.pdf"}));
    for (const auto& upload : api.uploads) {
        EXPECT_TRUE(upload.starts_with("%PDF-"));
        EXPECT_EQ(upload.find("/Subtype /Image"), std::string::npos);
    }
}

TEST(TelegramBot, CancelledMenuCannotGenerateForANewLecture) {
    TelegramApi api;
    api.failFirst = false;
    api.messages = {
        command(1, "/new"), photo(1), command(1, "/generate"), command(1, "/cancel"),
        command(1, "/new"), photo(1), click(1, 200, "pdf:notes"), command(1, "/generate")
    };
    EXPECT_THROW(TelegramBot("local").start(api), TgBot::TgException);
    EXPECT_EQ(api.answers, 1);
    EXPECT_EQ(api.menus, 2);
    EXPECT_TRUE(api.uploads.empty());
}
} // namespace
