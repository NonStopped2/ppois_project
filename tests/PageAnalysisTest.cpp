#include "ocr/LocalModels.h"
#include "ocr/PageAnalysis.h"
#include "ocr/SlideRegions.h"
#include "ocr/TesseractOcrEngine.h"
#include "pdf/TextPdfBackend.h"
#include "storage/FileStorage.h"

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <fstream>
#include <iterator>

using namespace lecture2pdf;

namespace {
OcrWord word(std::string text, int x, int y, int width = 60, float confidence = 97) {
    return {std::move(text), {x, y, width, 32}, confidence};
}
OcrResult analyze(std::vector<OcrBlock> blocks,
                  cv::Mat im = cv::Mat(700, 1400, CV_8UC3, cv::Scalar::all(255)),
                  bool corrected = false) {
    OcrResult out{"", {}, im.cols, im.rows, std::move(blocks)};
    tesseract::TessBaseAPI api;
    if (api.Init(nullptr, "eng") != 0)
        throw std::runtime_error("Missing English OCR");
    analyzePage(out, {im, corrected, im}, api);
    return out;
}

TEST(PageAnalysis, ProtectsAmbiguousNotationButKeepsCountsAndAcronyms) {
    cv::Mat page(700, 1400, CV_8UC3, cv::Scalar::all(255));
    cv::putText(page, "B(v)", {205, 126}, cv::FONT_HERSHEY_SIMPLEX, .9, cv::Scalar::all(0), 2);
    auto equation = word("v=b+c", 200, 400, 180);
    equation.kind = WordKind::Formula;
    auto text = OcrBlock{{word("Функция", 40, 100, 145), word("B(v)", 200, 100, 80, 46),
                          word("имеет", 300, 100, 120), word("7", 440, 100, 15),
                          word("значений", 480, 100, 160), word("API.", 660, 100, 70)}};
    auto result = analyze({text, {{equation}, BlockKind::DisplayMath}}, page);
    const auto& ws = result.blocks.front().words;
    ASSERT_EQ(ws.size(), 6u);
    EXPECT_EQ(ws[1].kind, WordKind::Review);
    EXPECT_FALSE(cv::imdecode(ws[1].crop, cv::IMREAD_GRAYSCALE).empty());
    EXPECT_EQ(ws[3].text, "7");
    EXPECT_EQ(ws.back().text, "API.");
    EXPECT_EQ(analyze({text}, page).blocks.front().words[1].text, "B(v)");
}

TEST(PageAnalysis, RemovesOnlyUnpairedPanelEdgeBeforeProse) {
    auto bar = word("|", 40, 100, 4);
    auto text = OcrBlock{{bar, word("Первый", 70, 100, 120), word("абзац", 210, 100, 100)}};
    EXPECT_EQ(analyze({text}).blocks.front().words.front().text, "Первый");
    text.words.push_back(word("|", 330, 100, 4));
    EXPECT_EQ(analyze({text}).blocks.front().words.front().text, "|");
}

TEST(PageAnalysis, PreservesUncertainNestedFunctionsWithoutDisplayEquations) {
    cv::Mat page(700, 1400, CV_8UC3, cv::Scalar::all(255));
    cv::putText(page, "(P(t)   Q(t))", {205, 126}, cv::FONT_HERSHEY_SIMPLEX, .9, cv::Scalar::all(0), 2);
    auto text = OcrBlock{{word("Функции", 40, 100, 145), word("(P(7)", 200, 100, 80, 46),
                          word("и", 282, 100, 15), word("Q(7)).", 302, 100, 125, 44)}};
    auto result = analyze({text}, page);
    const auto& ws = result.blocks.front().words;
    ASSERT_EQ(ws.size(), 4u);
    EXPECT_EQ(ws[1].kind, WordKind::Review);
    EXPECT_EQ(ws[2].text, "и");
    EXPECT_EQ(ws[3].kind, WordKind::Review);
    EXPECT_TRUE(ws[3].cropIncludesSuffix);
}

TEST(PageAnalysis, MissingParallelRowsAreKeptWithoutReplacingKnownText) {
    auto run = [](bool occupied, int thickness) {
        cv::Mat page(800, 1400, CV_8UC3, cv::Scalar::all(245));
        for (int y : {260, 360})
            for (int x = 340; x < 1070; x += 45)
                cv::rectangle(page, {x, y, thickness, 50}, cv::Scalar::all(15), cv::FILLED);
        std::vector<OcrBlock> rows{{{word("Before", 80, 155, 150)}}, {{word("After", 80, 490, 150)}}};
        if (occupied)
            rows.push_back({{word("Recognized", 310, 260, 740)}});
        return analyze(rows, page, true);
    };
    auto count = [](const OcrResult& out) {
        return std::count_if(out.words.begin(), out.words.end(), [](const auto& w) {
            return w.reason == "uncovered paired display" && !w.crop.empty();
        });
    };
    EXPECT_EQ(count(run(false, 6)), 2);
    EXPECT_EQ(count(run(false, 13)), 2);
    EXPECT_EQ(count(run(true, 6)), 0);
}

TEST(PageAnalysis, RejectsOnlyContinuousPanelShadowsWithAReturningSide) {
    auto keep = [](bool review, bool side, const std::string& extra) {
        cv::Mat im(900, 1200, CV_8UC3, cv::Scalar::all(220));
        const auto shade = cv::Scalar::all(147);
        cv::line(im, {110, 510}, {1090, 509}, shade, 8);
        if (side)
            cv::line(im, {1090, 509}, {1090, 410}, shade, 8);
        if (extra == "fraction")
            cv::circle(im, {720, 501}, 2, shade, cv::FILLED);
        else if (extra == "minus")
            cv::line(im, {780, 501}, {800, 501}, shade, 2);
        else if (extra == "equals")
            for (int y : {500, 503})
                cv::line(im, {670, y}, {690, y}, shade, 1);
        else if (extra == "underline")
            cv::line(im, {660, 518}, {825, 518}, shade, 1);
        auto mark = word(review ? "[?]" : "— а —", 625, 498, 450, 52);
        mark.bounds.height = 23;
        if (review)
            mark.kind = WordKind::Review;
        auto out = analyze({{{word("Paragraph", 60, 200, 190)}},
                            {{mark}, review ? BlockKind::DisplayMath : BlockKind::Body}}, im, true);
        return std::any_of(out.words.begin(), out.words.end(), [&](const auto& w) {
            return w.text == mark.text;
        });
    };
    for (bool review : {false, true}) {
        EXPECT_FALSE(keep(review, true, ""));
        EXPECT_TRUE(keep(review, false, ""));
        for (auto ink : {"fraction", "minus", "equals", "underline"})
            EXPECT_TRUE(keep(review, true, ink)) << ink;
    }
}

TEST(PageAnalysis, SlopingRuleBelowEquationIsNotAFraction) {
    auto result = [](bool detachedInk) {
        cv::Mat page(700, 1400, CV_8UC3, cv::Scalar::all(255));
        auto formula = word("p=a+b", 300, 240, 460);
        formula.kind = WordKind::Formula;
        auto mark = word("[?]", 310, 280, 440);
        mark.kind = WordKind::Review;
        cv::line(page, {300, 286}, {760, 306}, cv::Scalar::all(0), 6);
        if (detachedInk)
            cv::circle(page, {535, 284}, 3, cv::Scalar::all(0), cv::FILLED);
        return analyze({{{formula}, BlockKind::DisplayMath}, {{mark}, BlockKind::DisplayMath}}, page);
    };
    auto plain = result(false);
    ASSERT_EQ(plain.blocks.size(), 1u);
    EXPECT_EQ(plain.blocks.front().words.front().text, "p=a+b");
    auto fraction = result(true);
    ASSERT_EQ(fraction.blocks.size(), 2u);
    EXPECT_EQ(fraction.blocks.back().words.front().kind, WordKind::Review);
}

TEST(PageAnalysis, DeferredEquationsRequireAdjacentMatchingRelations) {
    auto lhs = word("[?]", 120, 110, 340);
    lhs.kind = WordKind::Review;
    lhs.pendingContinuation = "a=|b|≥";
    lhs.crop = {1, 2};
    auto rhs = word("≥c+d", 140, 160, 200);
    rhs.kind = WordKind::Formula;
    auto resolve = [&](OcrWord tail) {
        OcrResult out{};
        out.blocks = {{{lhs}, BlockKind::DisplayMath}, {{tail}, BlockKind::DisplayMath}};
        resolveDisplayRows(out, {});
        return out.blocks.front().words.front();
    };
    auto accepted = resolve(rhs);
    EXPECT_EQ(accepted.text, "a=|b|≥");
    EXPECT_EQ(accepted.kind, WordKind::Formula);
    EXPECT_TRUE(accepted.crop.empty());
    EXPECT_TRUE(accepted.pendingContinuation.empty());
    rhs.text = "≤c+d";
    EXPECT_EQ(resolve(rhs).kind, WordKind::Review);
    EXPECT_EQ(resolve(rhs).crop, lhs.crop);
    EXPECT_TRUE(resolve(rhs).pendingContinuation.empty());
    rhs.text = "≥c+d";
    rhs.bounds.y = 500;
    EXPECT_EQ(resolve(rhs).kind, WordKind::Review);
    rhs.bounds.y = 160;
    rhs.bounds.x = 630;
    EXPECT_EQ(resolve(rhs).kind, WordKind::Review);
}

TEST(PageAnalysis, AdjacentReviewImagesPreserveTheGapButNeverAbsorbProse) {
    cv::Mat page(200, 600, CV_8U, cv::Scalar(255));
    cv::rectangle(page, {139, 103, 5, 5}, cv::Scalar(0), cv::FILLED);
    auto a = word("[?]", 65, 80);
    a.kind = WordKind::Review;
    a.crop = {1};
    auto b = a;
    b.bounds.x = 155;
    auto c = b;
    c.bounds.x = 265;
    OcrResult out{};
    out.blocks = {{{a, b, word("and", 220, 80, 35), c}}};
    resolveDisplayRows(out, page);
    const auto& words = out.blocks.front().words;
    ASSERT_EQ(words.size(), 3u);
    EXPECT_EQ(words[1].text, "and");
    EXPECT_EQ(words[0].kind, WordKind::Review);
    const auto crop = cv::imdecode(words[0].crop, cv::IMREAD_GRAYSCALE);
    ASSERT_FALSE(crop.empty());
    EXPECT_EQ(cv::countNonZero(crop < 128), 25);
}

TEST(PageAnalysis, OnlyAnEnclosedGlyphIsRedundant) {
    auto confirmed = word("a=b", 120, 110, 340);
    confirmed.kind = WordKind::Formula;
    auto glyph = word("[?]", 195, 110, 30);
    glyph.kind = WordKind::Review;
    auto next = glyph;
    next.bounds.x = 450;
    OcrResult out{};
    out.blocks = {{{confirmed}}, {{glyph}}, {{next}}};
    resolveDisplayRows(out, {});
    ASSERT_EQ(out.blocks.size(), 2u);
    EXPECT_EQ(out.blocks.back().words.front().bounds.x, 450);
}

TEST(PageAnalysis, DistinguishesTerminalDotsFromAColonAndKeepsNumericText) {
    cv::Mat im(700, 1400, CV_8UC3, cv::Scalar::all(235));
    OcrBlock line{{word("See", 120, 300), word("section:", 220, 300, 160, 65)}};
    cv::rectangle(im, {225, 300, 138, 32}, cv::Scalar::all(45), cv::FILLED);
    cv::rectangle(im, {375, 327, 5, 5}, cv::Scalar::all(45), cv::FILLED);
    EXPECT_EQ(analyze({line}, im, true).text, "See section.\n");
    EXPECT_EQ(analyze({{{line.words.back()}}}, im, true).text, "section.\n");
    line.words.back().text = "12:45:";
    EXPECT_EQ(analyze({line}, im, true).text, "See 12:45:\n");
    cv::rectangle(im, {375, 311, 5, 5}, cv::Scalar::all(45), cv::FILLED);
    auto& end = line.words.back();
    end.text = "section:";
    EXPECT_EQ(analyze({line}, im, true).text, "See section:\n");
    end.text = "z";
    end.kind = WordKind::Formula;
    end.reason = "formula OCR agreement";
    EXPECT_EQ(analyze({line}, im, true).text, "See z:\n");
}

TEST(PageAnalysis, DiscardSolidFrameFragmentsButKeepShortWordsAndNumbers) {
    cv::Mat im(1100, 1400, CV_8UC3, cv::Scalar::all(235));
    im(cv::Rect(80, 212, 150, 12)).setTo(cv::Scalar::all(90));
    OcrBlock edge{{{"bad", {80, 210, 150, 15}, 30}}};
    OcrBlock body{{word("Text", 220, 500)}};
    EXPECT_EQ(analyze({edge, body}, im, true).text, "Text\n");
    edge.words.front().text = "120";
    EXPECT_NE(analyze({edge, body}, im, true).text.find("120"), std::string::npos);
    im.setTo(cv::Scalar::all(235));
    cv::putText(im, "kg", {80, 221}, cv::FONT_HERSHEY_SIMPLEX, .43, cv::Scalar::all(40), 1);
    edge.words.front().text = "kg";
    EXPECT_NE(analyze({edge, body}, im, true).text.find("kg"), std::string::npos);
}

TEST(PageAnalysis, PanelCornerMustHaveShadowAndBeNearTheEdge) {
    cv::Mat im(1000, 1400, CV_8UC3, cv::Scalar::all(235));
    OcrBlock body{{word("Text", 220, 320)}};
    OcrBlock mark{{{")", {1290, 630, 21, 36}, 62}}};
    auto corner = im(cv::Rect(1290, 630, 21, 36));
    corner.colRange(14, 21).setTo(cv::Scalar::all(140));
    corner(cv::Rect(7, 24, 7, 12)).setTo(cv::Scalar::all(155));
    EXPECT_EQ(analyze({body, mark}, im, true).text, "Text\n");
    corner.copyTo(im(cv::Rect(750, 630, 21, 36)));
    mark.words.front().bounds.x = 750;
    EXPECT_NE(analyze({body, mark}, im, true).text.find(")"), std::string::npos);
    mark.words.front().bounds.x = 1290;
    corner.setTo(cv::Scalar::all(235));
    cv::ellipse(corner, {1, 18}, {14, 17}, 0, -90, 90, cv::Scalar::all(35), 2);
    EXPECT_NE(analyze({body, mark}, im, true).text.find(")"), std::string::npos);
}

TEST(PageAnalysis, KeepsPrintedBarBesideProseButRemovesShadedFrame) {
    cv::Mat im(1000, 1400, CV_8UC3, cv::Scalar::all(235));
    OcrBlock body{{word("Here", 1020, 420), word("is", 1100, 420), word("|", 1270, 420, 6)}};
    auto stripe = im(cv::Rect(1270, 420, 6, 32));
    stripe.setTo(cv::Scalar::all(150));
    EXPECT_EQ(analyze({body}, im, true).text, "Here is\n");
    stripe.setTo(cv::Scalar::all(230));
    stripe.colRange(2, 4).setTo(cv::Scalar::all(40));
    EXPECT_NE(analyze({body}, im, true).text.find("|"), std::string::npos);
}

TEST(PageAnalysis, KeepsShortVerticalStrokeUnlessFrameContinuesOutsideTheLine) {
    cv::Mat im(1000, 1400, CV_8UC3, cv::Scalar::all(235));
    OcrBlock body{{word("Count", 1000, 420), word("is", 1100, 420), word("|", 1270, 420, 10, 52)}};
    im(cv::Rect(1270, 420, 10, 32)).setTo(cv::Scalar::all(155));
    EXPECT_NE(analyze({body}, im, true).text.find('|'), std::string::npos);
    im(cv::Rect(1270, 340, 10, 186)).setTo(cv::Scalar::all(155));
    EXPECT_EQ(analyze({body}, im, true).text, "Count is\n");
    body.words.back().kind = WordKind::Formula;
    EXPECT_NE(analyze({body}, im, true).text.find('|'), std::string::npos);
}

TEST(PageAnalysis, DetachedPointerDependsOnShapeRatherThanOcrSpelling) {
    cv::Mat im(1000, 1400, CV_8UC3, cv::Scalar::all(235));
    cv::Mat icon(12, 10, CV_8UC3, cv::Scalar::all(218));
    cv::line(icon, {0, 0}, {0, 10}, cv::Scalar::all(145));
    cv::line(icon, {1, 0}, {9, 7}, cv::Scalar::all(142));
    cv::line(icon, {0, 9}, {8, 9}, cv::Scalar::all(141));
    cv::line(icon, {3, 10}, {6, 11}, cv::Scalar::all(143));
    cv::resize(icon, im(cv::Rect(900, 600, 20, 36)), {20, 36}, 0, 0, cv::INTER_NEAREST);
    OcrBlock fragment{{{"?s", {900, 600, 20, 36}, 43}}};
    OcrBlock body{{word("Valid", 200, 190)}};
    EXPECT_EQ(analyze({body,fragment}, im, true).text.find("?s"), std::string::npos);
    im.setTo(cv::Scalar::all(235));
    cv::ellipse(im, {910,618}, {9,15}, 0, 0, 360, cv::Scalar::all(85), 2);
    EXPECT_NE(analyze({body,fragment}, im, true).text.find("?s"), std::string::npos);
}

TEST(PageAnalysis, RejectsOnlyMarksOverRepeatedToolbarStrokes) {
    cv::Mat page(1000, 1400, CV_8UC3, cv::Scalar::all(235));
    OcrBlock footer{{{"a", {800, 971, 18, 19}, 58}, {"17", {1250, 971, 18, 19}, 70}}};
    OcrBlock body{{word("Caption", 50, 450)}};
    for (int x : {800, 950, 1100})
        for (int y : {971, 979, 987})
            page(cv::Rect(x, y, 18, 3)).setTo(cv::Scalar::all(135));
    EXPECT_EQ(analyze({body,footer},page,true).text, "Caption\n17\n");
    page(cv::Rect(1100,970,22,25)).setTo(cv::Scalar::all(235));
    EXPECT_NE(analyze({body,footer},page,true).text.find("a 17"), std::string::npos);
}

TEST(PageAnalysis, ProjectedCursorRequiresMatchingPixels) {
    cv::Mat im(1000, 1400, CV_8UC3, cv::Scalar::all(255));
    cv::Mat pointer(12, 10, CV_8UC3, cv::Scalar::all(255));
    cv::line(pointer, {0, 0}, {0, 10}, {});
    cv::line(pointer, {1, 0}, {9, 7}, {});
    cv::line(pointer, {4, 9}, {6, 11}, {});
    cv::resize(pointer, im(cv::Rect(800, 500, 20, 36)), {20, 36}, 0, 0, cv::INTER_NEAREST);
    OcrBlock line{{word("Value", 100, 500), {"b", {800, 500, 20, 36}, 45}}};
    EXPECT_EQ(analyze({line}, im, true).text, "Value\n");
    EXPECT_NE(analyze({line}, im).text.find("b"), std::string::npos);
    im.setTo(cv::Scalar::all(255));
    EXPECT_NE(analyze({line}, im, true).text.find("b"), std::string::npos);
}

TEST(PageAnalysis, ProjectionControlsKeepNumbersAndPrintedUnits) {
    cv::Mat im(1000, 1400, CV_8UC3, cv::Scalar::all(225));
    im(cv::Rect(1100, 970, 6, 14)).setTo(cv::Scalar::all(115));
    im(cv::Rect(100, 180, 300, 10)).setTo(cv::Scalar::all(60));
    OcrBlock icon{{{"ut", {1100, 970, 18, 14}, 50}}};
    OcrBlock border{{{"noise", {100, 180, 300, 10}, 25}}};
    OcrBlock body{{word("Lecture", 100, 450)}};
    auto result = analyze({body, icon, border}, im, true);
    EXPECT_EQ(result.text, "Lecture\n");
    icon.words.front().text = "42";
    EXPECT_NE(analyze({body, icon}, im, true).text.find("42"), std::string::npos);
    im(cv::Rect(1112, 970, 6, 14)).setTo(cv::Scalar::all(115));
    for (const std::string label : {"kg", "кг", "AB", "мс", "15%"}) {
        icon.words.front().text = label;
        EXPECT_NE(analyze({body, icon}, im, true).text.find(label), std::string::npos);
    }
    im(cv::Rect(1100, 970, 6, 14)).setTo(cv::Scalar::all(15));
    icon.words.front().text = "kg";
    EXPECT_NE(analyze({body, icon}, im, true).text.find("kg"), std::string::npos);
}

void checkSlide(cv::Scalar background, cv::Scalar ink, bool gradient = false, bool italic = false,
                double angle = 0) {
    cv::Mat im(800, 1400, CV_8UC3, cv::Scalar::all(255));
    im.rowRange(0, 225).setTo(background);
    if (gradient)
        for (int x = 0; x < im.cols; x++)
            im(cv::Rect(x, 0, 1, 225)).setTo(cv::Scalar(140, 20 + x / 18, 30));
    cv::putText(im, "Network Systems", {130, 140}, cv::FONT_HERSHEY_DUPLEX | (italic ? cv::FONT_ITALIC : 0),
                2.6, ink, 4, cv::LINE_AA);
    cv::putText(im, "Data Storage", {210, 520}, cv::FONT_HERSHEY_SIMPLEX, 2.4, cv::Scalar::all(10), 4,
                cv::LINE_AA);
    if (angle)
        cv::warpAffine(im, im, cv::getRotationMatrix2D({700, 400}, angle, 1), im.size(), cv::INTER_LINEAR,
                       cv::BORDER_REPLICATE);
    FileStorage store;
    auto path = store.newPath(".png");
    ASSERT_TRUE(cv::imwrite(path.string(), im));
    TesseractOcrEngine api("eng");
    auto result = api.recognize(path);
    EXPECT_EQ(result.imageWidth, 1400);
    EXPECT_EQ(result.imageHeight, 800);
    EXPECT_LE(result.retries, 12);
    for (auto term : {"Network", "Systems", "Data", "Storage"}) {
        auto pos = result.text.find(term);
        EXPECT_NE(pos, std::string::npos) << result.text;
        if (pos != std::string::npos)
            EXPECT_EQ(result.text.find(term, pos + 1), std::string::npos) << result.text;
    }
    for (auto& w : result.words) {
        EXPECT_GE(w.bounds.x, 0);
        EXPECT_GE(w.bounds.y, 0);
        EXPECT_LE(w.bounds.x + w.bounds.width, im.cols);
        EXPECT_LE(w.bounds.y + w.bounds.height, im.rows);
        if (w.text == "Systems")
            EXPECT_LT(w.bounds.y, 180);
        if (w.text == "Storage")
            EXPECT_GT(w.bounds.y, 360);
    }
}
const auto white = cv::Scalar::all(255), black = cv::Scalar::all(0);
TEST(SlideLayout, BlueBand) {
    checkSlide({170, 60, 10}, white);
}
TEST(SlideLayout, BlackBand) {
    checkSlide(black, white);
}
TEST(SlideLayout, Gradient) {
    checkSlide(black, white, true);
}
TEST(SlideLayout, WhitePaper) {
    checkSlide(white, black);
}
TEST(SlideLayout, Italic) {
    checkSlide(black, white, false, true);
}
TEST(SlideLayout, SeparateBlocks) {
    checkSlide({80, 45, 80}, white);
}
TEST(SlideLayout, Tilt) {
    checkSlide(black, white, false, false, 2);
}
TEST(SlideLayout, LowContrast) {
    checkSlide(cv::Scalar::all(165), cv::Scalar::all(100));
}

TEST(PageAnalysis, KeepsRepeatedWordsInColumnOrder) {
    auto r = analyze({{{word("one", 60, 170)}},
                      {{word("right", 850, 190)}},
                      {{word("one", 60, 260)}},
                      {{word("last", 850, 252)}}});
    EXPECT_EQ(r.text, "one\none\nright\nlast\n");
    EXPECT_EQ(r.blocks.back().column, 2);
}
TEST(PageAnalysis, KeepsCopyrightAndShortTokensButRemovesRule) {
    auto r = analyze({{{word("©", 10, 90), word("@", 140, 90), word("C++", 260, 90), word("O(n)", 360, 90),
                        word("a", 470, 90), word("n", 565, 90), word("10", 680, 90), word("“42”", 810, 90)}},
                      {{word("____", 55, 135, 800, 12)}}});
    EXPECT_EQ(r.text, "© @ C++ O(n) a n 10 “42”\n");
}
TEST(PageAnalysis, RejectsOnlyConfirmedFrameNoise) {
    auto r = analyze({{{word("x", 100, 5, 21, 5)}}, {{word("bad", 0, 654, 1390, 11)}}});
    EXPECT_EQ(r.text, "x\n");
}
TEST(PageAnalysis, ChecksUnverifiedComparisonsRegardlessOfConfidence) {
    auto r = analyze({{{word("2", 12, 120), word("<", 82, 120), word("|b|", 155, 120), word("<", 225, 120),
                        word("15", 305, 120), word("and", 390, 120), word("7", 470, 120), word("≥", 550, 120),
                        word("b", 650, 120), word(">", 720, 120), word("0", 830, 120)}}});
    EXPECT_EQ(r.text, "[?] and [?]\n");
    ASSERT_EQ(r.words.size(), 3u);
    for (auto i : {0, 2}) {
        EXPECT_EQ(r.words[i].kind, WordKind::Review);
        EXPECT_FALSE(cv::imdecode(r.words[i].crop, cv::IMREAD_COLOR).empty());
    }
}
TEST(PageAnalysis, KeepsPunctuationOutsideLinearReviewMarker) {
    auto r = analyze({{{word("value", 20, 120), word("is", 90, 120),
                        word("(example", 165, 120), word("12”).", 320, 120)}}});
    EXPECT_EQ(r.text, "value is (example [?]).\n");
    ASSERT_EQ(r.words.size(), 4u);
    EXPECT_TRUE(r.words.back().cropIncludesSuffix);
    EXPECT_EQ(r.words.back().suffix, ").");
}

TEST(PageAnalysis, PreservesUnresolvedSymbolsAndSimpleArithmetic) {
    std::vector<OcrBlock> lines;
    int y = 50;
    for (auto token : {"x²", "x₁", "±", "≠", "≥", "≤", "b × 12ⁿ", "√x", "a + b = c"}) {
        lines.push_back({{word(token, 250, y, 140)}});
        y += 59;
    }
    auto r = analyze(lines);
    ASSERT_EQ(r.words.size(), lines.size());
    for (size_t i = 0; i + 1 < lines.size(); ++i)
        EXPECT_EQ(r.words[i].kind, WordKind::Review);
    EXPECT_EQ(r.words.back().text, "a + b = c");
}
void checkMarkers(bool numbered) {
    cv::Mat im(700, 1400, CV_8UC3, white);
    std::vector<OcrBlock> blocks;
    for (int k = 0; k < 2; k++) {
        int y = 180 + k * 150;
        cv::circle(im, {100, y}, 32, black, -1);
        if (numbered)
            cv::putText(im, std::to_string(k + 1), {88, y + 14}, cv::FONT_HERSHEY_SIMPLEX, 1.3, white, 3,
                        cv::LINE_AA);
        OcrWord mark{"@", {68, y - 32, 64, 64}, 33};
        blocks.push_back({{mark, word("Item", 175, y - 16)}});
    }
    auto r = analyze(blocks, im);
    ASSERT_EQ(r.blocks.size(), 2u);
    for (auto& b : r.blocks)
        EXPECT_EQ(b.kind, BlockKind::Item);
    if (!numbered)
        EXPECT_EQ(r.text, "• Item\n• Item\n");
    else {
        EXPECT_GE(r.retries, 2);
        EXPECT_EQ(r.text.find('@'), std::string::npos);
        for (int k = 0; k < 2; k++) {
            const auto& text = r.blocks[k].words.front().text;
            EXPECT_TRUE(text == "•" || text == std::to_string(k + 1) + ".") << text;
        }
    }
}
TEST(PageAnalysis, Bullets) {
    checkMarkers(false);
}
TEST(PageAnalysis, NumberedCircles) {
    checkMarkers(true);
}
TEST(PageAnalysis, KeepsArithmeticAsOneReviewWhenModelUnavailable) {
    auto result = analyze({{{word("Total", 40, 165), word("a", 120, 165), word("=", 190, 165),
                             word("1,23", 270, 165), word("+", 350, 165), word("4,50", 430, 165)}}});
    EXPECT_EQ(result.text, "Total [?]\n");
    ASSERT_EQ(result.words.size(), 2u);
    EXPECT_EQ(result.words.back().kind, WordKind::Review);
    EXPECT_GT(cv::imdecode(result.words.back().crop, cv::IMREAD_GRAYSCALE).cols, 350);
}

TEST(PageAnalysis, FractionWithNoOcrWordsIsPreservedWhole) {
    cv::Mat page(700, 1400, CV_8UC3, white);
    for (int y : {310, 358})
        cv::putText(page, "x + y", {500, y}, cv::FONT_HERSHEY_SIMPLEX, 1.3, black, 2, cv::LINE_AA);
    cv::line(page, {490, 320}, {645, 320}, black, 2);
    OcrResult result{"", {}, page.cols, page.rows};
    cv::Mat gray;
    cv::cvtColor(page, gray, cv::COLOR_BGR2GRAY);
    readExpressions(result, gray, nullptr);
    ASSERT_EQ(result.blocks.size(), 1u);
    EXPECT_EQ(result.blocks.front().kind, BlockKind::DisplayMath);
    const auto& w = result.blocks.front().words.front();
    EXPECT_EQ(w.kind, WordKind::Review);
    EXPECT_LT(w.bounds.y, 290);
    EXPECT_GE(w.bounds.y + w.bounds.height, 358);
}

TEST(PageAnalysis, ShortFractionsRequireCentredInkOnBothSides) {
    auto detect = [](int offset, bool narrow, bool invert) {
        cv::Mat gray(950, 1500, CV_8UC1, white);
        cv::line(gray, {712, 454}, {787, 454}, black, 2);
        for (int x : {714, 741, 769})
            cv::rectangle(gray, {x, 430, 16, 16}, black, cv::FILLED);
        if (narrow) {
            for (int x : {739, 758})
                cv::rectangle(gray, {x, 461, 3, 26}, black, cv::FILLED);
            cv::rectangle(gray, {746, 465, 8, 18}, black, cv::FILLED);
        } else if (offset >= 0) {
            cv::rectangle(gray, {739 + offset, 463, 23, 16}, black, cv::FILLED);
        }
        if (invert)
            cv::flip(gray, gray, 0);
        OcrResult result{"", {}, gray.cols, gray.rows};
        readExpressions(result, gray, nullptr);
        return result.blocks.size();
    };
    EXPECT_EQ(detect(0, false, false), 1u);
    EXPECT_EQ(detect(0, false, true), 1u);
    EXPECT_EQ(detect(0, true, false), 1u);
    EXPECT_EQ(detect(21, false, false), 0u);
    EXPECT_EQ(detect(-1, false, false), 0u);
}

TEST(PageAnalysis, JoinsTwoOcrRowsAcrossSpacedFractionBar) {
    cv::Mat gray(1050, 1400, CV_8UC1, white);
    for (int y : {790, 845}) {
        for (int x : {546, 605})
            cv::rectangle(gray, {x, y, 20, 21}, black, cv::FILLED);
    }
    cv::line(gray, {515, 825}, {685, 825}, black, 2);
    OcrResult result{"", {}, gray.cols, gray.rows,
                     {{{word("Xty_", 515, 788, 170)}}, {{word("x-y", 545, 845, 80)}}}};
    readExpressions(result, gray, nullptr);
    ASSERT_EQ(result.blocks.size(), 1u);
    auto& w = result.blocks.front().words.front();
    EXPECT_EQ(w.reason, "fraction review");
    EXPECT_LE(w.bounds.y, 790);
    EXPECT_GE(w.bounds.y+w.bounds.height, 866);
}

TEST(PageAnalysis, RepeatedIndexRequiresBothGlyphsOnThisPage) {
    // No worker: simulate a previously confirmed assignment and an abstention.
    LocalModels models;
    auto read = [&](bool otherDigit, bool otherBase, bool ambiguous) {
        cv::Mat gray(400, 900, CV_8U, white);
        for (int x : {80, 320, 540}) {
            cv::putText(gray, x == 540 && otherBase ? "y" : "x", {x, 150},
                        cv::FONT_HERSHEY_SIMPLEX, 1.6, black, 3);
            cv::putText(gray, x == 540 && otherDigit ? "2" : "1", {x + 33, 158},
                        cv::FONT_HERSHEY_SIMPLEX, .9, black, 2);
        }
        auto assignment = word("x₁=7", 80, 127, 95);
        assignment.kind = WordKind::Formula;
        auto second = assignment;
        second.bounds.x = 320;
        second.text = "x₂=8";
        OcrResult out{"", {}, gray.cols, gray.rows, {{{assignment}}, {{word("$1", 540, 127, 52, 50)}}}};
        if (ambiguous)
            out.blocks.push_back({{second}});
        readExpressions(out, gray, &models);
        return out.blocks.at(1).words.at(0).text;
    };
    EXPECT_EQ(read(false, false, false), "x₁");
    EXPECT_EQ(read(true, false, false), "[?]");
    EXPECT_EQ(read(false, true, false), "[?]");
    EXPECT_EQ(read(false, false, true), "[?]");
}

TEST(PageAnalysis, EngineReuseAfterInvalidImage) {
    FileStorage storage;
    auto path = storage.newPath(".png");
    std::ofstream(path) << "broken";
    TesseractOcrEngine ocr("eng");
    EXPECT_THROW(ocr.recognize(path), std::runtime_error);
    cv::Mat im(800, 1400, CV_8UC3, white);
    ASSERT_TRUE(cv::imwrite(path.string(), im));
    EXPECT_TRUE(ocr.recognize(path).words.empty());
    cv::putText(im, "Clean Page", {150, 240}, cv::FONT_HERSHEY_SIMPLEX, 3, black, 4);
    ASSERT_TRUE(cv::imwrite(path.string(), im));
    EXPECT_NE(ocr.recognize(path).text.find("Clean Page"), std::string::npos);
}
TEST(PageAnalysis, ScriptDirectionIsPreservedInLinearText) {
    auto power = word("17", 120, 100);
    power.kind = WordKind::Formula;
    power.exponent = "p";
    auto sub = word("x", 240, 100);
    sub.kind = WordKind::Formula;
    sub.exponent = "3";
    sub.subscript = true;
    sub.suffix = ".";
    EXPECT_EQ(blockText({{power, sub}}), "17^{p} x_{3}.");
}

TEST(PageAnalysis, TextOnlyEngineAndInlineReview) {
    struct Fake final : IOcrEngine {
        OcrResult recognize(const std::filesystem::path& path) override {
            if (path == "old")
                return {"Heading\nPlain < & >\n", {}, 600, 400};
            OcrWord mark = word("[?]", 140, 100);
            mark.kind = WordKind::Review;
            cv::imencode(".png", cv::Mat(40, 70, CV_8UC3, black), mark.crop);
            OcrWord power = word("12", 65, 100);
            power.kind = WordKind::Formula;
            power.exponent = "b";
            return {"structured", {}, 600, 400, {{{power, mark}}}};
        }
    } fake;
    FileStorage storage;
    Document d;
    d.addPage("old");
    d.addPage("new");
    for (auto mode : {TextPdfBackend::Layout::Plain, TextPdfBackend::Layout::Notes}) {
        auto path = storage.newPath(".pdf");
        TextPdfBackend(fake, mode).write(d, path);
        std::ifstream in(path, std::ios::binary);
        std::string pdf{std::istreambuf_iterator<char>(in), {}};
        EXPECT_EQ(pdf.substr(0, 4), "%PDF");
        EXPECT_EQ(pdf.find("/Subtype /Image") != std::string::npos, mode == TextPdfBackend::Layout::Notes);
    }
}

TEST(PageAnalysis, FindsMathEvenWithNoOcrWordsAndRestoresScale) {
#ifdef MATH_FIXTURE
    if (!std::filesystem::file_size(MATH_FIXTURE))
        GTEST_SKIP() << "No font atlas";
    const auto full = cv::imread(MATH_FIXTURE);
    ASSERT_FALSE(full.empty());
    cv::Mat reduced;
    cv::resize(full, reduced, {}, .75, .75, cv::INTER_AREA);
    OcrResult r{"", {}, reduced.cols, reduced.rows};
    tesseract::TessBaseAPI api;
    ASSERT_EQ(api.Init(nullptr, "eng"), 0);
    // Exhaust the retry budget so only connected components can supply words.
    r.retries = 12;
    FormulaRegions regions;
    analyzePage(r, {reduced, true, full}, api, nullptr, &regions);
    ASSERT_EQ(regions.size(), 4u);
    for (const auto& region : regions) {
        EXPECT_STREQ(region.stage, "template");
        EXPECT_EQ(region.raster, full.size());
        EXPECT_EQ(region.bounds & region.crop, region.bounds);
    }
    EXPECT_EQ(r.retries, 12);
    EXPECT_EQ(r.text, "3 < b < 28\n3 ≤ b < 28\n3 > b ≥ 28\n3 ≥ b > 28\n");
    ASSERT_EQ(r.words.size(), 4u);
    EXPECT_NEAR(r.words[0].bounds.x, 170, 3);
    EXPECT_NEAR(r.words[3].bounds.y, 392, 3);
    for (auto& w : r.words)
        EXPECT_EQ(w.kind, WordKind::Formula);
#else
    GTEST_SKIP() << "No font generator";
#endif
}
} // namespace

TEST(DisplayRecovery, RecoversPairedRowsWithoutEatingProse) {
    cv::Mat page(800, 1200, CV_8U, cv::Scalar(230));
    for (int y : {300, 380}) {
        for (int x : {410, 480, 670, 740})
            cv::rectangle(page, {x, y, 16, 36}, cv::Scalar(30), cv::FILLED);
        cv::rectangle(page, {570, y + 9, 28, 3}, cv::Scalar(30), cv::FILLED);
        cv::rectangle(page, {570, y + 19, 28, 3}, cv::Scalar(30), cv::FILLED);
    }
    OcrResult out;
    out.blocks.push_back({{word("sentence", 410, 300, 96)}, BlockKind::Body});
    FormulaRegions regions;
    recoverDisplayRows(out, page, nullptr, nullptr, &regions);
    ASSERT_EQ(regions.size(), 1u);
    EXPECT_EQ(regions.front().raster, page.size());
    EXPECT_GT(regions.front().crop.width, regions.front().bounds.width);
    ASSERT_EQ(out.blocks.size(), 2u);
    EXPECT_EQ(out.blocks.front().words.front().text, "sentence");
    EXPECT_EQ(out.blocks.back().kind, BlockKind::DisplayMath);
    EXPECT_GT(out.blocks.back().words.front().bounds.y, 350);
    recoverDisplayRows(out, page, nullptr);
    EXPECT_EQ(out.blocks.size(), 2u);
}
