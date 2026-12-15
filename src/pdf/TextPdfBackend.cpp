#include "pdf/TextPdfBackend.h"

#include "ocr/PageAnalysis.h"

#include <cairo-pdf.h>
#include <cstring>
#include <pango/pangocairo.h>

#include <algorithm>
#include <memory>
#include <sstream>
#include <string>
#include <utility>

namespace lecture2pdf {
namespace {

// A4, in PDF points. Use a single text layout for measuring and painting.
constexpr double width = 595.28;
constexpr double height = 841.89;
constexpr double margin = 52;
constexpr double bottom = height - margin;
constexpr double titleSize = 17;
constexpr double equationSize = 21;
constexpr double bodySize = 12;
void accent(cairo_t* cr) {
    cairo_set_source_rgb(cr, 0.05, 0.35, 0.32);
}
void rule(cairo_t* cr, double x, double y, double length) {
    cairo_set_source_rgb(cr, 0.83, 0.87, 0.86);
    cairo_rectangle(cr, x, y, length, .7);
    cairo_fill(cr);
}

// Pango owns the surface for as long as a line (including a layout copy) needs it.
PangoAttribute* reviewShape(const std::vector<unsigned char>& png, double size) {
    struct Stream {
        const unsigned char* bytes;
        size_t remaining;
    } stream{png.data(), png.size()};
    auto read = [](void* data, unsigned char* dest, unsigned length) -> cairo_status_t {
        auto& src = *static_cast<Stream*>(data);
        if (length > src.remaining)
            return CAIRO_STATUS_READ_ERROR;
        std::memcpy(dest, src.bytes, length);
        src.bytes += length;
        src.remaining -= length;
        return CAIRO_STATUS_SUCCESS;
    };
    auto* surface = cairo_image_surface_create_from_png_stream(read, &stream);
    if (cairo_surface_status(surface) != CAIRO_STATUS_SUCCESS) {
        cairo_surface_destroy(surface);
        return nullptr;
    }
    const double ratio =
        double(cairo_image_surface_get_width(surface)) / cairo_image_surface_get_height(surface);
    const double h = std::min(size * 1.65, (width - 2 * margin - 20) / ratio);
    PangoRectangle shape{0, int(-.78 * h * PANGO_SCALE), int(h * ratio * PANGO_SCALE), int(h * PANGO_SCALE)};
    return pango_attr_shape_new_with_data(
        &shape, &shape, surface,
        [](gconstpointer p) -> gpointer {
            return cairo_surface_reference(static_cast<cairo_surface_t*>(const_cast<void*>(p)));
        },
        [](gpointer p) { cairo_surface_destroy(static_cast<cairo_surface_t*>(p)); });
}

void paintReview(cairo_t* cr, PangoAttrShape* attr, gboolean path, gpointer) {
    if (path || !attr->data)
        return;
    auto* surface = static_cast<cairo_surface_t*>(attr->data);
    double x, y;
    cairo_get_current_point(cr, &x, &y);
    const auto& rect = attr->logical_rect;
    cairo_save(cr);
    cairo_translate(cr, x, y + double(rect.y) / PANGO_SCALE);
    cairo_scale(cr, double(rect.width) / PANGO_SCALE / cairo_image_surface_get_width(surface),
                double(rect.height) / PANGO_SCALE / cairo_image_surface_get_height(surface));
    cairo_set_source_surface(cr, surface, 0, 0);
    cairo_paint(cr);
    cairo_restore(cr);
}

class PageWriter {
    std::unique_ptr<cairo_surface_t, decltype(&cairo_surface_destroy)> surface_;
    std::unique_ptr<cairo_t, decltype(&cairo_destroy)> context_;
    std::unique_ptr<PangoLayout, decltype(&g_object_unref)> layout_;
    bool notes_;
    int page_ = 0;
    double y_ = 0;

    void prepare(const std::string& text, double size, bool bold, double indent = 0) {
        auto* layout = layout_.get();
        auto* font = pango_font_description_new();
        pango_font_description_set_family(font, "DejaVu Sans");
        pango_font_description_set_absolute_size(font, size * PANGO_SCALE);
        pango_font_description_set_weight(font, bold ? PANGO_WEIGHT_BOLD : PANGO_WEIGHT_NORMAL);
        pango_layout_set_font_description(layout, font);
        pango_font_description_free(font);
        pango_layout_set_width(layout, (width - 2 * margin - indent) * PANGO_SCALE);
        pango_layout_set_wrap(layout, PANGO_WRAP_WORD_CHAR);
        pango_layout_set_attributes(layout, nullptr);
        pango_layout_set_text(layout, text.c_str(), -1);
    }

    void label(const std::string& text, double x, double y) {
        prepare(text, 9, true);
        accent(context_.get());
        cairo_move_to(context_.get(), x, y);
        pango_cairo_show_layout(context_.get(), layout_.get());
    }

    void newPage() {
        auto* cr = context_.get();
        if (page_++) {
            cairo_show_page(cr);
        }
        y_ = margin;
        if (notes_) {
            // Tiny ruled-page mark, and running furniture outside the text area.
            accent(cr);
            cairo_set_line_width(cr, 1.2);
            cairo_rectangle(cr, margin + 1, 29, 12, 15);
            cairo_stroke(cr);
            for (int i = 0; i < 3; i++) {
                cairo_rectangle(cr, margin + 3.5, 33 + 3 * i, i == 2 ? 4 : 7, 1);
                cairo_fill(cr);
            }
            label("LECTURE2PDF", margin + 22, 31);
            label("КОНСПЕКТ", width - margin - 57, 31);
            rule(cr, margin, 56, width - 2 * margin);
            rule(cr, margin, height - 42, width - 2 * margin);
            label(std::to_string(page_), width - margin - 13, height - 31);
            y_ = 75;
        }
    }

  public:
    PageWriter(const std::filesystem::path& path, bool notes)
        : surface_(cairo_pdf_surface_create(path.string().c_str(), width, height), cairo_surface_destroy),
          context_(cairo_create(surface_.get()), cairo_destroy),
          layout_(pango_cairo_create_layout(context_.get()), g_object_unref), notes_(notes) {
        pango_cairo_context_set_shape_renderer(pango_layout_get_context(layout_.get()), paintReview, nullptr,
                                               nullptr);
    }

    void startSlide(std::size_t number) {
        if (!notes_ || !page_ || y_ + 166 > bottom) {
            newPage();
        } else {
            y_ += 19;
        }
        if (notes_) {
            auto* cr = context_.get();
            accent(cr);
            cairo_rectangle(cr, margin, y_ + 1, 3, 11);
            cairo_fill(cr);
            label("СЛАЙД " + std::to_string(number), margin + 10, y_);
            if (number > 1)
                rule(cr, margin + 86, y_ + 7, width - 2 * margin - 86);
            y_ += 23;
        }
    }

    void paragraph(const std::string& text, bool heading = false, bool bullet = false,
                   PangoAttrList* attrs = nullptr, bool display = false, bool itemTitle = false) {
        const double size = heading ? titleSize : display ? equationSize : bodySize;
        const double indent = bullet ? 18 : 0;
        prepare(text, size, heading || itemTitle, display ? 30 : indent);
        pango_layout_set_attributes(layout_.get(), attrs);
        // Page headers reuse layout_, so keep the wrapped lines alive across page breaks.
        std::unique_ptr<PangoLayout, decltype(&g_object_unref)> body(pango_layout_copy(layout_.get()),
                                                                     g_object_unref);
        if (heading || itemTitle || display) {
            int h = 0;
            pango_layout_get_size(body.get(), nullptr, &h);
            const double required =
                double(h) / PANGO_SCALE + 4 * pango_layout_get_line_count(body.get()) + 34;
            if (y_ + required > bottom && y_ > 100)
                newPage();
        }
        if (display)
            y_ += 4;
        bool first = true;
        for (auto* it = pango_layout_get_lines_readonly(body.get()); it; it = it->next) {
            auto* line = static_cast<PangoLayoutLine*>(it->data);
            PangoRectangle bounds;
            pango_layout_line_get_extents(line, nullptr, &bounds);
            const double advance = bounds.height / double(PANGO_SCALE) + (display ? 24 : heading ? 3 : 5);
            if (y_ + advance > bottom) {
                newPage();
            }
            if (first && bullet) {
                label("•", margin + 2, y_ + 2);
            }
            first = false;
            auto* cr = context_.get();
            if (display) {
                cairo_set_source_rgb(cr, .943, .969, .963);
                cairo_rectangle(cr, margin, y_, width - 2 * margin, advance);
                cairo_fill(cr);
                accent(cr);
                cairo_rectangle(cr, margin, y_, 2.5, advance);
                cairo_fill(cr);
            }
            cairo_set_source_rgb(cr, 0.10, 0.145, 0.16);
            cairo_move_to(cr, display ? (width - bounds.width / double(PANGO_SCALE)) / 2 : margin + indent,
                          y_ + (display ? 12 : 0) - bounds.y / double(PANGO_SCALE));
            pango_cairo_show_layout_line(cr, line);
            y_ += advance;
        }
        y_ += heading || display ? 11 : itemTitle ? 2 : 6;
    }

    void block(const OcrBlock& b, size_t slide) {
        std::unique_ptr<PangoAttrList, decltype(&pango_attr_list_unref)> attrs(pango_attr_list_new(),
                                                                               pango_attr_list_unref);
        const bool heading = notes_ && b.kind == BlockKind::Heading;
        const bool display = notes_ && b.kind == BlockKind::DisplayMath;
        const bool bullet = notes_ && b.kind == BlockKind::Item && b.words.front().text == "•";
        const double size = heading ? titleSize : display ? equationSize : bodySize;
        std::string text;
        auto style = [&](PangoAttribute* a, guint start) {
            a->start_index = start;
            a->end_index = text.size();
            pango_attr_list_insert(attrs.get(), a);
        };
        for (size_t i = bullet ? 1 : 0; i < b.words.size(); ++i) {
            const auto& w = b.words[i];
            if (!text.empty())
                text += ' ';
            if (w.kind == WordKind::Review) {
                auto* shape = notes_ && !w.crop.empty() ? reviewShape(w.crop, size) : nullptr;
                if (shape) {
                    const auto start = text.size();
                    text += "\uFFFC";
                    style(shape, start);
                    if (w.cropIncludesSuffix)
                        continue;
                } else
                    text += "[Формула на слайде " + std::to_string(slide) + " требует сверки]";
            } else {
                const auto mathStart = text.size();
                text += w.text;
                if (notes_ && w.kind == WordKind::Formula) {
                    style(pango_attr_family_new("DejaVu Serif"), mathStart);
                    // Italicise Latin variables, keeping operators and numerals upright.
                    for (size_t j = mathStart; j < text.size(); ++j) {
                        if (text[j] >= 'a' && text[j] <= 'z') {
                            auto* italic = pango_attr_style_new(PANGO_STYLE_ITALIC);
                            italic->start_index = j;
                            italic->end_index = j + 1;
                            pango_attr_list_insert(attrs.get(), italic);
                        }
                    }
                }
                if (!w.exponent.empty()) {
                    if (notes_) {
                        const auto start = text.size();
                        text += w.exponent;
                        style(pango_attr_family_new("DejaVu Serif"), start);
                        if (w.exponent.find_first_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos)
                            style(pango_attr_style_new(PANGO_STYLE_ITALIC), start);
                        style(pango_attr_rise_new((w.subscript ? -.22 : .45) * size * PANGO_SCALE), start);
                        style(pango_attr_scale_new(.72), start);
                    } else
                        text += (w.subscript ? "_{" : "^{") + w.exponent + "}";
                }
                if (notes_ && w.kind == WordKind::Formula) {
                    style(pango_attr_allow_breaks_new(false), mathStart);
                }
            }
            text += w.suffix;
        }
        const bool numbered = notes_ && b.kind == BlockKind::Item && !bullet && !text.empty() &&
                              text.size() < 160 && text.back() == ':';
        if (numbered) {
            auto* color = pango_attr_foreground_new(3277, 22937, 20971);
            color->start_index = 0;
            color->end_index = b.words.front().text.size();
            pango_attr_list_insert(attrs.get(), color);
        }
        paragraph(text, heading, bullet, attrs.get(), display, numbered);
    }

    void finish() {
        cairo_show_page(context_.get());
        cairo_surface_finish(surface_.get());
        if (cairo_status(context_.get()) != CAIRO_STATUS_SUCCESS ||
            cairo_surface_status(surface_.get()) != CAIRO_STATUS_SUCCESS) {
            throw std::runtime_error("Could not write text PDF");
        }
    }
};

std::string trim(const std::string& line) {
    const auto first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) {
        return {};
    }
    return line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
}

void writeNotes(PageWriter& writer, const std::string& text) {
    std::istringstream input(text);
    std::string line, paragraph;
    bool first = true;
    const auto flush = [&] {
        if (!paragraph.empty()) {
            writer.paragraph(paragraph);
            paragraph.clear();
        }
    };
    while (std::getline(input, line)) {
        line = trim(line);
        if (line.empty()) {
            flush();
            continue;
        }
        const auto marker = line.find(' ');
        const auto prefix = line.substr(0, marker);
        const bool bullet = marker != std::string::npos && (prefix == "-" || prefix == "–" || prefix == "•" ||
                                                            prefix == "*" || prefix == "▪");
        const auto digitEnd = line.find_first_not_of("0123456789");
        const bool numbered = digitEnd > 0 && digitEnd < 5 &&
                              (line[digitEnd] == '.' || line[digitEnd] == ')') && marker == digitEnd + 1;
        if (bullet || numbered) {
            flush();
            writer.paragraph(bullet ? trim(line.substr(marker + 1)) : line, false, bullet);
        } else if (first && g_utf8_strlen(line.c_str(), -1) <= 90) {
            writer.paragraph(line, true);
        } else {
            if (!paragraph.empty()) {
                paragraph += ' ';
            }
            paragraph += line;
        }
        first = false;
    }
    flush();
}

} // namespace

void TextPdfBackend::write(const Document& document, const std::filesystem::path& outputPdf) {
    const bool notes = layout_ == Layout::Notes;
    PageWriter writer(outputPdf, notes);
    bool hasText = false;
    std::size_t number = 0;
    std::string previousTitle;
    for (const auto& slide : document.slides()) {
        auto lastTitle = std::exchange(previousTitle, {});
        auto result = ocr_.recognize(slide.imagePath());
        writer.startSlide(++number);
        if (result.text.find_first_not_of(" \t\r\n\f") == std::string::npos) {
            writer.paragraph("[Текст на слайде не распознан]");
            continue;
        }
        hasText = true;
        if (!result.blocks.empty()) {
            auto& blocks = result.blocks;
            if (notes && blocks.front().kind == BlockKind::Heading)
                previousTitle = blockText(blocks.front());
            for (size_t i = 0; i < blocks.size(); ++i) {
                auto& b = blocks[i];
                if (b.words.empty() ||
                    (i == 0 && blocks.size() > 1 && !lastTitle.empty() && previousTitle == lastTitle))
                    continue;
                while (notes && (b.kind == BlockKind::Body || b.kind == BlockKind::Item) &&
                       i + 1 < blocks.size() && blocks[i + 1].kind == BlockKind::Body &&
                       blocks[i + 1].column == b.column) {
                    const auto& last = b.words.back().bounds;
                    if (blocks[i + 1].words.empty())
                        break;
                    const auto& next = blocks[i + 1].words.front().bounds;
                    if (next.y - last.y - last.height > 1.2 * std::max(last.height, next.height))
                        break;
                    const auto line = blockText(b);
                    if (line.empty() || line.find_last_of(".:!?;") == line.size() - 1)
                        break;
                    auto& more = blocks[++i].words;
                    b.words.insert(b.words.end(), more.begin(), more.end());
                }
                writer.block(b, number);
            }
        } else if (notes) {
            writeNotes(writer, result.text);
        } else {
            std::istringstream input(result.text);
            std::string line;
            while (std::getline(input, line)) {
                writer.paragraph(line);
            }
        }
    }
    if (!hasText) {
        throw NoRecognizedText();
    }
    writer.finish();
}

} // namespace lecture2pdf
