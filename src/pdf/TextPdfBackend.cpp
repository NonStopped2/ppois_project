#include "pdf/TextPdfBackend.h"

#include <cairo-pdf.h>
#include <pango/pangocairo.h>

#include <algorithm>
#include <memory>
#include <sstream>
#include <string>

namespace lecture2pdf {
namespace {

// A4, in PDF points. Use a single text layout for measuring and painting.
constexpr double width = 595.28;
constexpr double height = 841.89;
constexpr double margin = 52;
constexpr double bottom = height - margin;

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
        pango_layout_set_text(layout, text.c_str(), -1);
    }

    void label(const std::string& text, double x, double y) {
        prepare(text, 9.5, true);
        cairo_set_source_rgb(context_.get(), 0.12, 0.32, 0.56);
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
            label("LECTURE2PDF   /   КОНСПЕКТ", margin, 32);
            label(std::to_string(page_), width - margin - 24, 32);
            cairo_set_source_rgb(cr, 0.76, 0.83, 0.91);
            cairo_rectangle(cr, margin, 53, width - 2 * margin, 1);
            cairo_fill(cr);
            y_ = 75;
        }
    }

public:
    PageWriter(const std::filesystem::path& path, bool notes)
        : surface_(cairo_pdf_surface_create(path.string().c_str(), width, height), cairo_surface_destroy),
          context_(cairo_create(surface_.get()), cairo_destroy),
          layout_(pango_cairo_create_layout(context_.get()), g_object_unref), notes_(notes) {}

    void startSlide(std::size_t number) {
        if (!notes_ || !page_ || y_ + 110 > bottom) {
            newPage();
        } else {
            y_ += 21;
        }
        if (notes_) {
            label("СЛАЙД   " + std::to_string(number), margin, y_);
            y_ += 20;
        }
    }

    void paragraph(const std::string& text, bool heading = false, bool bullet = false) {
        const double size = heading ? 18 : 12.5;
        const double indent = bullet ? 18 : 0;
        prepare(text, size, heading, indent);
        // Page headers reuse layout_, so keep the wrapped lines alive across page breaks.
        std::unique_ptr<PangoLayout, decltype(&g_object_unref)> body(
            pango_layout_copy(layout_.get()), g_object_unref);
        bool first = true;
        for (auto* it = pango_layout_get_lines_readonly(body.get()); it; it = it->next) {
            auto* line = static_cast<PangoLayoutLine*>(it->data);
            PangoRectangle bounds;
            pango_layout_line_get_extents(line, nullptr, &bounds);
            const double advance = bounds.height / double(PANGO_SCALE) + 4;
            if (y_ + advance > bottom) {
                newPage();
            }
            if (first && bullet) {
                label("•", margin + 2, y_ + 2);
            }
            first = false;
            auto* cr = context_.get();
            cairo_set_source_rgb(cr, 0.09, 0.13, 0.19);
            cairo_move_to(cr, margin + indent, y_ - bounds.y / double(PANGO_SCALE));
            pango_cairo_show_layout_line(cr, line);
            y_ += advance;
        }
        y_ += heading ? 9 : 5;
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
        const bool bullet = marker != std::string::npos &&
            (prefix == "-" || prefix == "–" || prefix == "•" || prefix == "*" || prefix == "▪");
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
    for (const auto& slide : document.slides()) {
        auto result = ocr_.recognize(slide.imagePath());
        writer.startSlide(++number);
        if (result.text.find_first_not_of(" \t\r\n\f") == std::string::npos) {
            writer.paragraph("[Текст на слайде не распознан]");
            continue;
        }
        hasText = true;
        if (notes) {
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
