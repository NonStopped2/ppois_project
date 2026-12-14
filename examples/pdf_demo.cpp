#include "document/DocumentService.h"
#include "ocr/TesseractOcrEngine.h"
#include "pdf/TesseractPdfBackend.h"
#include "pdf/TextPdfBackend.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char* argv[]) {
    const std::string option = argc > 1 ? argv[1] : "";
    const bool text = option == "--text" || option == "--notes";
    const int output = text ? 2 : 1;
    if (argc < output + 2) {
        std::cerr << "Usage: lecture2pdf_pdf_demo [--text|--notes] output.pdf image1 [image2 ...]\n";
        return 1;
    }
    try {
        const auto destination = std::filesystem::absolute(std::filesystem::u8path(argv[output]));
        if (destination.extension() != ".pdf" ||
            std::filesystem::exists(std::filesystem::symlink_status(destination))) {
            throw std::invalid_argument("Need a new output filename ending in .pdf");
        }
        lecture2pdf::TesseractOcrEngine engine;
        lecture2pdf::TesseractPdfBackend backend(engine);
        // Same filesystem as the destination, so the exclusive export can use a
        // hard link. The service owns all copies until this scope ends.
        lecture2pdf::DocumentService service(backend, "Lecture2PDF", destination.parent_path());
        for (int index = output + 1; index < argc; ++index) {
            service.addPage(std::filesystem::u8path(argv[index]));
        }
        using Layout = lecture2pdf::TextPdfBackend::Layout;
        lecture2pdf::TextPdfBackend typed(engine, option == "--notes" ? Layout::Notes : Layout::Plain);
        const auto localPdf = text ? service.generatePdf(typed) : service.generatePdf();
        std::filesystem::create_hard_link(localPdf, destination);
        std::cout << "Created " << argv[output] << " (" << service.pageCount() << " slides)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
