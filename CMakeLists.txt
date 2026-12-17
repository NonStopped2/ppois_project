cmake_minimum_required(VERSION 3.20)
project(Lecture2PDF VERSION 0.1.0 LANGUAGES CXX)

add_library(lecture2pdf
    src/document/Slide.cpp
    src/document/Document.cpp
    src/storage/FileStorage.cpp
    src/pdf/PdfGenerator.cpp
    src/document/DocumentService.cpp
)
add_library(lecture2pdf::core ALIAS lecture2pdf)
target_compile_features(lecture2pdf PUBLIC cxx_std_17)
target_include_directories(lecture2pdf PUBLIC include)
if(MSVC)
    target_compile_options(lecture2pdf PRIVATE /W4 /utf-8)
else()
    target_compile_options(lecture2pdf PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(LECTURE2PDF_WITH_TESSERACT "Build OpenCV preprocessing, OCR and the PDF demo" OFF)
if(LECTURE2PDF_WITH_TESSERACT)
    find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(TESSERACT REQUIRED IMPORTED_TARGET tesseract)
    pkg_check_modules(PANGO REQUIRED IMPORTED_TARGET pangocairo)
    pkg_check_modules(LEPTONICA REQUIRED IMPORTED_TARGET lept)

    add_library(lecture2pdf_processing src/processing/ImageProcessor.cpp)
    target_compile_features(lecture2pdf_processing PUBLIC cxx_std_17)
    target_include_directories(lecture2pdf_processing PUBLIC include)
    target_link_libraries(lecture2pdf_processing PUBLIC opencv_core PRIVATE opencv_imgproc opencv_imgcodecs)

    set(LECTURE2PDF_FONT_ROOT "/usr/share" CACHE PATH "Local font root for optional formula templates")
    find_package(Python3 QUIET COMPONENTS Interpreter)
    set(samples "${CMAKE_CURRENT_BINARY_DIR}/math_samples.inc")
    if(Python3_Interpreter_FOUND)
        add_custom_command(OUTPUT "${samples}"
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_atlas.py"
                    "${LECTURE2PDF_FONT_ROOT}" "${samples}"
            DEPENDS tools/make_atlas.py VERBATIM)
    else()
        file(WRITE "${samples}" "")
    endif()

    add_library(lecture2pdf_tesseract
        "${samples}"
        src/ocr/LocalModels.cpp
        src/ocr/DetectedFormulas.cpp
        src/ocr/SlideRegions.cpp
        src/ocr/FormulaRecognizer.cpp
        src/ocr/PageAnalysis.cpp
        src/ocr/TesseractOcrEngine.cpp
        src/pdf/TextPdfBackend.cpp
        src/pdf/TesseractPdfBackend.cpp)
    target_include_directories(lecture2pdf_tesseract PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(lecture2pdf_tesseract
        PUBLIC lecture2pdf lecture2pdf_processing PkgConfig::TESSERACT
        PRIVATE opencv_imgproc PkgConfig::PANGO)
    add_executable(lecture2pdf_inspect examples/ocr_inspect.cpp)
    target_link_libraries(lecture2pdf_inspect PRIVATE lecture2pdf_tesseract opencv_imgproc opencv_imgcodecs)
    add_executable(lecture2pdf_pdf_demo examples/pdf_demo.cpp)
    target_link_libraries(lecture2pdf_pdf_demo PRIVATE lecture2pdf_tesseract PkgConfig::LEPTONICA)
endif()

option(LECTURE2PDF_WITH_TELEGRAM "Build the Telegram bot" OFF)
if(LECTURE2PDF_WITH_TELEGRAM)
    if(NOT TARGET lecture2pdf_tesseract)
        message(FATAL_ERROR "The Telegram bot requires LECTURE2PDF_WITH_TESSERACT=ON")
    endif()
    find_package(TgBot CONFIG REQUIRED)
    add_library(lecture2pdf_bot src/TelegramBot.cpp)
    target_compile_features(lecture2pdf_bot PUBLIC cxx_std_20)
    target_include_directories(lecture2pdf_bot PUBLIC include)
    target_link_libraries(lecture2pdf_bot PUBLIC TgBot::TgBot
        PRIVATE lecture2pdf_tesseract PkgConfig::LEPTONICA opencv_imgcodecs)
    add_executable(telegram_bot src/main.cpp)
    target_link_libraries(telegram_bot PRIVATE lecture2pdf_bot)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(GTest CONFIG QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_Declare(googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            # GoogleTest v1.15.2, pinned to an immutable revision.
            GIT_TAG b514bdc898e2951020cbdca1304b75f5950d1f59
        )
        FetchContent_MakeAvailable(googletest)
    endif()
    add_executable(lecture2pdf_tests
        tests/DocumentTest.cpp tests/FileStorageTest.cpp tests/PdfGeneratorTest.cpp
        tests/DocumentServiceTest.cpp)
    target_link_libraries(lecture2pdf_tests PRIVATE lecture2pdf GTest::gtest_main)
    if(MSVC)
        target_compile_options(lecture2pdf_tests PRIVATE /utf-8)
    endif()
    include(GoogleTest)
    gtest_discover_tests(lecture2pdf_tests)

    if(TARGET lecture2pdf_bot)
        add_executable(telegram_bot_tests tests/TelegramBotTest.cpp)
        target_link_libraries(telegram_bot_tests PRIVATE lecture2pdf_bot GTest::gtest_main
            opencv_imgcodecs opencv_imgproc)
        gtest_discover_tests(telegram_bot_tests PROPERTIES TIMEOUT 45)
    endif()

    if(TARGET lecture2pdf_processing)
        add_executable(lecture2pdf_processing_tests tests/ImageProcessorTest.cpp)
        target_link_libraries(lecture2pdf_processing_tests PRIVATE
            lecture2pdf_processing lecture2pdf opencv_imgproc GTest::gtest_main)
        gtest_discover_tests(lecture2pdf_processing_tests)

        add_executable(lecture2pdf_ocr_tests tests/TesseractOcrEngineTest.cpp tests/PageAnalysisTest.cpp)
        target_link_libraries(lecture2pdf_ocr_tests PRIVATE
            lecture2pdf_tesseract opencv_imgproc opencv_imgcodecs GTest::gtest_main)
        if(Python3_Interpreter_FOUND)
            set(math_fixture "${CMAKE_CURRENT_BINARY_DIR}/comparisons.png")
            add_custom_command(OUTPUT "${math_fixture}"
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/math_fixture.py"
                        "${LECTURE2PDF_FONT_ROOT}" "${samples}" "${math_fixture}"
                DEPENDS tests/math_fixture.py "${samples}" VERBATIM)
            target_sources(lecture2pdf_ocr_tests PRIVATE "${math_fixture}")
            target_compile_definitions(lecture2pdf_ocr_tests PRIVATE MATH_FIXTURE="${math_fixture}")
        endif()
        gtest_discover_tests(lecture2pdf_ocr_tests)
    endif()
endif()
