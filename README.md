<h1 align="center">Lecture2PDF</h1>

<p align="center">
  <strong>Конспект с поиском по фотографиям лекции</strong><br>
  Отправьте слайды в Telegram и получите один PDF с текстом на русском и английском языках.
</p>

<p align="center">
  <a href="https://github.com/NonStopped2/ppois_project/actions/workflows/build.yml"><img alt="Сборка и тесты основной ветки" src="https://github.com/NonStopped2/ppois_project/actions/workflows/build.yml/badge.svg?branch=main"></a>
  <a href="https://t.me/Lecture2PDF_bot"><img alt="Открыть Lecture2PDF в Telegram" src="https://img.shields.io/badge/Telegram-%D0%9E%D1%82%D0%BA%D1%80%D1%8B%D1%82%D1%8C_%D0%B1%D0%BE%D1%82%D0%B0-168ACD?logo=telegram&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="#start">Попробовать</a> ·
  <a href="#modes">Режимы PDF</a> ·
  <a href="#architecture">Архитектура</a> ·
  <a href="#quality">Результаты</a> ·
  <a href="#build">Сборка</a>
</p>

## Пять снимков лекции на трёх листах PDF

В этом примере бот собрал конспект по численным методам. На первом листе можно найти слово «погрешности», выделить определение и сверить формулу с фотографией.

<table>
  <tr>
    <th width="38%">Переписка в Telegram</th>
    <th width="62%">Первый лист конспекта</th>
  </tr>
  <tr>
    <td valign="middle">
      <img width="100%" src="docs/images/new-lecture.png" alt="Команда /new открывает лекцию"><br>
      <img width="100%" src="docs/images/album.png" alt="Пять фотографий проектора, снятых под углом"><br>
      <img width="100%" src="docs/images/result.png" alt="После /generate бот присылает Lecture-notes.pdf">
    </td>
    <td valign="middle">
      <img width="100%" src="docs/images/definition.png" alt="Первый слайд с определением абсолютной погрешности и формулой модуля разности"><br><br>
      <img width="100%" src="docs/images/bound.png" alt="Второй слайд с оценкой абсолютной погрешности сверху">
    </td>
  </tr>
</table>

<a id="start"></a>
## Как собрать свою лекцию

<a href="https://t.me/Lecture2PDF_bot"><img align="right" width="136" src="docs/images/bot-qr.png" alt="QR-код для открытия @Lecture2PDF_bot"></a>

1. Откройте [@Lecture2PDF_bot](https://t.me/Lecture2PDF_bot) и отправьте `/new`.
2. Пришлите фотографии по порядку. Для мелких индексов и дробей лучше отправить JPEG или PNG **файлом без сжатия**. Лимит на снимок составляет 20 МБ и 24 Мп.
3. Проверьте число страниц командой `/status`. Отправьте `/generate` и выберите режим. Бот вернёт PDF в тот же чат.

<br clear="right">

<a id="modes"></a>
## Какой режим выбрать

| Режим | Когда пригодится | Что попадёт в PDF |
| --- | --- | --- |
| **Оригинал** | Нужно сохранить схемы и таблицы | Цветные снимки после обработки со скрытым текстом для поиска |
| **Только текст** | Нужно скопировать материал | Печатный текст без фотографий. Каждый слайд начинается с новой страницы |
| **Конспект** | Хочется читать с телефона или распечатать лекцию | Заголовки, списки и формулы. На листе A4 могут поместиться несколько слайдов |

«Конспект» сохраняет содержание лекции без пересказа. Если бот сомневается в формуле, он по возможности вставляет фрагмент фотографии. В режиме «Только текст» вместо вырезки появляется пометка о сверке.

<details>
<summary><strong>Команды, порядок страниц и повторная отправка</strong></summary>

| Команда | Действие |
| --- | --- |
| `/start`, `/help` | Посмотреть подсказку |
| `/new` | Начать лекцию |
| `/status` | Узнать число страниц |
| `/move 3 1` | Переместить третью страницу на первое место |
| `/remove 2` | Удалить вторую страницу |
| `/generate` | Выбрать режим PDF или повторить отправку |
| `/cancel` | Закрыть лекцию и очистить временные файлы |

Нумерация начинается с единицы. После правок снова вызовите `/generate`. Работает только последнее меню. Если отправка прервалась и страницы не менялись, бот повторно отправит готовый файл. Если текст не удалось прочитать ни на одном снимке, попробуйте режим «Оригинал».

В каждом чате у пользователя своя лекция. В группе режим выбирает автор, а файл видят все участники. Сессия завершается после успешной отправки, отмены или перезапуска бота.

</details>

<a id="architecture"></a>
## Как устроен бот

Ядро на **C++** управляет сессиями, порядком страниц и сборкой PDF. [Процесс на Python](tools/ocr_worker.py) запускает дополнительные модели распознавания локально.

```mermaid
flowchart TD
    A[TelegramBot] --> B[DocumentService]
    B --> C[Document и Slide]
    B --> D[FileStorage]
    B --> E[PdfGenerator]
    E --> F{IPdfBackend}
    F -->|Оригинал| G[TesseractPdfBackend]
    F -->|Только текст или Конспект| H[TextPdfBackend]
```

[DocumentService](src/document/DocumentService.cpp) хранит страницы в заданном порядке и управляет [временными файлами](src/storage/FileStorage.cpp). [PdfGenerator](src/pdf/PdfGenerator.cpp) работает через общий интерфейс [IPdfBackend](include/pdf/IPdfBackend.h). Так бот меняет способ вёрстки без изменений в логике документа.

<details>
<summary><strong>Как бот выравнивает кадр, читает текст и проверяет формулы</strong></summary>

1. **Подготовка снимка.** [OpenCV](src/processing/ImageProcessor.cpp) ищет углы слайда и исправляет перспективу. Если за рамкой остаётся много деталей, бот сохраняет весь кадр, чтобы не потерять заголовок или подпись.
2. **Текст.** [Tesseract](src/ocr/TesseractOcrEngine.cpp) читает русский и английский текст. В текстовых режимах [анализатор страницы](src/ocr/PageAnalysis.cpp) перепроверяет сомнительные строки с помощью PP-OCRv5, если модель подключена.
3. **Поиск формул.** [SlideRegions](src/ocr/SlideRegions.cpp) учитывает положение числителя и знаменателя. Дополнительный детектор [Pix2Text MFD 1.5](THIRD_PARTY_NOTICES.md) ищет области с формулами. Веса загружаются отдельно. Без MFD остаётся геометрический поиск.
4. **Чтение выражений.** Pix2Text и RapidLaTeXOCR помогают прочитать формулы. [FormulaRecognizer](src/ocr/FormulaRecognizer.cpp) сверяет знаки и их расположение. При лимите 120 секунд на слайд Pix2Text первой читает новые выражения, при меньшем лимите помогает разрешить расхождения.
5. **Вёрстка.** Для [оригинала](src/pdf/TesseractPdfBackend.cpp) Tesseract добавляет текстовый слой. В [текстовых режимах](src/pdf/TextPdfBackend.cpp) Pango и Cairo размещают материал на листах A4. MathJax набирает подтверждённые отдельные формулы.

[Настройка моделей](docs/build.md#гибридное-распознавание) · [Включение и откат MFD](docs/build.md#подключение-mfd-в-службе-systemd) · [Схема классов](docs/PRESENTATION.md)

</details>

<a id="quality"></a>
## Проверка на 91 фотографии

Мы сравнили две версии бота через Telegram. Для слов проверяли совпадение в нужном порядке, для формул учитывали только целые выражения в текстовом слое PDF.

| Проверка | До | После |
| --- | ---: | ---: |
| Контрольные слова | 2144 из 2177 | **2152 из 2177** |
| Формулы на 52 прежних снимках | 87 из 87 | **87 из 87** |
| Формулы на 39 новых снимках | 16 из 55 | **17 из 55** |
| Время с пересылкой | 69 мин 09 с | **54 мин 56 с** |

На новых снимках ещё 23 выражения сохранились в виде вырезок или сочетания текста и изображения. Скрипт пропустил четыре записи. Шесть формул сохранились частично, в пяти обнаружились ошибки.

> **Сверяйте сложные формулы с фотографией.** При распознавании могут потеряться индексы, дробная черта или знак неравенства. Если бот не обнаружил выражение, вырезки тоже может не быть.

[Методика и ограничения](docs/TELEGRAM-ARCHIVE4.md) · [Сравнение с MFD и без него](docs/TELEGRAM-MFD.md) · [Проверка целых выражений](tests/equation_benchmark.py)

<a id="build"></a>
## Сборка и тестирование

Для запуска **тестов ядра** нужны CMake 3.20+, Git и компилятор с поддержкой C++17. GoogleTest подключается при сборке.

```sh
git clone https://github.com/NonStopped2/ppois_project.git
cd ppois_project
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --config Debug --parallel 2
ctest --test-dir build -C Debug --output-on-failure
```

Для [запуска Telegram-бота](docs/build.md#telegram-бот) нужны C++20, TgBot, OpenCV 4, Tesseract с языками `rus` и `eng`, Leptonica, Pango и Cairo. Передайте токен через переменную окружения `TELEGRAM_BOT_TOKEN`.

[GitHub Actions](.github/workflows/build.yml) проверяет ядро на Linux, Windows и macOS. Отдельная задача на Linux проверяет OpenCV, OCR и PDF через Poppler.

[Инструкция по сборке](docs/build.md) · [Диагностика OCR](docs/build.md#диагностика-распознавания) · [Пример работы с документом](docs/arseniy-modules.md)

## Команда

| Участник | Часть проекта |
| --- | --- |
| Андрей | [Telegram Bot API, приём фотографий и команды](src/TelegramBot.cpp) |
| Егор | [Обработка снимков, коррекция перспективы и OCR](docs/egor-ocr.md) |
| Арсений | [Документы, временное хранилище, генерация PDF и интеграция](docs/arseniy-modules.md) |

[Проект в Notion](https://app.notion.com/p/412c344802ad8078b966e1aaaa59653d) · [Сценарий демонстрации](docs/PRESENTATION.md) · [Сторонние компоненты](THIRD_PARTY_NOTICES.md)
