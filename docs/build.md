# Сборка и проверка Lecture2PDF

## Core: Linux, Windows, macOS

Нужны Git, CMake >= 3.20, компилятор с C++17. GoogleTest v1.15.2
подключается из установленного CMake-пакета либо скачивается на фиксированном
коммите при первой конфигурации (нужен интернет). Tesseract для core не нужен.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --config Debug --parallel 2
ctest --test-dir build -C Debug --output-on-failure
```

На Windows команды выполнять из Developer PowerShell с установленным Visual
Studio Build Tools и компонентом Desktop development with C++. В Linux обычно
достаточно пакетов build-essential, cmake, git. На macOS — Command Line Tools и CMake.

Для сборки только библиотеки без загрузки GoogleTest: `-DBUILD_TESTING=OFF`.
Для гарантированного отключения ранее включённого адаптера добавьте
`-DLECTURE2PDF_WITH_TESSERACT=OFF` или используйте новый каталог сборки.

## Предобработка OpenCV, OCR и PDF

macOS:

```sh
brew install cmake pkg-config opencv tesseract tesseract-lang poppler pango cairo
```

Ubuntu / Debian:

```sh
sudo apt install build-essential cmake git pkg-config libopencv-dev libpango1.0-dev fonts-dejavu-core fonts-lmodern fonts-liberation2 python3-pil libtesseract-dev libleptonica-dev tesseract-ocr-eng tesseract-ocr-rus poppler-utils
```

```sh
tesseract --list-langs
cmake -S . -B build-pdf -DLECTURE2PDF_WITH_TESSERACT=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-pdf --parallel 2
ctest --test-dir build-pdf --output-on-failure
./build-pdf/lecture2pdf_pdf_demo lecture.pdf slide1.jpg slide2.jpg
./build-pdf/lecture2pdf_pdf_demo --text text.pdf slide1.jpg slide2.jpg
./build-pdf/lecture2pdf_pdf_demo --notes notes.pdf slide1.jpg slide2.jpg
```

Для распознавания текста на неоднородном фоне используйте Tesseract 5.
Бот включает локальную бинаризацию по методу Сауволы. Более ранние версии
Tesseract могут оставить стандартный способ обработки и пропустить текст
на серой заливке. Нужны языки rus и eng и файл pdf.ttf в tessdata. При необходимости
задайте TESSDATA_PREFIX равным каталогу tessdata вашей установки.
CLI использует тот же OpenCV/OCR-конвейер, что и бот, и вызывает
DocumentService для импорта страниц и генерации. Затем CLI сохраняет отдельную
ссылку на результат по указанному пути до очистки временного хранилища.

Нативная Windows-сборка PDF-адаптера пока не настроена: он использует pkg-config
и узкосимвольный файловый API Tesseract/Leptonica. Для эксперимента используйте WSL.
Core не зависит от этого ограничения.

## Диагностика распознавания

Для генерации шаблонов при сборке нужны Python 3 с Pillow (от 9.1) и семейства
Latin Modern, Latin Modern Math, Liberation Serif и DejaVu Sans. На Linux корень
по умолчанию `/usr/share`. На macOS передайте CMake
`-DLECTURE2PDF_FONT_ROOT=/path/to/share -DPython3_EXECUTABLE=/path/to/python3`.
Ожидаемая структура каталогов указана в [make_atlas.py](../tools/make_atlas.py).
Если шрифт или Pillow отсутствует, сборка продолжится с пустым набором шаблонов.
После установки зависимостей используйте новый каталог сборки. Проверьте, что
`math_samples.inc` непустой и тест `FindsMathEvenWithNoOcrWordsAndRestoresScale`
выполнился. Базовый режим использует только C++. Для дополнительной проверки нейросетями настройте локальный процесс по инструкции ниже.

Для приватной проверки выберите **новый** каталог вне репозитория.

```sh
export OMP_THREAD_LIMIT=1
./build-pdf/lecture2pdf_inspect --diagnose ../ocr-review slide1.jpg slide2.jpg
pdftotext -layout notes.pdf -
pdfimages -list notes.pdf
pdftoppm -r 150 -png notes.pdf ../ocr-review/render
```

Диагностика создаёт файлы с исходной расшифровкой, выровненной страницей,
версией для OCR, рамками, текстом и JSON с решениями по каждому слайду.
Координаты относятся к изображению `-page.png` после коррекции геометрии.
Файлы могут содержать личные данные. Обычная генерация не создаёт их.

Базовый проход использует PSM_AUTO. В текстовых режимах допускается до 12
дополнительных вызовов на страницу, до двух на проблемную строку. Светлые буквы
ищутся по разности с локальным фоном. Для математики используются три маски
с порогами 20, 23, 26 и сравнение компонент с шаблонами 24 × 24. На кадрах
больше 6 Мп анализ выполняется на уменьшенной странице. Проверяются простые
степени с числовым основанием и цепочки сравнений. Слитные знаки, рукопись,
дроби, таблицы и индексы могут распознаваться неверно или остаться незамеченными.
Без шаблонов пометка возможна только при наличии признаков формулы в тексте.
При копировании из «Конспекта» положение верхнего индекса может потеряться.
В «Только текст» степень записана как `12^{b}`. «Оригинал» сохраняет
полноформатный слой Tesseract без повторных локальных проходов.

### Необязательный эксперимент на CPU

[check_formulas.py](../tools/check_formulas.py) сравнивает три варианта контраста
на автоматически найденных областях. Запускайте его отдельно от бота.
Понадобятся Python 3.12 и четыре локальных файла из
[релиза RapidLaTeXOCR](https://github.com/RapidAI/RapidLaTeXOCR/releases/tag/v0.0.0)
в одном каталоге — `encoder.onnx`, `decoder.onnx`, `image_resizer.onnx`, `tokenizer.json`.
Проверяйте источник и лицензии весов перед распространением.

```sh
python3.12 -m venv ../ocr-venv
../ocr-venv/bin/python -m pip install rapid-latex-ocr==0.0.9 requests
../ocr-venv/bin/python tools/check_formulas.py ../ocr-review /path/to/models
```

Скрипт выдаёт варианты LaTeX в stdout без изменения страниц и PDF.
Он требует локальные веса, не отправляет снимки на сервер и не запускает TeX.
Сравните кандидатов с вырезками вручную. Даже одинаковые ответы могут быть ошибочны.

## Telegram-бот

Понадобятся зависимости PDF-адаптера выше, компилятор с C++20 и Conan 2.
Если профиля Conan ещё нет, один раз выполните `conan profile detect`.

```sh
conan install . --output-folder=build-bot --build=missing \
  -s build_type=Release -s compiler.cppstd=20
cmake -S . -B build-bot -DCMAKE_TOOLCHAIN_FILE=build-bot/conan_toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DLECTURE2PDF_WITH_TESSERACT=ON -DLECTURE2PDF_WITH_TELEGRAM=ON
cmake --build build-bot --target telegram_bot --parallel 2
```

Перед запуском задайте переменную окружения `TELEGRAM_BOT_TOKEN`, затем выполните
`./build-bot/telegram_bot`. В личном чате с ботом отправьте `/new`, два фото
и `/generate`. Кнопка «Оригинал» вернёт две страницы с изображениями.
«Только текст» создаст PDF без фотографий, а «Конспект» сгруппирует текст
по слайдам. Параметры `--text` и `--notes` в CLI соответствуют этим режимам.
В Telegram для каждого нового документа создайте лекцию заново. `/cancel` закрывает
лекцию и очищает файлы. Если отправка PDF не удалась, повторите `/generate`.

OCR работает синхронно. Пока формируется PDF, обработка новых обновлений ждёт.
Предобработка и коррекция перспективы запускаются по нажатию кнопки режима.

Для локальной проверки обработчиков включите тесты в уже настроенной сборке бота.

```sh
cmake -S . -B build-bot -DBUILD_TESTING=ON
cmake --build build-bot --target telegram_bot_tests --parallel 2
ctest --test-dir build-bot -R '^TelegramBot\.' --output-on-failure
```

Тестовый HTTP-клиент имитирует сбой получения обновлений и отказ при первой
отправке PDF. Тесты запускают обработчики TgBot, OpenCV, Tesseract и генератор PDF.
Для прогона нужны модели rus и eng. Запросы в Telegram не отправляются.

При временном сбое получения обновлений бот повторяет запрос через 1, 2, 4,
8, 16 и затем 30 секунд. Если Telegram указывает больший срок `retry_after`,
бот ждёт его. При перезапуске процесса открытые сессии теряются.

## Автоматическая интеграционная проверка

Дополнительно нужны Python 3, Pillow, Poppler и TTF-шрифт с кириллицей.
Pillow устанавливайте в своём Python-окружении; в Ubuntu доступен пакет python3-pil.

macOS (при наличии Pillow):

```sh
python3 tests/pdf_integration.py --binary build-pdf/lecture2pdf_pdf_demo --font '/System/Library/Fonts/Supplemental/Arial.ttf'
```

Linux:

```sh
/usr/bin/python3 tests/pdf_integration.py --binary build-pdf/lecture2pdf_pdf_demo --font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
```

Скрипт создаёт синтетические слайды во временном каталоге. Он проверяет русский
и английский текст на нужных страницах, исправление перспективы, сохранение
геометрии без чёткой рамки, поиск текста над светлой и тёмной заливкой,
внутри неё и под ней, обратный порядок страниц, запрет перезаписи
результата и очистку при сбое декодирования. Скрипт запускается отдельно от CTest.

Для визуальной проверки откройте PDF, найдите слово, выделите и скопируйте текст.
Автоматическая проверка не гарантирует идеального OCR или выравнивания выделения.

Примеры слайдов и сценарий демонстрации описаны в [документации OCR](egor-ocr.md).

## CI и фактическая проверка

GitHub Actions настроен на core для Linux, Windows и macOS, а также реальный
PDF/OCR-тест на Linux. Наличие workflow не означает, что он уже прошёл в GitHub.
Локально проверена macOS; результаты CI нужно смотреть после отправки ветки.

Каталог build и пользовательские изображения не коммитим. Примеры PDF создавайте
в build, а не в корне репозитория. Существующий результат не перезаписывается.

## Гибридное распознавание

На Linux и macOS переменная `LECTURE2PDF_OCR_HOME` должна указывать на абсолютный путь к локальному окружению. Без неё бот работает на Tesseract и OpenCV. «Оригинал» не вызывает нейросети. Бот запускает один процесс с ONNX Runtime через локальный сокет. Изображения для перепроверки остаются на той же машине. Не размещайте окружение в каталоге, который доступен для записи другим пользователям.

Подготовьте Python 3.12 и скачайте в отдельный каталог файлы из [RapidLaTeXOCR](https://github.com/RapidAI/RapidLaTeXOCR/releases/tag/v0.0.0) и [PP-OCRv5 eslav ONNX](https://huggingface.co/monkt/paddleocr-onnx/tree/main/languages/eslav). Нужны четыре файла из раздела об эксперименте и два файла `rec.onnx`, `dict.txt`. Сверьте версии через [SHA-256](../tools/models.sha256).

Пример для Linux с подготовленными весами в `/opt/lecture2pdf/ocr/models`, из корня проекта.

```sh
export LECTURE2PDF_OCR_HOME=/opt/lecture2pdf/ocr
D="$LECTURE2PDF_OCR_HOME"
SUMS="$PWD/tools/models.sha256"
(cd "$D/models" && sha256sum --check "$SUMS")
python3.12 -m venv "$D/venv"
"$D/venv/bin/python" -m pip install --no-deps rapid-latex-ocr==0.0.9
"$D/venv/bin/python" -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86 Pillow PyYAML chardet requests tqdm tokenizers onnxruntime
install -m 0644 tools/ocr_worker.py "$D/ocr_worker.py"
"$D/venv/bin/python" -IB tests/worker_test.py
export OMP_THREAD_LIMIT=1
./build-pdf/lecture2pdf_inspect --diagnose ../check-neural slide.jpg
```

В systemd задайте обе переменные через `Environment=` в отдельном файле настроек. У пользователя службы должны быть права чтения моделей и запуска Python. В журнал не выводятся распознанные строки. Для проверки используйте JSON диагностики на синтетических примерах. Решения, принятые при участии моделей, указаны в полях `decisions` и `reason`.

- [SlideRegions](../src/ocr/SlideRegions.cpp) ищет дробные черты с числителем и знаменателем на изображении, собирает соседние части выражения и находит математические фрагменты в строках. Визуальный поиск дробей работает даже без слов Tesseract. Он может пропустить короткие дроби, рукопись или математическую область, которую OCR принял за обычный текст.
- В обоих текстовых режимах RapidLaTeXOCR получает и уверенные шаблонные формулы, и новые выражения. Лимит декодера составляет 160 токенов. Для шаблонов устойчивое расхождение с моделью требует сверки. Если модель воздержалась, возможен запасной результат трёх совпавших геометрических проходов. Безопасный разбор ограничен отдельными конструкциями, включая одноуровневые дроби, индексы, модули, греческие буквы и знаки над переменными. Код TeX не исполняется.
- Для новых выражений обработчик убирает отделённую от формулы тень на краю снимка и сравнивает два прочтения. При расхождении или отказе проверки он пробует выравнивание наклона, локальную коррекцию контраста и другие пороги бинаризации. Всего допускается до пяти проходов, для строк с несколькими десятичными числами до шести. Требуется минимум два совпадения. При равенстве голосов результат остаётся на сверку. Проходы одной модели могут ошибаться одинаково.
- Обработчик поддерживает вложенные модули. Продолжение вычисления со знаком отношения на конце строки требует подходящего начала следующей строки. При повторном появлении индекса можно сверить букву и цифру по отдельности с уже распознанным обозначением на той же странице.
- Простые числовые равенства проверяются десятичной арифметикой без округления. При расхождении с Tesseract в одной цифре результата нужны три совпавших прочтения, подтверждённые исходные числа и точное равенство. При сомнении конспект сохраняет фрагмент, текстовый режим ставит пометку.
- PP-OCRv5 перепроверяет цветные заголовки по строкам и ищет пропавшую нумерацию. Для исправления одной буквы требуется совпадение остальных слов. При уверенности Tesseract от 75 до 90 дополнительно требуется совпадение на двух вырезках.
- Общий бюджет моделей составляет 25 секунд на слайд. Для математических запросов нет ограничения по количеству, для текстовых допускается до 12 запросов. При превышении времени, размера фрагмента или недоступности процесса срабатывает запасной режим. После сбоя связи следующая попытка возможна через 30 секунд. В поле `decisions` диагностического JSON запись `math worker replies` считает полученные ответы на математические запросы, включая отказы модели. Это не число правильных формул.
- Обновляйте бинарный файл и `ocr_worker.py` вместе. Новые режимы протокола нужны для чтения формул без подсказки и целых заголовков. После обновления проверьте `--diagnose` на слайдах с дробями. Для собственного тестового набора сверяйте и копируемый текст, и вырезки в PDF.
- Файлы моделей не входят в Git. Обычная сборка и CI не скачивают веса. Чтобы отключить нейросети, уберите переменную пути и перезапустите службу.

### Воспроизводимая проверка на 40 синтетических слайдах

```sh
python3 tests/ocr_benchmark.py ../test-slides --fonts /usr/share \
    --binary ./build-pdf/lecture2pdf_inspect --output ../test-neural
env -u LECTURE2PDF_OCR_HOME python3 tests/ocr_benchmark.py ../test-slides \
    --binary ./build-pdf/lecture2pdf_inspect --output ../test-classic
```

Набор включает восемь тем в пяти вариантах оформления. Для сравнения используйте одинаковые файлы и разные новые каталоги вывода. Эти измерения не показывают качество на произвольной лекции.
