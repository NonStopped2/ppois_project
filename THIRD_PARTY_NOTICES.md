# Сторонние компоненты Lecture2PDF

## Детектор Pix2Text MFD 1.5

В учебной конфигурации для поиска границ формул используется неизменённый файл `pix2text-mfd-1.5.onnx`, опубликованный BreezeDeus. Модель выдаёт координаты, а чтение выражений и выбор между текстом и вырезкой выполняются отдельно.

| Сведения | Значение |
|---|---|
| Поставщик | [BreezeDeus, проект Pix2Text](https://github.com/breezedeus/Pix2Text) |
| Исходная версия | [Hugging Face, ревизия f470a88](https://huggingface.co/breezedeus/pix2text-mfd-1.5/tree/f470a885e0fca1d3d2bfa2a54991db7ae01f1861) |
| SHA-256 файла | `40d4fc852d99bcbf25a9478897d2f49fbbb8f7fdd6569c088cd1c31386293bd7` |
| Архитектура | [YOLO11m, описание автора](https://www.breezedeus.com/article/pix2text-model-1.5) |
| Карточка модели | MIT |
| Лицензия кода Pix2Text | [MIT, Copyright (c) 2022 BreezeDeus](https://github.com/breezedeus/Pix2Text/blob/main/LICENSE) |
| Метаданные ONNX | AGPL-3.0 License, Ultralytics 8.3.123 |

[Экспортёр Ultralytics 8.3.123](https://github.com/ultralytics/ultralytics/blob/v8.3.123/ultralytics/engine/exporter.py#L398) записывает это поле автоматически. [Условия Ultralytics](https://www.ultralytics.com/license) указывают на применение [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) по умолчанию. Вопрос о применимых условиях именно для этих весов остаётся открытым. Уведомление фиксирует происхождение файла и расхождение в лицензиях. Оно само по себе не предоставляет прав на веса и не меняет лицензию кода Lecture2PDF.

Веса хранятся отдельно от Git. [Обработчик](tools/formula_detector.py) проверяет контрольную сумму перед загрузкой через [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE). Серверная проверка не требует установки Python-пакета Ultralytics. До дальнейшего распространения весов или расширения использования запросите у правообладателей разъяснение по указанной ревизии и условиям сетевого применения.
