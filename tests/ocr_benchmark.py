"""Generate and score a deterministic 40-frame OCR stress set. No network or bot token."""
import argparse
import json
import subprocess
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

TOPICS = [
    ("Графы и деревья", "Маршрут состоит из рёбер графа.", "Вершины хранят номера соседей."),
    ("Классическая механика", "Скорость зависит от времени.", "Единицы величин должны совпадать."),
    ("Случайные события", "Вероятность лежит между нулём и единицей.", "Рассмотрим независимые события."),
    ("Структуры данных", "Стек хранит элементы в порядке добавления.", "Первым извлекается последний элемент."),
    ("Database systems", "An index speeds up a search.", "Tables store records in rows."),
    ("Linear equations", "The graph is a straight line.", "The slope defines its direction."),
    ("Модели экономики", "Рост цен меняет структуру спроса.", "Доход указан за один месяц."),
    ("Computer networks", "Routers forward packets between networks.", "Each packet has an address."),
]


def generate(root, fonts):
    root.mkdir(exist_ok=True, parents=True)
    data = {}
    regular = fonts / "fonts/truetype/dejavu/DejaVuSans.ttf"
    bold = fonts / "fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    lm = fonts / "texmf/fonts/opentype/public/lm"
    roman = ImageFont.truetype(str(lm / "lmroman10-regular.otf"), 56)
    italic = ImageFont.truetype(str(lm / "lmroman10-italic.otf"), 56)
    for k in range(5):
        for j, (title, first, second) in enumerate(TOPICS):
            im = Image.new("RGB", (1600, 960), "#fafafa" if k != 2 else "#d7d7d7")
            draw = ImageDraw.Draw(im)
            if k in (1, 3, 4):
                draw.rectangle((0, 0, 1600, 180), ["", "#1a397b", "", "#17191d", "#603255"][k])
            draw.text((96, 48), title, font=ImageFont.truetype(str(bold), 60),
                      fill="white" if k in (1, 3, 4) else "#202020")
            for y, line in [(272, first), (430, second)]:
                draw.text((90 + j * 7, y), line, font=ImageFont.truetype(str(regular), 46),
                          fill="#818181" if k == 2 else "#161616")
            math = ""
            if j % 2 == 0:
                x = 340 + j * 62
                if j == 0 or j == 4:
                    op = "≤" if k % 2 else "<"
                    math = f"3 {op} b < 28"
                    for token in ("3", op, "b", "<", "28"):
                        face = italic if token == "b" else roman
                        glyph = token.replace("≤", "<")
                        draw.text((x, 726), glyph, font=face, anchor="ls", fill="black")
                        if token == "≤":
                            draw.line((x + 4, 732, x + 39, 732), fill="black", width=3)
                        x += round(face.getlength(glyph)) + 14
                else:
                    base, power = ("12", "k") if j == 2 else ("5", "m")
                    math = base + "^{" + power + "}"
                    draw.text((x, 726), base, font=roman, anchor="ls", fill="black")
                    draw.text((x + round(roman.getlength(base)), 702), power,
                              font=ImageFont.truetype(str(lm / "lmroman10-italic.otf"), 34),
                              anchor="ls", fill="black")
            if k == 2:
                im = im.filter(ImageFilter.GaussianBlur(1.1))
            if k == 3:
                im = im.rotate(1.75, resample=Image.Resampling.BICUBIC, fillcolor="#555555")
            if k == 4:
                im = im.resize((1080, 648), Image.Resampling.LANCZOS)
            name = f"{k}-{j}." + ("jpg" if k >= 3 else "png")
            im.save(root / name, quality=76)
            data[name] = [title, first, second, math]
    (root / "reference.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1]


def run(root, binary, output):
    data = json.loads((root / "reference.json").read_text(encoding="utf-8"))
    subprocess.run([binary, "--diagnose", output, *(root / f for f in data)], check=True)
    errors = size = exact = reviews = headings = false_positives = 0
    for i, (name, lines) in enumerate(data.items(), 1):
        expected = " ".join(lines).strip()
        got = " ".join(unicodedata.normalize("NFC", (output / f"{i}.txt").read_text(encoding="utf-8")).split())
        frame = json.loads((output / f"{i}.json").read_text(encoding="utf-8"))
        changes = distance(expected, got)
        errors += changes
        size += len(expected)
        headings += lines[0] in got
        if lines[3]:
            exact += got.endswith(" " + lines[3])
            reviews += "[?]" in got
        else:
            false_positives += any(w["kind"] != "text" for w in frame["words"])
        if changes:
            print(name, changes, got)
    print(f"CER {errors}/{size} = {100*errors/size:.2f}%, headings {headings}/40, math {exact}/20,"
          f" review markers on math slides {reviews}, false positives {false_positives}/20")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fonts", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fonts:
        generate(args.root, args.fonts)
    if args.binary and args.output:
        run(args.root, args.binary, args.output)
