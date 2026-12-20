"""Generate three straight slides and pixel references for a local smoke test."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def generate(folder, font):
    folder.mkdir(mode=0o700)
    prose = ImageFont.truetype(str(font), 44)
    math = ImageFont.truetype(str(font), 54)
    refs = {}
    for number, title in enumerate(("Свойства выражений", "Оценка погрешности", "План лекции"), 1):
        slide = Image.new("RGB", (1600, 900), "white")
        draw = ImageDraw.Draw(slide)
        draw.text((100, 65), title, font=math, fill="#17344a")
        draw.line((100, 155, 1500, 155), fill="#346b82", width=5)
        boxes = []

        def text(x, y, value, face=prose, anchor="ls"):
            draw.text((x, y), value, font=face, anchor=anchor, fill="black")
            return draw.textbbox((x, y), value, font=face, anchor=anchor)

        def mark(*parts):
            left, top, right, bottom = zip(*parts)
            boxes.append([min(left), min(top), max(right) - min(left), max(bottom) - min(top)])

        if number == 1:
            text(100, 285, "При")
            mark(text(215, 285, "x > 0", math))
            text(395, 285, "получаем равенство")
            mark(text(800, 490, "a² + b² = c²", math, "ms"))
            text(100, 705, "Условие")
            mark(text(340, 705, "3 < |x| < 28", math))
            text(710, 705, "выполнено.")
        elif number == 2:
            text(100, 275, "Рассмотрим отношение")
            draw.line((735, 445, 995, 445), fill="black", width=4)
            mark(text(605, 460, "y =", math), text(865, 425, "a + b", math, "ms"),
                 (735, 445, 995, 449), text(865, 505, "a − b", math, "ms"))
            mark(text(800, 705, "x₁ = 2,5 ± 0,1", math, "ms"))
        else:
            text(100, 290, "Введение в программирование")
            text(100, 465, "Объекты и классы")
            text(100, 640, "Примеры и обсуждение")
        slide.save(folder / f"{number}.png")
        refs[str(number)] = {"size": list(slide.size), "boxes": boxes}
    (folder / "reference.json").write_text(json.dumps(refs, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("font", type=Path)
    args = parser.parse_args()
    generate(args.folder, args.font)
