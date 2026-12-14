"""Generate synthetic Russian, English and photographed lecture slides."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def make_slide(font, lines, background="white", foreground="black"):
    image = Image.new("RGB", (1800, 1000), background)
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((100, 200 + 200 * index), line, font=font, fill=foreground)
    return image


def write_slides(directory, font_path):
    directory.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(str(font_path), 56)
    russian = make_slide(font, ["Лекция о программировании", "Инкапсуляция защищает состояние."])
    english = make_slide(font, ["Object oriented programming", "Composition connects objects."])
    low_contrast = make_slide(font, ["Чтение при слабом контрасте", "Low contrast slide"],
                              background="#b7b7b7", foreground="#727272")
    for name, slide in [("ru", russian), ("en", english), ("low-contrast", low_contrast)]:
        slide.save(directory / f"slide-{name}.png", dpi=(150, 150))

    transparent = Image.new("RGBA", (1400, 800), (0, 0, 0, 0))
    ImageDraw.Draw(transparent).text((100, 200), "Пример лекции", font=font, fill="black")
    transparent.save(directory / "slide-transparent.png")

    for shade, ink in [(215, "black"), (35, "white")]:
        panel = Image.new("RGB", (1800, 1000), "white")
        draw = ImageDraw.Draw(panel)
        draw.text((130, 36), "Lecture title", font=font, fill="black")
        draw.rectangle((125, 145, 1675, 850), fill=(shade,) * 3)
        draw.text((330, 370), "Example slide content", font=font, fill=ink)
        draw.text((120, 893), "Conclusion and references", font=font, fill="black")
        panel.save(directory / f"slide-panel-{shade}.jpg", quality=90, dpi=(150, 150))

    slide = make_slide(font, ["Геометрия лекции", "Perspective correction"],
                       background="#ded4bc", foreground="#25190f")
    # Inverse homography for the four slide corners on the simulated photo:
    # (185, 210), (1890, 330), (1750, 1140), (330, 1190), in clockwise order.
    inverse = (0.827444312645, -0.122427985034, -127.367320982,
               -0.0563289968264, 0.800341163242, -157.650779868,
               -0.000090251835128, -0.000163067444513)
    projected = slide.convert("RGBA").transform(
        (2100, 1400), Image.Transform.PERSPECTIVE, inverse, Image.Resampling.BICUBIC)
    backdrop = Image.new("RGBA", projected.size, "#373d45")
    photo = Image.alpha_composite(backdrop, projected).convert("RGB")
    photo.save(directory / "slide-angled.jpg", quality=88, dpi=(150, 150))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    write_slides(args.output, args.font)
