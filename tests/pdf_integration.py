"""Real OCR/PDF check. Requires Pillow, rus+eng tessdata, Poppler and a Cyrillic TTF."""

import argparse
import os
from pathlib import Path
from PIL import Image
import re
import subprocess
import tempfile

from slide_fixtures import write_slides


def run(*args, success=True):
    env = dict(os.environ, LC_ALL="C")
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", env=env)
    if (result.returncode == 0) != success:
        raise AssertionError(f"Unexpected exit code: {args}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def assert_page_text(pdf, page, *fragments):
    text = run("pdftotext", "-f", str(page), "-l", str(page), "-enc", "UTF-8", pdf, "-")
    normalized = " ".join(text.casefold().split())
    for fragment in fragments:
        assert " ".join(fragment.casefold().split()) in normalized, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--font", required=True)
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())
    with tempfile.TemporaryDirectory(prefix="lecture2pdf-integration-") as folder:
        root = Path(folder)
        write_slides(root, args.font)
        inputs = [str(root / name) for name in ("slide-ru.png", "slide-en.png")]
        for filename, paths, fragments in [
            ("normal.pdf", inputs, ["Инкапсуляция", "Composition connects objects"]),
            ("reversed.pdf", inputs[::-1], ["Composition connects objects", "Инкапсуляция"]),
        ]:
            output = str(root / filename)
            run(binary, output, *paths)
            info = run("pdfinfo", output)
            assert re.search(r"^Pages:\s+2\s*$", info, re.MULTILINE), info
            for number, fragment in enumerate(fragments, 1):
                assert_page_text(output, number, fragment)

        photos = str(root / "photos.pdf")
        run(binary, photos, str(root / "slide-angled.jpg"), str(root / "slide-low-contrast.png"))
        assert_page_text(photos, 1, "Геометрия лекции", "Perspective correction")
        assert_page_text(photos, 2, "Чтение при слабом контрасте", "Low contrast slide")
        image_rows = [line.split() for line in run("pdfimages", "-list", photos).splitlines()[2:]]
        assert len(image_rows) == 2, image_rows
        first, second = image_rows
        width, height = (int(value) for value in first[3:5])
        assert 1650 <= width <= 1760 and 930 <= height <= 1050, first
        assert first[0] == "1" and first[5] == "rgb", first
        assert second[0] == "2" and second[3:5] == ["1800", "1000"], second

        panel = str(root / "panel.pdf")
        run(binary, panel, str(root / "slide-panel-215.jpg"), str(root / "slide-panel-35.jpg"))
        for page in (1, 2):
            assert_page_text(panel, page, "Lecture title", "Example slide content",
                             "Conclusion and references")

        # A slide remains self-contained even when the previous slide has the same title.
        from PIL import ImageDraw, ImageFont
        banner = Image.new("RGB", (1800, 1000), "white")
        draw = ImageDraw.Draw(banner)
        draw.rectangle((0, 0, 1799, 155), fill="#243964")
        font = ImageFont.truetype(args.font, 55)
        title = "Основные свойства числовых последовательностей"
        draw.text((100, 42), title, font=font, fill="white")
        draw.text((100, 440), "Пример решения задачи", font=font, fill="black")
        banner.save(root / "banner.png")
        repeated = str(root / "repeated.pdf")
        run(binary, "--notes", repeated, *[str(root / "banner.png")] * 2)
        assert " ".join(run("pdftotext", repeated, "-").split()).count(title) == 2

        transparent = str(root / "transparent.pdf")
        run(binary, transparent, str(root / "slide-transparent.png"))
        assert_page_text(transparent, 1, "Пример лекции")

        blank = root / "blank.png"
        Image.new("RGB", (1400, 800), "white").save(blank)
        for mode in ("text", "notes"):
            output = root / f"{mode}.pdf"
            run(binary, f"--{mode}", output, inputs[0], blank, inputs[1])
            assert not run("pdfimages", "-list", output).splitlines()[2:], "Unexpected image layer"
            if mode == "text":
                assert_page_text(output, 1, "Инкапсуляция")
                assert_page_text(output, 2, "Текст на слайде не распознан")
                assert_page_text(output, 3, "Composition connects objects")
                assert "КОНСПЕКТ" not in run("pdftotext", output, "-")
            else:
                assert_page_text(output, 1, "КОНСПЕКТ", "СЛАЙД 1", "Инкапсуляция", "СЛАЙД 3",
                                 "Текст на слайде не распознан", "Composition connects objects")
            missing = root / f"empty-{mode}.pdf"
            before = set(root.iterdir())
            run(binary, f"--{mode}", missing, blank, success=False)
            assert set(root.iterdir()) == before, "Empty OCR must not publish a file or leak staging"

        existing = root / "normal.pdf"
        original = existing.read_bytes()
        run(binary, str(existing), *inputs, success=False)
        assert existing.read_bytes() == original
        bad = root / "bad.png"
        bad.write_text("not an image", encoding="utf-8")
        failed = root / "failed.pdf"
        before = set(root.iterdir())
        run(binary, str(failed), inputs[0], str(bad), success=False)
        assert not failed.exists()
        assert set(root.iterdir()) == before, "Staging directory leaked after failure"
        run(binary, str(root / "empty.pdf"), success=False)
    print("PASS: real PDF, rus+eng text, perspective and fallback, order, no overwrite, failure cleanup")


if __name__ == "__main__":
    main()
