"""Check the real PDF pipeline with a deterministic local worker and no model downloads."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

WORKER = """
import struct, sys
src, dst = sys.stdin.buffer, sys.stdout.buffer
calls = 0
partial = False
while header := src.read(5):
    op, n = struct.unpack(">cI", header)
    src.read(n)
    # Include duplicate, invalid and prose-overlapping proposals.
    answers = {b'D': b'OK 100 220 450 40 100 220 450 40 -1 0 100 40 0 0 760 95',
               b'S': '300 470 или'.encode(), b'F': b'x=7'}
    data = answers.get(op, b'')
    if op == b'F':
        calls += 1
        if partial and calls > 1:
            data = b''
    dst.write(struct.pack(">I", len(data)) + data)
    dst.flush()
"""


def main(binary, font):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        python = home / "venv/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        slide = Image.new("RGB", (1400, 900), "white")
        ImageDraw.Draw(slide).text((80, 60), "Lecture title and content",
                                   font=ImageFont.truetype(font, 49), fill="black")
        source = home / "input.png"
        slide.save(source)

        def run(name, enabled, worker):
            (home / "ocr_worker.py").write_text(worker, encoding="utf-8")
            pdf = home / (name + ".pdf")
            env = dict(os.environ, LECTURE2PDF_OCR_HOME=tmp, LECTURE2PDF_MFD=enabled)
            subprocess.run([binary, "--notes", pdf, source], env=env, check=True, timeout=30)
            text = subprocess.check_output(["pdftotext", pdf, "-"], text=True)
            assert "Lecture title and content" in text, text
            return "".join(text.split())

        baseline = run("off", "0", WORKER)
        assert "x=7" not in baseline
        assert run("missing", "1", WORKER.replace("b'OK ", "b'ERR ")) == baseline
        result = run("active", "1", WORKER)
        assert result.count("x=7") == 2 and "x=7илиx=7" in result, result
        partial = WORKER.replace("partial = False", "partial = True")
        text = run("partial", "1", partial)
        assert "x=7" not in text and "или" not in text, text
        images = subprocess.check_output(["pdfimages", "-list", home / "partial.pdf"], text=True)
        assert len(images.splitlines()) == 3, images
        assert int(images.splitlines()[2].split()[3]) >= 800, images

        # A pair of rows in a single detector box, with one unreadable half.
        draw = ImageDraw.Draw(slide)
        for y in (425, 542):
            draw.rectangle((246, y, 270, y + 62), fill="black")
        slide.save(source)
        rows = WORKER.replace("450 40", "450 130").replace("или", "при")
        text = run("both", "1", rows)
        assert text.count("x=7приx=7") == 2, text
        # Multiple short slides must not leave the second condition on
        # a page without its label and the first row.
        pdf = home / "multipage.pdf"
        env = dict(os.environ, LECTURE2PDF_OCR_HOME=tmp, LECTURE2PDF_MFD="1")
        subprocess.run([binary, "--notes", pdf, *([source] * 5)], env=env, check=True, timeout=60)
        pages = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True).split("\f")
        assert sum(page.count("СЛАЙД") for page in pages) == 5
        for page in pages:
            compact = "".join(page.split())
            assert compact.count("x=7приx=7") == 2 * compact.count("СЛАЙД"), page

        rows = rows.replace("if partial and calls > 1:", "if calls == 4:")
        text = run("stacked", "1", rows)
        assert text.count("при") == 1 and text.count("x=7") == 2, text
        images = subprocess.check_output(["pdfimages", "-list", home / "stacked.pdf"], text=True)
        assert len(images.splitlines()) == 3, images
        assert int(images.splitlines()[2].split()[3]) >= 800, images


if __name__ == "__main__":
    main(*sys.argv[1:])
