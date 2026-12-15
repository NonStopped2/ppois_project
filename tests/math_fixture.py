"""Generate comparison chains in the build tree. No training data or lecture files."""
from pathlib import Path
import sys

root, atlas, output = map(Path, sys.argv[1:])
if not atlas.stat().st_size:
    output.write_bytes(b"")
    sys.exit(0)

from PIL import Image, ImageDraw, ImageFont

faces = root / "texmf/fonts/opentype/public/lm"
roman = ImageFont.truetype(str(faces / "lmroman10-regular.otf"), 56)
italic = ImageFont.truetype(str(faces / "lmroman10-italic.otf"), 56)
image = Image.new("RGB", (1400, 800), "white")
pen = ImageDraw.Draw(image)
for i, (left, right) in enumerate([("<", "<"), ("≤", "<"), (">", "≥"), ("≥", ">")]):
    x, y = 225 + 60 * i, 165 + i * 132
    for token in ("3", left, "b", right, "28"):
        face = italic if token == "b" else roman
        glyph = {"≤": "<", "≥": ">"}.get(token, token)
        pen.text((x, y), glyph, font=face, fill="black", anchor="ls")
        if glyph != token:
            pen.line((x + 4, y + 6, x + 39, y + 6), fill="black", width=3)
        x += round(face.getlength(glyph)) + 14
image.save(output)
