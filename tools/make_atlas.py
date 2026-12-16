"""Generate private build data from locally installed fonts. No network or runtime Python."""
from pathlib import Path
import sys

root, output = map(Path, sys.argv[1:3])
fonts = [
    "texmf/fonts/opentype/public/lm/lmroman10-regular.otf",
    "texmf/fonts/opentype/public/lm/lmroman10-italic.otf",
    "fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
    "fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
    "fonts/truetype/dejavu/DejaVuSans.ttf",
    "texmf/fonts/opentype/public/lm-math/latinmodern-math.otf",
]
try:
    from PIL import Image, ImageDraw, ImageFont
    faces = [ImageFont.truetype(str(root / name), 80) for name in fonts]
except (ImportError, OSError):
    print("Math templates unavailable. Using visual review mode.")
    output.write_text("")
    sys.exit(0)

with output.open("w", encoding="utf-8") as out:
    for name, font in zip(fonts, faces):
        for char in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ×<>+=|.,’”":
            glyph = char
            if name.endswith("math.otf"):
                if not "a" <= char <= "z" or char == "h":
                    continue
                glyph = chr(0x1D44E + ord(char) - ord("a"))
            im = Image.new("L", (180, 180))
            ImageDraw.Draw(im).text((12, 10), glyph, font=font, fill=255)
            if not im.getbbox():
                continue
            im = im.crop(im.getbbox())
            pixels = im.resize((24, 24), Image.Resampling.BOX).tobytes()
            out.write('{"%s",%s,{' % (char, im.width / im.height))
            out.write(",".join(map(str, pixels)))
            out.write("}},\n")
