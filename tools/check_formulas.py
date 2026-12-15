"""Optional local second opinion on math spans from lecture2pdf_inspect."""
import argparse
import io
import json
from pathlib import Path
import time

import onnxruntime as rt
from PIL import Image, ImageOps
from rapid_latex_ocr import LaTeXOCR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("models", type=Path, help="directory with local RapidLaTeXOCR weights")
    args = parser.parse_args()
    paths = {name: args.models / name for name in
             ("image_resizer.onnx", "encoder.onnx", "decoder.onnx", "tokenizer.json")}
    # Refuse incomplete installations before the library can attempt a download.
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Missing local model file: {path}")
    rt.disable_telemetry_events()
    model = LaTeXOCR(image_resizer_path=paths["image_resizer.onnx"],
                     encoder_path=paths["encoder.onnx"], decoder_path=paths["decoder.onnx"],
                     tokenizer_json=paths["tokenizer.json"])
    frames = sorted((p for p in args.diagnostics.glob("*.json") if p.stem.isdigit()),
                    key=lambda p: int(p.stem))
    if not frames:
        parser.error("No page diagnostics found")
    for frame in frames:
        words = json.loads(frame.read_text(encoding="utf-8"))["words"]
        with Image.open(frame.with_name(frame.stem + "-page.png")) as page, \
                Image.open(frame.with_name(frame.stem + "-rectified.png")) as original:
            sx, sy = original.width / page.width, original.height / page.height
            for word in words:
                if word["kind"] not in ("review", "math") or word["text"].endswith(" —"):
                    continue
                x, y, w, h = word["bounds"]
                box = (max(0, round(x*sx)-5), max(0, round(y*sy)-5),
                       min(original.width, round((x+w)*sx)+5),
                       min(original.height, round((y+h)*sy)+5))
                crop = ImageOps.autocontrast(original.crop(box).convert("L"))
                scale = min(3, 1536 / max(crop.size))
                crop = crop.resize(tuple(max(1, round(d*scale)) for d in crop.size),
                                   Image.Resampling.LANCZOS)
                predictions = {}
                start = time.perf_counter()
                for threshold in (125, 145, 165):
                    data = io.BytesIO()
                    crop.point(lambda v: 255 if v > threshold else 0).save(data, "PNG")
                    latex, _ = model(data.getvalue())
                    predictions[threshold] = latex
                print(json.dumps({"page": int(frame.stem), "bounds": word["bounds"],
                                  "candidates": predictions, "verified": False,
                                  "seconds": round(time.perf_counter() - start, 3)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
