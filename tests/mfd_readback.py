"""Probe the unchanged local formula reader on reference and predicted regions."""
import argparse
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageOps
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ocr_worker as worker
from compare_mfd import validate_reference


def probe(args):
    if not callable(getattr(Tokenizer, "decode", None)):
        raise RuntimeError("Install tokenizers==0.21.4 for Pix2Text and RapidLaTeXOCR")
    worker.ROOT = Path(os.environ["LECTURE2PDF_OCR_HOME"]) / "models"
    # Fail on missing models instead of interpreting failed initialization as abstention.
    reader = worker.Reader()
    if reader.window != 120:
        raise ValueError("Set LECTURE2PDF_OCR_SECONDS=120 for Pix2Text-first recognition")
    reader.secondary = worker.PixReader(worker.ROOT.parent / "pix")
    for filename in ("image_resizer.onnx", "encoder.onnx", "decoder.onnx", "tokenizer.json"):
        if not (worker.ROOT / filename).is_file():
            raise FileNotFoundError(filename)
    slides = json.loads(args.report.read_text(encoding="utf-8"))["slides"]
    refs = json.loads(args.reference.read_text(encoding="utf-8"))
    results = []
    for key, slide in slides.items():
        if not key.isdecimal():
            raise ValueError("Expected numeric slide identifier")
        with Image.open(args.regions / f"{key}-rectified.png") as source:
            image = source.convert("L")
        if list(image.size) != slide["size"]:
            raise ValueError("Rectified image size mismatch")
        padded = ImageOps.expand(image, border=5, fill=255)
        for mode in ("reference", "geometry", "mfd"):
            if mode == "reference":
                boxes = validate_reference(refs[key], slide["size"])
            else:
                boxes = [p["bounds"] for p in slide["predictions"][mode]]
                validate_reference({"size": slide["size"], "boxes": boxes}, slide["size"])
            for index, (x, y, w, h) in enumerate(boxes):
                if (w + 10) * (h + 10) > 1200000:
                    raise ValueError("Crop exceeds worker pixel limit")
                crop = padded.crop((x, y, x + w + 10, y + h + 10))
                # Independent first-pass diagnostic, never supplied as a vote to formula().
                raw = reader.pix_pass(worker.clean_crop(crop), 16)
                if reader.secondary is False:
                    raise RuntimeError("Pix2Text failed")
                results.append({"slide": key, "mode": mode, "index": index,
                                "pix": raw, "parsed": worker.expression(raw),
                                "accepted": reader.formula(crop, "", True)})
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("regions", "report", "reference", "output"):
        parser.add_argument(name, type=Path)
    probe(parser.parse_args())
