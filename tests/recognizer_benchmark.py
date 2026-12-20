"""Offline first-pass comparison on fixed MFD, geometry and reference crops."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import ocr_worker as worker
from compare_mfd import deduplicate, evaluate, validate_reference


def verify(directory, checksums):
    for line in checksums.splitlines():
        expected, name = line.split()
        with (directory / name).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected model file: {name}")


def prepare(image):
    """Prepare a grayscale input for the pinned 384-square Paddle export."""
    a = np.asarray(image, dtype=np.float32)
    if a.max() > a.min():
        ink = (255 * (a - a.min()) / (a.max() - a.min()) < 200)
        image = image.crop(Image.fromarray(ink.astype("uint8")).getbbox())
    w, h = image.size
    short = min(w, h)
    if max(w, h) > 64 * short:
        raise ValueError("Extreme crop aspect ratio")
    image = image.resize((384*w//short, 384*h//short), Image.Resampling.BILINEAR)
    image.thumbnail((384, 384))
    canvas = Image.new("L", (384, 384))
    canvas.paste(image, ((384-image.width)//2, (384-image.height)//2))
    values = (np.asarray(canvas, np.float32)*(1/255.) - .7931) / .1738
    return values[None, None]


class FormulaNet:
    def __init__(self, path):
        from paddle import inference
        from tokenizers import Tokenizer
        import yaml

        verify(path, (TOOLS / "formulanet-s.sha256").read_text())
        config = yaml.safe_load((path / "inference.yml").read_bytes())
        tokenizer = config["PostProcess"]["character_dict"]["fast_tokenizer_file"]
        self.tokenizer = Tokenizer.from_str(json.dumps(tokenizer))
        cfg = inference.Config(str(path / "inference.json"), str(path / "inference.pdiparams"))
        cfg.disable_gpu()
        cfg.disable_glog_info()
        cfg.set_cpu_math_library_num_threads(1)
        cfg.disable_mkldnn()
        self.predictor = inference.create_predictor(cfg)
        self.x = self.predictor.get_input_handle(self.predictor.get_input_names()[0])
        self.y = self.predictor.get_output_handle(self.predictor.get_output_names()[0])

    def __call__(self, crop):
        self.x.copy_from_cpu(prepare(crop))
        self.predictor.run()
        ids = self.y.copy_to_cpu().reshape(-1).tolist()
        if 2 not in ids:
            return ""
        return self.tokenizer.decode(ids[:ids.index(2)], skip_special_tokens=True)


def classify(raw, expected):
    value = worker.expression(raw)
    if not value:
        return "unparsed"
    if value[-1] in ".,":
        value = value[:-1]
    return "exact" if value == expected else "different"


def strategies(slide, ref):
    size = slide["size"]
    truth = validate_reference(ref, size)
    if len(ref["values"]) != len(truth) or not all(isinstance(s, str) and s for s in ref["values"]):
        raise ValueError("Expected one nonempty Unicode value per reference box")
    g, m = (slide["predictions"][name] for name in ("geometry", "mfd"))
    validate_reference({"size": size, "boxes": [p["bounds"] for p in g+m]}, size)
    return {"reference": [{"bounds": b} for b in truth], "geometry": g, "mfd": m,
            "geometry_first": deduplicate(g+m, .5), "mfd_first": deduplicate(m+g, .5)}


def score(boxes, ref, readings):
    pairs = evaluate(boxes, ref["boxes"])
    counts = dict(exact=0, different=0, unparsed=0, missed=len(pairs["missed"]),
                  extra=len(pairs["extra"]))
    for pair in pairs["matches"]:
        key = tuple(boxes[pair["prediction"]]["bounds"])
        counts[classify(readings[key], ref["values"][pair["reference"]])] += 1
    return counts


def run(args, reader):
    slides = json.loads(args.report.read_text(encoding="utf-8"))["slides"]
    refs = json.loads(args.reference.read_text(encoding="utf-8"))
    if not slides or slides.keys() != refs.keys():
        raise ValueError("Mismatched or empty slide list")
    result = {"reader": args.reader, "slides": {}, "totals": {}}
    for key, slide in slides.items():
        if not key.isdecimal():
            raise ValueError("Expected numeric slide identifier")
        modes = strategies(slide, refs[key])
        with Image.open(args.regions / f"{key}-rectified.png") as source:
            if list(source.size) != slide["size"]:
                raise ValueError("Unexpected slide dimensions")
            image = ImageOps.expand(source.convert("L"), border=5, fill=255)
        readings = {}
        scores = {}
        for mode, boxes in modes.items():
            for item in boxes:
                rect = tuple(item["bounds"])
                if rect not in readings:
                    x, y, w, h = rect
                    if (w+10)*(h+10) > 1200000:
                        raise ValueError("Crop exceeds worker pixel limit")
                    crop = image.crop((x, y, x+w+10, y+h+10))
                    readings[rect] = reader(worker.clean_crop(crop))
            scores[mode] = score(boxes, refs[key], readings)
            total = result["totals"].setdefault(mode, {})
            for field, number in scores[mode].items():
                total[field] = total.get(field, 0) + number
        result["slides"][key] = {"scores": scores, "crops": [
            {"bounds": b, "raw": v, "parsed": worker.expression(v)} for b, v in readings.items()]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", choices=("pix", "pp"))
    for name in ("model", "regions", "report", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    if args.reader == "pix":
        verify(args.model, (TOOLS / "pix.sha256").read_text())
        pix = worker.PixReader(args.model)
        reader = lambda crop: pix(crop, time.monotonic() + 16)
    else:
        reader = FormulaNet(args.model)
    result = run(args, reader)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps(result["totals"]))
