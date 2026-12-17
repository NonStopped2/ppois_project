"""Offline geometry vs Pix2Text MFD 1.5 comparison on lecture2pdf_inspect --regions output."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort

MODEL_SHA256 = "40d4fc852d99bcbf25a9478897d2f49fbbb8f7fdd6569c088cd1c31386293bd7"
SIDE = 768
MODES = ("geometry", "mfd", "merged")


def clip(left, top, right, bottom, size):
    w, h = size
    x, y = max(0, math.floor(left)), max(0, math.floor(top))
    r, b = min(w, math.ceil(right)), min(h, math.ceil(bottom))
    if r > x and b > y:
        return [x, y, r - x, b - y]


def rescale(box, raster, size):
    x, y, w, h = box
    rw, rh = raster
    result = clip(x * size[0] / rw, y * size[1] / rh,
                  (x + w) * size[0] / rw, (y + h) * size[1] / rh, size)
    if result is None:
        raise ValueError("Invalid geometry box")
    return result


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    overlap = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return overlap / (w * h + s * t - overlap)


def deduplicate(ordered, threshold):
    kept = []
    for candidate in ordered:
        if all(iou(candidate["bounds"], old["bounds"]) < threshold for old in kept):
            kept.append(candidate)
    return kept


def letterbox(image):
    h, w = image.shape[:2]
    scale = SIDE / max(w, h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (SIDE - rw) // 2, (SIDE - rh) // 2
    canvas = np.full((SIDE, SIDE, 3), 114, np.uint8)
    canvas[y:y+rh, x:x+rw] = cv2.resize(image, (rw, rh))
    tensor = cv2.dnn.blobFromImage(canvas, 1 / 255., swapRB=True)
    return tensor, (x, y, rw, rh)


def decode(output, transform, size, confidence):
    # The pinned export has cx, cy, width, height, embedding, isolated. No objectness.
    if output.ndim != 3 or output.shape[:2] != (1, 6):
        raise ValueError(f"Unexpected MFD output {output.shape}")
    dx, dy, rw, rh = transform
    sx, sy = size[0] / rw, size[1] / rh
    rows = output[0].T
    candidates = []
    for row in rows[rows[:, 4:].max(axis=1) >= confidence]:
        if not np.isfinite(row).all():
            continue
        x, y, w, h, inline, display = map(float, row)
        if w <= 0 or h <= 0:
            continue
        bounds = clip((x - dx - w/2) * sx, (y - dy - h/2) * sy,
                      (x - dx + w/2) * sx, (y - dy + h/2) * sy, size)
        if bounds:
            candidates.append({"bounds": bounds, "score": max(inline, display),
                               "stage": "embedding" if inline >= display else "isolated"})
    # A single formula may have competing inline and display predictions.
    return deduplicate(sorted(candidates, key=lambda x: -x["score"]), 0.45)


def load_model(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError("Expected the pinned Pix2Text MFD 1.5 ONNX file")
    ort.disable_telemetry_events()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


def evaluate(predictions, truth):
    # Greedy one-to-one assignment, largest intersection-over-union first.
    pairs = sorted((iou(p["bounds"], box), i, j)
                   for i, p in enumerate(predictions) for j, box in enumerate(truth))
    remaining = set(range(len(truth)))
    extra = set(range(len(predictions)))
    matches = []
    for overlap, i, j in reversed(pairs):
        if overlap < 0.5:
            break
        if i in extra and j in remaining:
            extra.remove(i)
            remaining.remove(j)
            matches.append({"prediction": i, "reference": j, "iou": overlap})
    return {"matches": matches, "missed": sorted(remaining), "extra": sorted(extra)}


def validate_reference(ref, size):
    if ref["size"] != size:
        raise ValueError("Reference must use rectified slide dimensions")
    for box in ref["boxes"]:
        x, y, w, h = box
        if (not all(type(n) is int for n in box) or min(x, y) < 0 or min(w, h) < 1
                or x + w > size[0] or y + h > size[1]):
            raise ValueError("Invalid reference rectangle")
    return ref["boxes"]


def overlay(path, page, predictions, truth):
    view = page.copy()
    for boxes, color in [(truth, (33, 155, 32)), ([p["bounds"] for p in predictions], (20, 75, 235))]:
        for x, y, w, h in boxes:
            cv2.rectangle(view, (x, y), (x+w-1, y+h-1), color, 2)
    if not cv2.imwrite(str(path), view):
        raise OSError(f"Cannot write {path}")


def compare(args):
    inputs = sorted((p for p in args.regions.glob("*.json") if p.stem.isdecimal()),
                    key=lambda p: int(p.stem))
    if not inputs:
        raise ValueError("No numbered --regions JSON files")
    refs = None
    if args.reference:
        refs = json.loads(args.reference.read_text(encoding="utf-8"))
        if set(refs) != {p.stem for p in inputs}:
            raise ValueError("Reference slide numbers do not match the diagnostic run")
    cv2.setNumThreads(1)
    model = load_model(args.model)
    args.output.mkdir(mode=0o700)
    summary = {k: {"tp": 0, "fp": 0, "fn": 0} for k in MODES}
    report = {"sha256": MODEL_SHA256, "confidence": args.confidence, "side": SIDE,
              "onnxruntime": ort.__version__, "opencv": cv2.__version__,
              "merge_priority": args.prefer, "slides": {}}
    for path in inputs:
        key = path.stem
        source = json.loads(path.read_text(encoding="utf-8"))
        page = cv2.imread(str(path.with_name(key + "-rectified.png")))
        size = source["rectified"]
        if page is None or list(page.shape[1::-1]) != size:
            raise ValueError(f"Missing or mismatched rectified image for slide {key}")
        truth = [] if refs is None else validate_reference(refs[key], size)
        geometry = [{"stage": r["stage"], "bounds": rescale(r["bounds"], r["raster"], size),
                     "crop": rescale(r["crop"], r["raster"], size)} for r in source["regions"]]
        start = time.perf_counter()
        tensor, transform = letterbox(page)
        output, = model.run(["output0"], {"images": tensor})
        mfd = decode(output, transform, size, args.confidence)
        elapsed = (time.perf_counter() - start) * 1000
        connectors = []
        if getattr(args, "split_connectors", False):
            from formula_connectors import split_proposals
            split, connectors = split_proposals(page, {"geometry": geometry, "mfd": mfd})
            geometry, mfd = split["geometry"], split["mfd"]
            report["split_connectors"] = True
        ordered = geometry + mfd if args.prefer == "geometry" else mfd + geometry
        modes = {"geometry": geometry, "mfd": mfd, "merged": deduplicate(ordered, 0.5)}
        slide = {"size": size, "mfd_ms": elapsed, "predictions": modes}
        if connectors:
            slide["connectors"] = connectors
        report["slides"][key] = slide
        for mode, boxes in modes.items():
            overlay(args.output / f"{key}-{mode}.png", page, boxes, truth)
            if refs is not None:
                score = evaluate(boxes, truth)
                slide.setdefault("scores", {})[mode] = score
                for field, name in (("tp", "matches"), ("fp", "extra"), ("fn", "missed")):
                    summary[mode][field] += len(score[name])
    if refs is not None:
        report["summary"] = summary
        print(json.dumps(summary))
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regions", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prefer", choices=("geometry", "mfd"), default="geometry")
    parser.add_argument("--split-connectors", action="store_true",
                        help="Split compound boxes around isolated Russian words using Tesseract")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.confidence <= 1:
        parser.error("confidence must be in (0, 1]")
    compare(args)
