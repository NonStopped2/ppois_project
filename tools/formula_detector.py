"""Pinned local Pix2Text MFD inference shared by PDF generation and offline comparisons."""
import hashlib
import math

import cv2
import numpy as np
import onnxruntime as ort

MODEL_SHA256 = "40d4fc852d99bcbf25a9478897d2f49fbbb8f7fdd6569c088cd1c31386293bd7"
SIDE = 768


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
