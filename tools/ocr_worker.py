"""Private, sequential CPU recognizer. Only length-prefixed local crops cross stdin."""
import io
import re
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ort.disable_telemetry_events()
cv2.setNumThreads(1)
ROOT = Path(__file__).absolute().parent / "models"
MAX_BYTES = 2 * 1024 * 1024


def canonical(value):
    """Compare only a small, unambiguous subset of math. Never execute LaTeX."""
    value = value.strip()
    for symbol, char in [(r"\times", "×"), (r"\leq", "≤"), (r"\geq", "≥"),
                         (r"\vert", "|"), (r"\pm", "±"), (r"\neq", "≠"),
                         (r"\,", ""), (r"\!", ""), (r"\ ", "")]:
        value = value.replace(symbol, char)
    value = value.replace(" ", "")
    value = re.sub(r"([_^])([a-zA-Z0-9])$", r"\1{\2}", value)
    if re.fullmatch(r"(?:[a-zA-Z]×)?(?:[0-9]{1,6}|[a-zA-Z])[_^]\{[a-zA-Z0-9]{1,3}\}", value):
        return value
    if re.fullmatch(r"\d{1,5}[<≤>≥](?:\|[a-z]\||[a-z])[<≤>≥]\d{1,5}", value):
        return value
    return ""


class Reader:
    def __init__(self):
        self.text = self.math = None

    def formula(self, crop, hint):
        expected = canonical(hint)
        if not expected:
            return ""
        if self.math is None:
            from rapid_latex_ocr import LaTeXOCR
            files = [ROOT / f for f in ("image_resizer.onnx", "encoder.onnx", "decoder.onnx", "tokenizer.json")]
            if not all(p.is_file() for p in files):
                return ""
            self.math = LaTeXOCR(image_resizer_path=files[0], encoder_path=files[1],
                                  decoder_path=files[2], tokenizer_json=files[3])
            self.math.encoder_decoder.max_seq_len = 40
        crop = ImageOps.autocontrast(crop.convert("L"))
        scale = min(3, 1536 / max(crop.size))
        crop = crop.resize(tuple(max(1, round(d * scale)) for d in crop.size), Image.Resampling.LANCZOS)
        for threshold in (145, 165):
            data = io.BytesIO()
            crop.point(lambda v: 255 if v > threshold else 0).save(data, "PNG")
            pred, _ = self.math(data.getvalue())
            if canonical(pred) != expected:
                return ""
        return "match"

    def line(self, crop, context):
        if self.text is None:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.text = ort.InferenceSession(str(ROOT / "rec.onnx"), opts, providers=["CPUExecutionProvider"])
            self.chars = [""] + (ROOT / "dict.txt").read_text(encoding="utf-8").splitlines() + [" "]
        width = round(crop.width * 48 / crop.height)
        if not 16 <= width <= 2400:
            return ""
        tensor = cv2.resize(np.asarray(crop.convert("RGB"))[:, :, ::-1], (width, 48))
        tensor = tensor.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1
        scores = self.text.run(None, {self.text.get_inputs()[0].name: tensor[None]})[0][0]
        if scores.shape[1] != len(self.chars):
            return ""
        ids = scores.argmax(axis=-1)
        kept = [(self.chars[j], float(scores[i, j])) for i, j in enumerate(ids)
                if j and (not i or j != ids[i - 1])]
        if not kept or min(p for c, p in kept if c.strip()) < 0.88:
            return ""
        return propose(context, "".join(c for c, _ in kept))


def propose(context, result):
    """Only repair one doubtful word, preserving numbers, variables and punctuation."""
    old = context.split()
    new = result.split()
    if len(new) != len(old) or len(old) < 3:
        return ""
    diff = [i for i, (a, b) in enumerate(zip(old, new)) if a != b]
    if not diff:
        return "same"
    if len(diff) != 1:
        return ""
    i = diff[0]
    a, b = old[i], new[i]
    if len(a) < 4 or len(a) != len(b) or not a.isalpha() or not b.isalpha():
        return ""
    if not re.fullmatch("[а-яё]{4,48}|[a-z]{4,48}", b):
        return ""
    if sum(x != y for x, y in zip(a, b)) != 1:
        return ""
    return f"{i} {b}"


def main():
    reader = Reader()
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    while True:
        header = src.read(5)
        if len(header) != 5:
            break
        mode, size = struct.unpack(">cI", header)
        if size > MAX_BYTES:
            break
        payload = src.read(size)
        if len(payload) != size:
            break
        reply = ""
        try:
            meta, png = payload.split(b"\n", 1)
            with Image.open(io.BytesIO(png)) as image:
                if image.width * image.height <= 1200000:
                    run = reader.formula if mode == b"M" else reader.line
                    reply = run(image, meta.decode("utf-8"))
        except Exception:
            # No snippets, filenames or model output in service logs.
            reply = ""
        data = reply.encode("utf-8")
        dst.write(struct.pack(">I", len(data)) + data)
        dst.flush()


if __name__ == "__main__":
    main()
