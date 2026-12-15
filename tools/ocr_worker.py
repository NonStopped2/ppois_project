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


# This is a closed alphabet, not an interpreter. Preserve grouping when flattening
# fractions for text export. Braces that we do not understand fail closed.
SYMBOLS = {
    "Delta": "Δ", "delta": "δ", "alpha": "α", "beta": "β", "gamma": "γ",
    "theta": "θ", "pi": "π", "sigma": "σ", "lambda": "λ", "epsilon": "ε",
    "le": "≤", "ge": "≥", "leqslant": "≤", "geqslant": "≥", "leq": "≤", "geq": "≥", "ne": "≠", "neq": "≠",
    "pm": "±", "times": "×", "cdot": "·", "approx": "≈", "vert": "|", "infty": "∞",
}
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def expression(value):
    """Parse only supported TeX structures. Return safe Unicode or abstain."""
    if not value or len(value) > 1024 or any(c in value for c in "⟦⟧∕"):
        return ""
    value = value.replace(r"\mathrm{,}", ",").replace(r"{,}", ",")
    value = re.sub(r"\\(?:left|right)(?=[()|])|\\[,;! ]", "", value)
    value = re.sub(r"\\([A-Za-z]+)", lambda m: SYMBOLS.get(m[1], m[0]), value)
    value = "".join(value.split()).replace("-", "−")
    # Only remove redundant groups around a single hatted variable.
    value = re.sub(r"\{(\\(?:wide)?hat\{[a-zA-Z]\})\}", r"\1", value)
    value = re.sub(r"\\(?:wide)?hat\{([a-zA-Z])\}", r"\1" + "\u0302", value)
    for symbol, table in [("_", SUB), ("^", SUP)]:
        value = re.sub(re.escape(symbol) + r"(?:\{([0-9]{1,3})\}|([0-9]))",
                       lambda m: (m[1] or m[2]).translate(table), value)
    atom = r"[a-zA-Z0-9αβγδΔπθελσ∞̂₀-₉⁰¹²³⁴⁵⁶⁷⁸⁹().,|=±×·+−≤≥<>≈≠/]"
    def balanced(part):
        depth = 0
        for c in part:
            depth += (c == "(") - (c == ")")
            if depth < 0:
                return False
        return depth == 0 and part.count("|") % 2 == 0 and "||" not in part

    def fraction(m):
        if not balanced(m[1]) or not balanced(m[2]):
            return "?"
        return "⟦" + m[1] + "∕" + m[2] + "⟧"
    value = re.sub(r"\\(?:d|t)?frac\{(" + atom + r"+)\}\{(" + atom + r"+)\}", fraction, value)
    if not re.fullmatch("(?:" + atom + "|[⟦⟧∕])+", value) or not balanced(value):
        return ""
    if not re.search(r"[a-zA-Z0-9αβγδΔπθελσ∞]", value) or re.search(r"[=×·±+−<>≥≤≈≠/][.,]?$", value):
        return ""
    if re.search(r"[a-zA-Z]{4,}", value) or len(value) > 240:
        return ""
    return value


def checked_reading(first, second, context):
    a, b = expression(first), expression(second)
    if not a or not b or re.search(r"[0-9][a-zA-Z]{2}", a):
        return ""
    if a.startswith(("×", "·", "/")) or context.count("=") > a.count("=") or re.search(r"[+×·=]{2}", a):
        return ""
    # Do not let two identical model guesses silently replace a clear minus
    # (especially a short stroke in a fraction denominator) by multiplication.
    for sign, symbol in [("[-−]", "−"), (r"\+", "+")]:
        visible = re.findall(r"(?<=[a-zA-Z0-9])\s*" + sign + r"\s*(?=[a-zA-Z0-9])", context)
        if len(visible) > a.count(symbol):
            return ""

    def decimals(v):
        return re.findall(r"[0-9]+[.,][0-9]+", v)

    # Decimal comma and point are equivalent only if independently confirmed
    # by the original numeric strings. Do not repair missing zeros.
    if not decimals(a) and re.search("[0-9]", a):
        if re.findall("[0-9]+", a) != re.findall("[0-9]+", context):
            return ""
    if decimals(a):
        numbers = decimals(context)
        normalize = lambda v: re.sub(r"(?<=[0-9])[.](?=[0-9])", ",", v)
        if [normalize(n) for n in numbers] != [normalize(n) for n in decimals(a)]:
            return ""
        if normalize(a).rstrip(".,") != normalize(b).rstrip(".,"):
            return ""
        from_original = iter(numbers)
        a = re.sub(r"[0-9]+[.,][0-9]+", lambda _: next(from_original), a)
        if a[-1] in ".," and context.strip()[-1:] in (".", ","):
            a = a[:-1] + context.strip()[-1]
    elif a != b:
        return ""
    # When a numeric equality is present, also require exact arithmetic.
    arithmetic = re.search(r"(?:^|=)([0-9.,+−·×]+)=([0-9]+(?:[.,][0-9]+)?)\.?$", a)
    if arithmetic:
        from decimal import Decimal, localcontext
        with localcontext() as ctx:
            ctx.prec = 512
            left, right = (part.replace(",", ".") for part in arithmetic.groups())
            try:
                total = sum(product_decimal(term, Decimal)
                            for term in left.replace("−", "+-").split("+") if term)
                if total != Decimal(right):
                    return ""
            except ArithmeticError:
                return ""
    return a


def product_decimal(term, decimal):
    result = decimal(1)
    for factor in re.split("[×·]", term):
        result *= decimal(factor)
    return result


class Reader:
    def __init__(self):
        self.text = self.math = None

    def formula(self, crop, hint, discover=False):
        expected = canonical(hint)
        if not discover and not expected:
            return ""
        readings = []
        if self.math is None:
            from rapid_latex_ocr import LaTeXOCR
            files = [ROOT / f for f in ("image_resizer.onnx", "encoder.onnx", "decoder.onnx", "tokenizer.json")]
            if not all(p.is_file() for p in files):
                return ""
            self.math = LaTeXOCR(image_resizer_path=files[0], encoder_path=files[1],
                                  decoder_path=files[2], tokenizer_json=files[3])
            self.math.encoder_decoder.max_seq_len = 160
        crop = ImageOps.autocontrast(crop.convert("L"))
        scale = min(3, 1536 / max(crop.size))
        crop = crop.resize(tuple(max(1, round(d * scale)) for d in crop.size), Image.Resampling.LANCZOS)
        for threshold in (145, 165):
            data = io.BytesIO()
            crop.point(lambda v: 255 if v > threshold else 0).save(data, "PNG")
            pred, _ = self.math(data.getvalue())
            if discover:
                readings.append(pred)
            else:
                readings.append(canonical(pred))
        if not discover:
            if readings == [expected, expected]:
                return "match"
            if readings[0] and readings[0] == readings[1]:
                return "conflict"
            return ""
        return checked_reading(*readings, hint)

    def line(self, crop, context, heading=False):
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
        if heading:
            text = "".join(c for c, _ in kept).strip()
            scores = [p for c, p in kept if c.strip()]
            if (len(scores) >= 4 and min(scores) >= .70 and sum(scores)/len(scores) >= .94
                    and sum(c.isalpha() for c in text) >= .65 * len(text)
                    and re.fullmatch(r"[\w .,–—:?!()\-]{4,160}", text)):
                return text
            return ""
        if not kept or min((p for c, p in kept if c.strip()), default=0) < .88:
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
                    if mode in (b"M", b"F"):
                        reply = reader.formula(image, meta.decode("utf-8"), mode == b"F")
                    elif mode in (b"T", b"H"):
                        reply = reader.line(image, meta.decode("utf-8"), mode == b"H")
        except Exception:
            # No snippets, filenames or model output in service logs.
            reply = ""
        data = reply.encode("utf-8")
        dst.write(struct.pack(">I", len(data)) + data)
        dst.flush()


if __name__ == "__main__":
    main()
