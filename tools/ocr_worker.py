"""Private, sequential CPU recognizer. Only length-prefixed local crops cross stdin."""
import io
import os
import subprocess
import re
import struct
import time
from collections import deque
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


def expression(value, context=""):
    """Parse only supported TeX structures. Return safe Unicode or abstain."""
    if not value or len(value) > 1024 or any(c in value for c in "⟦⟧∕①②③"):
        return ""
    value = value.replace(r"\%", "%")
    value = re.sub(r"\\(?:dots|ldots|cdots)(?![A-Za-z])", "…", value)
    # Accept a font switch on one variable, never a word, command or group.
    # Preserve a token boundary so a preceding command cannot absorb the letter.
    value = re.sub(r"\\(?:mathrm|mathsf)\s*\{\s*([A-Za-z])\s*\}", r" \1 ", value)
    connectors = {"или":"①", "при":"②", "и":"③"}
    value = re.sub(r"\\text\{\s*(или|при|и)\s*\}|(?<=\s)(или|при|и)(?=\s)",
                   lambda m: connectors[m[1] or m[2]], value)
    value = value.replace(r"\mathrm{,}", ",").replace(r"{,}", ",")
    # Decode formatting only. Keep the final whitelist and balance checks.
    value = re.sub(r"(?<=\d)\s*\{\s*,\s*\}\s*(?=\d)", ",", value)
    value = re.sub(r"\\(?:bigg?|Bigg?|left|right)\s*(?=[|()])", "", value)
    value = re.sub(r"\\(?:quad|qquad|textstyle)(?![A-Za-z])|\\[,:;! ]|~", " ", value)
    value = re.sub(r"(?:\\mathop\s*)?\{\s*([=<>])\s*\}", r"\1", value)
    value = re.sub(r"\\(widehat|hat)\s+([a-zA-Z])\b", r"\\\1{\2}", value)
    # Single-cell wrappers only, never flatten matrices or multi-line arrays.
    cell = re.fullmatch(r"\s*\\begin\{array\}\s*\{\s*[lcr]\s*\}\s*\{(.*)\}\s*\\end\{array\}\s*", value)
    if cell and "&" not in value and r"\\" not in value:
        value = cell[1]
    value = re.sub(r"\\([A-Za-z]+)", lambda m: SYMBOLS.get(m[1], m[0]), value)
    value = "".join(value.split()).replace("-", "−")
    # Only remove redundant groups around a single hatted variable.
    value = re.sub(r"\{(\\(?:wide)?hat\{[a-zA-Z]\})\}", r"\1", value)
    value = re.sub(r"\\(?:wide)?hat\{([a-zA-Z])\}", r"\1" + "\u0302", value)
    for symbol, table in [("_", SUB), ("^", SUP)]:
        value = re.sub(re.escape(symbol) + r"(?:\{([0-9]{1,3})\}|([0-9]))",
                       lambda m: (m[1] or m[2]).translate(table), value)
    value = re.sub(r"_\{−([0-9]{1,3})\}", lambda m: "₋"+m[1].translate(SUB), value)
    # Preserve the entire subscript, including the offset in a_{n-1}.
    indices = str.maketrans("inmkxy+-−", "ᵢₙₘₖₓᵧ₊₋₋")
    value = re.sub(r"_(?:\{([inmkxy](?:[+−][0-9]{1,3})?)\}|([inmkxy]))",
                   lambda m: (m[1] or m[2]).translate(indices).translate(SUB), value)
    letters = dict(zip("inmkxy", "ⁱⁿᵐᵏˣʸ"))
    value = re.sub(r"\^(?:\{([inmkxy])\}|([inmkxy]))", lambda m: letters[m[1] or m[2]], value)
    atom = r"[a-zA-Z0-9αβγδΔπθελσ∞̂₀-₉₋₊ᵢₙₘₖₓᵧ⁰¹²³⁴⁵⁶⁷⁸⁹ⁱⁿᵐᵏˣʸ%…().,|=±×·+−≤≥<>≈≠/]"
    def balanced(part):
        stack = []
        previous = ""
        for c in part:
            if c == "(":
                stack.append(c)
            elif c == ")":
                if not stack or stack.pop() != "(":
                    return False
            elif c == "|":
                # After an operator we open a (possibly nested) absolute
                # value. Adjacent closing bars must each have an opener.
                if not previous or previous in "(=±×·+−≤≥<>≈≠/∕⟦":
                    stack.append("|")
                    previous = "("
                    continue
                if not stack or stack.pop() != "|":
                    return False
            previous = c
        return not stack

    def fraction(m):
        if not balanced(m[1]) or not balanced(m[2]):
            return "?"
        return "⟦" + m[1] + "∕" + m[2] + "⟧"
    value = re.sub(r"\\(?:d|t)?frac\{(" + atom + r"+)\}\{(" + atom + r"+)\}", fraction, value)
    value = re.sub(r"\{(⟦[^⟦⟧]+⟧)\}", r"\1", value)
    if not re.fullmatch("(?:" + atom + "|[⟦⟧∕①②③])+", value) or not balanced(value):
        return ""
    if not re.search(r"[a-zA-Z0-9αβγδΔπθελσ∞]", value):
        return ""
    if re.search(r"[=×·±+−<>≥≤≈≠/][.,]?$", value):
        # A display derivation can wrap at a relation. C++ also checks
        # that the next line starts with the same relation.
        relation = {"≤": "<", "≥": ">", "=": "="}.get(value[-1:])
        if not relation or not context.rstrip().endswith(relation) or len(value) < 5:
            return ""
    if re.search(r"[a-zA-Z]{4,}", value) or len(value) > 240:
        return ""
    parts = re.split("[①②③]", value)
    if len(parts) > 1 and any(not part or not re.search(r"[=<>≤≥≠]", part) for part in parts):
        return ""
    for word, token in connectors.items():
        value = value.replace(token, f" {word} ")
    return value


def numeric_tail(value):
    """True/False for an explicit arithmetic equality, None for symbolic math."""
    from decimal import Decimal, localcontext
    m = re.search(r"(?:^|=)([0-9.,+−·×]+)=([0-9]+(?:[.,][0-9]+)?)\.?$", value)
    if not m:
        return None
    left, right = (part.replace(",", ".") for part in m.groups())
    number = r"[0-9]+(?:\.[0-9]+)?"
    if not re.fullmatch(r"−?" + number + "(?:[+−·×]" + number + ")*", left):
        return False
    with localcontext() as ctx:
        ctx.prec = 512
        total = Decimal(0)
        for term in left.replace("−", "+-").split("+"):
            if not term:  # leading negative
                continue
            product = Decimal(1)
            for factor in re.split("[×·]", term):
                product *= Decimal(factor)
            total += product
        return total == Decimal(right)


def normalize(value):
    return re.sub(r"(?<=[0-9])\.(?=[0-9])", ",", value).rstrip(".,")


def count_plus_minus(crop):
    """Distinguish ± from + using its lower bar before overriding text OCR."""
    if crop is None:
        return 0
    gray = np.asarray(crop.convert("L"))
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count = 0
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if h < 12 or not .8 * h < w < 1.4 * h:
            continue
        patch = mask[y:y+h, x:x+w]
        rows = patch.mean(axis=1)
        cols = patch.mean(axis=0)
        if (rows[h//3:2*h//3].max() > .65 and rows[4*h//5:].max() > .65
                and cols[w//3:2*w//3].max() > .70):
            count += 1
    return count


def verified_product(value, context, seen, predicted):
    """One uncertain operand digit, with an independently fixed product."""
    if len(seen) != 3 or len(predicted) != 3 or seen[-1] != predicted[-1]:
        return False
    # A dash can represent a misread product dot only if both engines
    # also saw a symbolic product before the numerical substitution.
    separator = re.search(r"\d[.,]\d+\s*([^\s\d])\s*\d+[.,]\d+", context)
    if not separator or separator[1] not in "·×*":
        symbolic = value.rsplit("=", 2)
        if not (separator and separator[1] in "-−—–" and context.count("=") >= 2
                and len(symbolic) == 3 and re.search(r"[·×]", symbolic[0])
                and re.search(r"[-−—–]", context.rsplit("=", 2)[0])):
            return False
    if not re.search(r"(?:^|=)\d+[.,]\d+[·×]\d+[.,]\d+=\d+[.,]\d+\.?$", value):
        return False
    if any(len(a) != len(b) or a.index(",") != b.index(",")
           for a, b in zip(seen, predicted)):
        return False
    # Zero multiplication cannot disambiguate an operand.
    if any(not re.search("[1-9]", number) for number in predicted):
        return False
    return sum(x != y for a, b in zip(seen, predicted) for x, y in zip(a, b)) == 1


def anchored_integers(value, context):
    """Match literal terms, allowing OCR noise inside symbolic variable names."""
    terms = r"(?<!\d)(\d+)\s*([+−-])"
    expected = re.findall(terms, value)
    if len(expected) < 3 or len(expected) != len(re.findall(r"\d+", value)):
        return False
    # A missing operator on the last RHS is tolerable only if earlier terms
    # and the last literal immediately after '=' still agree.
    lhs, eq, rhs = context.translate(str.maketrans("-—–", "−−−")).partition("=")
    if (("<" in lhs and "≤" not in value and "<" not in value)
            or (">" in lhs and "≥" not in value and ">" not in value)):
        return False
    if not eq or "=" in rhs or value.count("=") != 1:
        return False
    if re.findall(terms, lhs) != expected[:-1] or re.findall(terms, rhs):
        return False
    final = re.fullmatch(r"\s*\|?\s*(\d+)\s+[\w()̂]+\s*\|[.,]?\s*", rhs)
    return bool(final and final[1] == expected[-1][0]
                and re.match(r"\|\d+[+−]", value.split("=")[1])
                and len(re.findall(terms, value.split("=")[1])) == 1)


def terminal_fraction(value, other, crop):
    """Check a complete fraction against a second engine and the right margin."""
    core = normalize(value)
    if (crop is None or not re.fullmatch(r"[≤≥]?⟦[^⟦⟧]+∕[^⟦⟧]+⟧", core)
            or "̂" not in core or "|" not in core):
        return False
    if normalize(other) == core:
        return True
    # Rapid occasionally adds a phantom factor beyond the fraction bar.
    if not re.fullmatch(re.escape(core) + r"[·×][a-zA-Z]̂?[⁰¹²³⁴⁵⁶⁷⁸⁹]*", normalize(other)):
        return False
    gray = np.asarray(crop.convert("L"))
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = gray.shape
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    bars = [x+width for x,y,width,height,_ in stats
            if width > .65*w and width > 10*height and .3*h < y < .7*h]
    if len(bars) != 1 or w-bars[0] > .25*h:
        return False
    return not any(x >= bars[0] and (height > .08*h or width > .08*h)
                   for x,y,width,height,_ in stats)


def verified_symbols(value, context, crop, independent):
    """Match isolated literals to ink when OCR also read variables as digits."""
    if crop is None or crop.height < 24 or not re.fullmatch(
            r"[A-Za-zα-ωΔ̂01=<>≤≥±+−·()]+[.,]?", value):
        return False
    # A missing zero in a simple comparison needs both decoders. Do not
    # override a different number, a sign or a contradictory inequality.
    condition = re.fullmatch(r"[a-zA-Z]̂?([<>])0[.,]?", value)
    if condition:
        opposite = ">" if condition[1] == "<" else "<"
        if not independent or re.search(r"[0-9+−=≤≥-]", context) or opposite in context:
            return False
    else:
        # Match every integer immediately inside parentheses, in order.
        # Require both renderings of each sign to agree with the pixels.
        anchors = re.findall(r"\(1([+−±])", value)
        if not anchors or len(anchors) != len(re.findall(r"[01]", value)):
            return False
        hints = re.findall(r"\(\s*(\d+)\s*([+−±-]?)", context.replace("-", "−"))
        if len(hints) != len(anchors) or any(
                n != "1" or (op != sign and not (sign == "±" and not op and independent))
                for (n, op), sign in zip(hints, anchors)):
            return False
        if not independent and (len(anchors) < 2 or not re.search("[≤≥<>]", value)
                                or not re.search("[<>≤≥]", context)):
            return False
        if ("<" in context and not re.search("[<≤]", value)) or (
                ">" in context and not re.search("[>≥]", value)):
            return False
    mask = cv2.threshold(np.asarray(crop.convert("L")), 0, 1,
                         cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    # Group vertically stacked strokes (hats, relations) by x overlap.
    # Touching symbols, clipping or unaccounted marks veto the override.
    spans = []
    for x, y, w, h, area in sorted(cv2.connectedComponentsWithStats(mask)[2][1:].tolist()):
        if min(x, y, crop.width-x-w, crop.height-y-h) <= 0 or area < 3:
            return False
        if spans and x < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], x+w)
        else:
            spans.append([x, x+w])
    symbols = value.replace("̂", "")
    if len(spans) != len(symbols):
        return False
    if not condition and not independent:
        # Without the other engine, require repeated symbolic operands
        # of matching shape. Different digits cannot serve as two copies.
        terms = list(re.finditer(r"\(1[+−±]([A-Za-zα-ωΔ])\)", symbols))
        if len(terms) != len(anchors) or len({t[1] for t in terms}) != 1:
            return False
        operands = []
        for term in terms:
            a, b = spans[term.start(1)]
            patch = mask[:, a:b]
            _, y, w, h = cv2.boundingRect(patch)
            operands.append(cv2.resize(patch[y:y+h], (24, 32), interpolation=cv2.INTER_NEAREST))
        if any(np.mean(p != operands[0]) > .12 for p in operands[1:]):
            return False
    for char, (left, right) in zip(symbols, spans):
        if char not in "01+−±<>":
            continue
        band = mask[:, left:right]
        _, y, w, h = cv2.boundingRect(band)
        ink = band[y:y+h]
        if char in "01" and (h < 16 or h < .4*crop.height or not .25*h < w < .8*h):
            return False
        if char == "1":
            if ink.mean(0).max() < .9 or ink[-h//5:].mean(1).max() < .7:
                return False
        if char == "0":
            contours, _ = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) != 2 or min(map(cv2.contourArea, contours)) < .22*w*h:
                return False
        if char in "<>":
            if h < 12 or not .65*h < w < 1.4*h:
                return False
            mid = np.where(ink[h*2//5:h*3//5])[1]
            if not len(mid) or (mid.mean() < w/2) != (char == "<"):
                return False
        if char == "−" and (w < 4*h or ink.mean() < .65):
            return False
        if char in "+±":
            if h < 12 or not .7*h < w < 1.4*h or ink.mean(0).max() < .75:
                return False
            rows = ink.mean(1)
            if rows[h//4:3*h//4].max() < .7 or (rows[4*h//5:].max() > .65) != (char == "±"):
                return False
    return True


def validate(value, context, votes, crop, *, independent=False, fraction_checked=False, paired=False):
    if not value or re.search(r"[0-9][a-zA-Z]{2}", value):
        return ""
    if (value.startswith(("×", "·", "/")) or context.count("=") > value.count("=")
            or re.search(r"[+×·=]{2}", value)):
        return ""
    exact = numeric_tail(value)
    if exact is False:
        return ""
    # A bad OCR result may veto a correct multiplication. Override only
    # after three votes, exact arithmetic and independent input agreement.
    decimal = r"[0-9]+[.,][0-9]+"
    if exact:
        # Rejoin a split decimal result only if all digits can be verified.
        context = re.sub(r"(\d+[.,]\d+)\s+(\d+)(?=\.?\s*$)", r"\1\2", context)
    numbers = re.findall(decimal, context)
    seen = list(map(normalize, numbers))
    predicted = list(map(normalize, re.findall(decimal, value)))
    verified = (votes >= 3 and exact and len(predicted) >= 3 and
                len(predicted) == len(seen) and
                seen[:-1] == predicted[:-1] and len(seen[-1]) == len(predicted[-1]) and
                sum(a != b for a, b in zip(seen[-1], predicted[-1])) <= 1)
    product = (independent and exact and not re.search(r"[+÷/]", context) and
               verified_product(value, context, seen, predicted))
    if product:
        # Keep model digits, never copy the differing digit from text OCR.
        numbers = [v.replace(",", "," if "," in old else ".")
                   for v, old in zip(predicted, numbers)]
        verified = True
    if predicted:
        if seen != predicted and not verified:
            return ""
        if verified and seen != predicted:
            numbers[-1] = predicted[-1].replace(",", "," if "," in numbers[0] else ".")
        originals = iter(numbers)
        value = re.sub(decimal, lambda _: next(originals), value)
        if value[-1] in ".," and context.strip()[-1:] in (".", ","):
            value = value[:-1] + context.strip()[-1]
    elif numbers:
        return ""
    elif re.search("[0-9]", value):
        digits = re.findall("[0-9]+", value)
        if digits != re.findall("[0-9]+", context) and not fraction_checked and not (
                paired and verified_symbols(value, context, crop, independent)):
            # In noisy absolute values OCR can turn variables into digits.
            # Only trust repeated integer terms anchored by the same
            # following operator. Never drop a conflicting literal.
            if votes < 3 or "̂" not in value or "|" not in value or numbers:
                return ""
            terms = r"(?<!\d)(\d+)\s*([+−-])"
            anchored = re.findall(terms, value)
            matched = (len(anchored) >= 2 and len(anchored) == len(digits)
                       and anchored == re.findall(terms, context.replace("-", "−")))
            if not matched and not (independent and anchored_integers(value, context)):
                return ""
    for sign, symbol in [(r"[-−]", "−"), (r"\+", "+")]:
        visible = re.findall(r"(?<=[a-zA-Z0-9])\s*" + sign + r"\s*(?=[a-zA-Z0-9])", context)
        count = value.count(symbol)
        if (symbol == "+" and votes >= 3 and "±" in value
                and count_plus_minus(crop) == value.count("±")):
            count += value.count("±")
        if len(visible) > count and not verified:
            return ""
    return value


def consensus(readings, context, crop=None, *, pix_count=0):
    groups = {}
    for raw in readings:
        value = expression(raw, context)
        if value:
            groups.setdefault(normalize(value), []).append(value)
    if not groups:
        return ""
    winner = max(groups.values(), key=len)
    if len(winner) < 2 or sum(len(g) == len(winner) for g in groups.values()) > 1:
        return ""
    paired = (pix_count == 2 and len(readings) >= 2 and
              all(normalize(expression(v, context)) == normalize(winner[0])
                  for v in readings[:2]))
    other = expression(readings[-1], context) if paired and len(readings) > 2 else ""
    independent = paired and normalize(other) == normalize(winner[0])
    checked = (paired and len(readings) > 2 and not context.strip() and re.search("[0-9]", winner[0])
               and terminal_fraction(winner[0], other, crop))
    return validate(winner[0], context, len(winner), crop,
                    independent=independent, fraction_checked=checked, paired=paired)


def checked_reading(first, second, context):
    return consensus([first, second], context)


def clean_crop(crop):
    """Remove a separated edge shadow, never an internal fraction bar."""
    g = np.asarray(crop.convert("L"))
    h, w = g.shape
    if w < 3 * h or h < 24:
        return Image.fromarray(g)
    paper = np.median(g)
    rows = np.median(g, axis=1)
    dark = rows < paper - 14
    # Look only at the two margins. Keep the last clear row as padding.
    def margin(a, mask):
        stripe = np.flatnonzero(mask[:h // 6])
        if len(stripe) < 3 or stripe[0] > h // 18:
            return 0
        edge = int(stripe[-1]) + 1
        blank = np.flatnonzero(np.min(a[edge:edge + max(4, h // 14)], axis=1) > paper - 18)
        return edge + int(blank[0]) if len(blank) else 0
    top = margin(g, dark)
    bottom = margin(g[::-1], dark[::-1])
    return Image.fromarray(g[top:h-bottom])


def deskew(crop):
    """Estimate a small common tilt from the horizontal projection of the ink."""
    g = np.asarray(crop)
    h, w = g.shape
    if w < 4 * h or w < 240 or h < 8:
        return crop
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    y, x = np.nonzero(ink)
    if len(x) < 120:
        return crop
    step = max(1, len(x) // 16000)
    x, y = x[::step] - w / 2, y[::step] + w // 12 + 2
    def score(angle):
        profile = np.bincount(np.rint(y - x * np.tan(np.deg2rad(angle))).astype(int)).astype(float)
        return profile @ profile
    angles = np.arange(-3, 3.01, .25)
    angle = max(angles, key=score)
    if abs(angle) < .5 or score(angle) < score(0) * 1.07:
        return crop
    return crop.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True,
                       fillcolor=int(np.median(g)))


def scaled(crop):
    crop = ImageOps.autocontrast(crop.convert("L"))
    scale = min(3, 1536 / max(crop.size))
    return crop.resize(tuple(max(1, round(d * scale)) for d in crop.size), Image.Resampling.LANCZOS)


def variants(crop, numeric=False):
    clean = clean_crop(crop)
    base = scaled(clean)
    for t in (145, 165):
        yield base.point(lambda v: 255 if v > t else 0)
    # Retry only on disagreement. Estimate the background over a wider
    # neighbourhood than a glyph stroke, so faint ink survives a gradient.
    flat = scaled(deskew(clean))
    gray = np.asarray(flat)
    bg = cv2.dilate(gray, np.ones((17, 17), np.uint8))
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    _, binary = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    yield Image.fromarray(binary)
    # Retain unrotated retries: interpolation can erase thin minus signs.
    for t in ((130, 180, 190) if numeric else (130, 180)):
        yield base.point(lambda v: 255 if v > t else 0)


def separators(crop):
    """Find isolated equals signs or Cyrillic и between mathematical clauses."""
    w, h = crop.size
    if h < 20 or w < 3 * h:
        return []
    gray = np.asarray(crop.convert("L"))
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    if len(stats) > 400:
        return []
    bars = []
    joins = []
    for x, y, width, height, area in stats:
        if not (.08*w < x and x+width < .92*w):
            continue
        band = ink[:, x:x+width]
        if (w >= 6*h and .13*h < width < .45*h and width >= 6*height
                and .32*h < y < .68*h and area >= .60*width*height):
            bars.append((x, y, width, height))
        if not (.22*h < height < .6*h and .65*height < width < 1.18*height):
            continue
        if np.count_nonzero(band) != area or not .28*w < x < .72*w:
            continue
        # The conjunction has two vertical stems and a rising diagonal.
        glyph = cv2.resize(band[y:y+height], (12, 12), interpolation=cv2.INTER_AREA) > 127
        if (glyph[:, :3].mean(axis=0).max() > .85 and glyph[:, -3:].mean(axis=0).max() > .85
                and np.fliplr(glyph)[2:10, 2:10].trace() >= 6
                and glyph[:3, 3:6].mean() < .18 and glyph[-3:, 6:9].mean() < .18):
            joins.append((x, x+width, " и "))
    cuts = []
    for x, y, width, height in bars:
        for u, v, length, depth in bars:
            if (abs(x-u) <= .1*width and abs(width-length) <= .1*width
                    and .18*width <= v-y <= .45*width and v > y+height
                    and np.count_nonzero(ink[:, x:x+width]) ==
                    np.count_nonzero(ink[y:v+depth, x:x+width])):
                cuts.append((min(x,u), max(x+width,u+length), "="))
    # Only split chains containing long fraction bars. Plain arithmetic
    # benefits more from seeing the full equation (including its result).
    if not any(width > h and width > 6*height for _, _, width, height, _ in stats):
        cuts = []
    cuts = sorted(joins or cuts)
    if not 1 <= len(cuts) <= 3:
        return []
    gap = max(2, h//18)
    if any(ink[:, a-gap:a].any() or ink[:, b:b+gap].any() for a, b, _ in cuts):
        return []
    return cuts


def chunks(crop, cuts):
    start = 0
    for a, b, _ in cuts:
        yield crop.crop((start, 0, a, crop.height))
        start = b
    yield crop.crop((start, 0, crop.width, crop.height))


class PixReader:
    """Formula recognizer. Only load the pinned, local, non-KV ONNX pair."""
    def __init__(self, path):
        from tokenizers import Tokenizer
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1

        def session(name):
            return ort.InferenceSession(str(path / name), opts, providers=["CPUExecutionProvider"])

        self.encoder = session("encoder_model.onnx")
        # Opt-in only. A partial export always falls back to the original decoder.
        self.context = None
        if all((path / "cache" / name).is_file() for name in ("context.onnx", "step.onnx")):
            try:
                self.decoder = session("cache/step.onnx")
                self.context = session("cache/context.onnx")
            except Exception:
                self.context = None
        if self.context is None:
            self.decoder = session("decoder_model.onnx")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))

    def __call__(self, image, deadline):
        image = image.convert("RGB").resize((384, 384), Image.Resampling.BICUBIC)
        tensor = np.asarray(image, np.float32).transpose(2, 0, 1) / 127.5 - 1
        states = self.encoder.run(None, {"pixel_values": tensor[None]})[0]
        ids = [1]
        if self.context is not None:
            if time.monotonic() >= deadline:
                return ""
            # Both caches are local to this specific image and discarded on return.
            projected = self.context.run(None, {"encoder_hidden_states": states})
            feed = {v.name: x for v, x in zip(self.context.get_outputs(), projected)}
            past = [np.empty((8, 0, 32), np.float32)] * 12
        for position in range(256):
            if time.monotonic() >= deadline:
                return ""
            if self.context is None:
                logits = self.decoder.run(["logits"], {"input_ids": np.asarray([ids], np.int64),
                                                        "encoder_hidden_states": states})[0]
            else:
                feed["input_ids"] = np.array([[ids[-1]]], dtype=np.int64)
                feed["position"] = np.array([[position + 2]], dtype=np.int64)
                for index, value in enumerate(past):
                    feed[f"past_{index}"] = value
                logits, *past = self.decoder.run(None, feed)
            token = int(logits[0, -1].argmax())
            if token == 2:
                return self.tokenizer.decode(ids)
            ids.append(token)
        return ""  # Never vote with a truncated prediction.


def drawing(value):
    directory = ROOT.parent / "math"
    if not (directory / "node").is_file() or len(value) > 240:
        return ""
    try:
        data = subprocess.run([directory / "node", directory / "render.cjs"],
                              input=value.encode(), stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env={}, timeout=3, check=True).stdout
        return data.decode("ascii") if len(data) <= 524288 else ""
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""


class Reader:
    def __init__(self):
        self.text = self.math = None
        self.retries = deque()
        self.secondary = None
        self.retry_pix_at = 0.
        self.detector = None
        self.window = int(os.environ.get("LECTURE2PDF_OCR_SECONDS", "60"))
        self.extra_limit = 5 + .5 * (self.window - 25)

    def detect(self, image):
        # -I excludes the script directory. Only load helpers from the installed worker.
        if self.detector is None:
            directory = str(ROOT.parent)
            if directory not in sys.path:
                sys.path.append(directory)
            import formula_detector
            model = formula_detector.load_model(ROOT.parent / "pix2text-mfd-1.5.onnx")
            self.detector = formula_detector, model
        mfd, model = self.detector
        page = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        tensor, transform = mfd.letterbox(page)
        output, = model.run(["output0"], {"images": tensor})
        boxes = mfd.decode(output, transform, image.size, .25)
        # A valid empty detection is different from a missing model.
        return "OK" + "".join(" %d %d %d %d" % tuple(b["bounds"]) for b in boxes[:24])

    def retry_remaining(self, now):
        # At maximum quality LocalModels.startPage owns the per-slide deadline.
        if self.window == 120:
            return self.window
        # Keep the first two passes available for later expressions on slow
        # CPUs. Charge only extra passes, never reset at a request boundary.
        while self.retries and self.retries[0][0] <= now - self.window:
            self.retries.popleft()
        return self.extra_limit - sum(cost for _, cost in self.retries)

    def retry_available(self, now):
        return self.retry_remaining(now) > 0

    def pix_pass(self, sample, seconds, deadline=None):
        directory = ROOT.parent / "pix"
        if self.secondary is False and time.monotonic() >= self.retry_pix_at:
            self.secondary = None
        if self.secondary is False or (self.secondary is None and not directory.is_dir()):
            return ""
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            return ""
        deadline = min(now + seconds, deadline) if deadline is not None else now + seconds
        try:
            if self.secondary is None:
                self.secondary = PixReader(directory)
            return self.secondary(sample, deadline)
        except Exception:
            self.retry_pix_at = time.monotonic() + 30
            self.secondary = False
            return ""

    def segmented(self, crop, hint, cuts, deadline=None):
        # Each part must survive two independent image preparations.
        parts = []
        for part in chunks(crop, cuts):
            clean = clean_crop(part)
            raw = self.pix_pass(clean, 16, deadline)
            context = hint if len(parts) == len(cuts) else ""
            # For a segmented chain the page-level continuesBelow check
            # must still confirm a trailing relation on the next line.
            if not hint.strip() and len(parts) == len(cuts) and cuts[0][2] == "=":
                tail = raw.rstrip()
                if tail.endswith("="):
                    context = "="
                elif re.search(r"\\le(?:q(?:slant)?)?$", tail):
                    context = "<"
            value = expression(raw, context)
            if not value:
                return ""
            alternate = scaled(deskew(clean))
            if alternate.size == clean.size:
                return ""
            check = expression(self.pix_pass(alternate, 16, deadline), context)
            if normalize(value) != normalize(check):
                return ""
            parts.append(value)
        mixed = cuts[0][2] == " и "
        if mixed and not all(re.fullmatch(r"[a-zA-Z]̂?[≠=<>≤≥]−?\d+", v) for v in parts):
            return ""
        joined = parts[0]
        for (_, _, sign), part in zip(cuts, parts[1:]):
            if joined.endswith(("=", "≤", "≥")) or part.startswith(("=", "≤", "≥")):
                return ""
            joined += sign + part
        if len(joined) > 240:
            return ""
        if mixed and not re.search(r"\d", hint):
            # Reject extra operators even when text OCR missed all digits.
            if any(hint.count(op) > joined.count(op) for op in ("=", "+", "−", "-")):
                return ""
            return joined
        return validate(joined, hint, 2, crop)

    def second_opinion(self, crop, hint, readings):
        for attempt in range(2):
            start = time.monotonic()
            remaining = self.retry_remaining(start)
            if remaining <= 0:
                break
            sample = clean_crop(crop)
            if attempt:
                sample = scaled(deskew(sample))
                if sample.size == crop.size:
                    break
            result = self.pix_pass(sample, min(8, remaining))
            end = time.monotonic()
            if self.window != 120:
                self.retries.append((end, end - start))
            if not result:
                break
            readings.append(result)
            accepted = consensus(readings, hint, crop)
            if accepted:
                return accepted
        return ""

    def formula(self, crop, hint, discover=False):
        expected = canonical(hint)
        if not discover and not expected:
            return ""
        readings = []
        quality = discover and self.window == 120
        retry_deadline = None
        if quality:
            # Retrying without text hints has diminishing returns. Leave time for the rest of the
            # page. The parent still enforces the absolute slide deadline.
            if not hint.strip() and crop.width >= 3 * crop.height:
                retry_deadline = time.monotonic() + self.window / 4
            cuts = separators(crop)
            if (cuts and (self.secondary is not False or time.monotonic() >= self.retry_pix_at)
                    and (self.secondary is not None or (ROOT.parent / "pix").is_dir())):
                accepted = self.segmented(crop, hint, cuts, retry_deadline)
                if accepted or cuts[0][2] == " и ":
                    return accepted
            clean = clean_crop(crop)
            seconds = 16 if crop.width >= 3 * crop.height else 8
            first = self.pix_pass(clean, seconds, retry_deadline)
            if first:
                readings.append(first)
                alternate = scaled(deskew(clean))
                # Unsupported matrices cannot supply a valid second vote
                # for the same structure. Go straight to the other engine.
                if alternate.size != clean.size and r"\begin{matrix}" not in first:
                    second = self.pix_pass(alternate, seconds, retry_deadline)
                    if second:
                        readings.append(second)
                        accepted = consensus(readings, hint, crop, pix_count=2)
                        if accepted:
                            return accepted
        if retry_deadline is not None and time.monotonic() >= retry_deadline:
            return ""
        pix_count = len(readings)
        if self.math is None:
            files = [ROOT / f for f in ("image_resizer.onnx", "encoder.onnx", "decoder.onnx", "tokenizer.json")]
            if not all(p.is_file() for p in files):
                return ""
            from rapid_latex_ocr import LaTeXOCR
            self.math = LaTeXOCR(image_resizer_path=files[0], encoder_path=files[1],
                                  decoder_path=files[2], tokenizer_json=files[3])
            self.math.encoder_decoder.max_seq_len = 160
        if discover:
            samples = variants(crop, numeric=len(re.findall(r"\d+[.,]\d+", hint)) >= 3)
        else:
            base = scaled(crop)
            samples = (base.point(lambda v: 255 if v > t else 0) for t in (145, 165))
        attempted = set()
        for index, sample in enumerate(samples):
            extra = index >= 2
            start = time.monotonic()
            if retry_deadline is not None and start >= retry_deadline:
                break
            if extra and not self.retry_available(start):
                break
            data = io.BytesIO()
            sample.save(data, "PNG")
            payload = data.getvalue()
            if quality:
                if payload in attempted:
                    continue
                attempted.add(payload)
            pred, _ = self.math(payload)
            if extra:
                end = time.monotonic()
                if self.window != 120:
                    self.retries.append((end, end - start))
            if discover:
                readings.append(pred)
                if quality:
                    # If text OCR missed all digits, require both engines and
                    # both Pix views for a single decimal assignment. Never
                    # override even one contradictory digit or operator.
                    if pix_count == 2 and not re.search(r"[0-9+−-]", hint) and hint.count("=") <= 1:
                        value = expression(pred, hint)
                        if (re.fullmatch(r"[a-zA-Z]̂?[₀-₉]?=\d+[.,]\d+[.,]?", value)
                                and all(normalize(expression(v, hint)) == normalize(value)
                                        for v in readings[:2])):
                            return expression(readings[0], hint)
                    accepted = consensus(readings, hint, crop, pix_count=pix_count)
                    if accepted:
                        return accepted
                    # A third identical valid parse already reached every
                    # voting threshold. More votes cannot repair a veto.
                    if len(readings) >= 3:
                        last = normalize(expression(pred, hint))
                        if last and all(normalize(expression(r, hint)) == last for r in readings):
                            return ""
                elif len(readings) == 2:
                    accepted = consensus(readings, hint, crop) or self.second_opinion(crop, hint, readings)
                    if accepted:
                        return accepted
            else:
                readings.append(canonical(pred))
        if not discover:
            if readings == [expected, expected]:
                return "match"
            if readings[0] and readings[0] == readings[1]:
                return "conflict"
            return ""
        return consensus(readings, hint, crop)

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
    # A one-letter conjunction in a parenthesized enumeration. All digits,
    # delimiters and the surrounding Russian prose must agree verbatim.
    if (re.fullmatch("[a-z]", a) and b == "и" and re.search("[а-яё]{3,}", context)
            and re.search(r"\(\d+(?:,\s*\d+){2,}$", " ".join(old[:i]))
            and i + 1 < len(old) and re.fullmatch(r"\d+\)[.,;:]?", old[i+1])):
        return f"{i} {b}"
    if len(a) < 4 or len(a) != len(b) or not a.isalpha() or not b.isalpha():
        return ""
    if not re.fullmatch("[а-яё]{4,48}|[a-z]{4,48}", b):
        return ""
    if sum(x != y for x, y in zip(a, b)) != 1:
        return ""
    return f"{i} {b}"


def recognize(reader, mode, meta, png):
    with Image.open(io.BytesIO(png)) as image:
        if image.width * image.height <= 1200000:
            if mode == b"D":
                return reader.detect(image)
            if mode == b"S" and reader.detector is not None:
                from formula_connectors import split_bounds
                parts = split_bounds(np.asarray(image.convert("L")), (0, 0, *image.size))
                if parts:
                    left, word, right = parts
                    return f"{left[2]} {right[0]} {word['text']}"
                return ""
            if mode in (b"M", b"F"):
                return reader.formula(image, meta.decode("utf-8"), mode == b"F")
            elif mode in (b"T", b"H"):
                return reader.line(image, meta.decode("utf-8"), mode == b"H")
    return ""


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
            if mode == b"R":
                reply = drawing(meta.decode("utf-8"))
            else:
                reply = recognize(reader, mode, meta, png)
        except Exception:
            # No snippets, filenames or model output in service logs.
            reply = ""
        data = reply.encode("utf-8")
        dst.write(struct.pack(">I", len(data)) + data)
        dst.flush()


if __name__ == "__main__":
    main()
