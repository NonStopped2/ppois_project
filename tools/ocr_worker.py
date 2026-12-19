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
    if re.search(r"\.\s*\\(?:quad|qquad)\s*[a-zA-Z]\s*$", value):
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
    value = re.sub(r"\\(?:wide)?hat\{([a-zA-Z])\}", r"\1" + "\u0302", value)
    # Extra grouping on a hatted variable is common in fraction arguments.
    # Do not consume the argument braces of a fraction.
    value = re.sub(r"\\(?:bigg?|Bigg?)[lr](?=[|()])", "", value)
    value = re.sub(r"(?<=[|(+−=·])\{([a-zA-Z]̂)\}(?=[|()+−=·])", r"\1", value)
    # Some decoders wrap the decimal comma in an extra font group.
    value = re.sub(r"(?<=\d)(?:\{\\mathrm\{,\}\}|\\mathrm\{\{,\}\})(?=\d)", ",", value)
    # Keep explicit grouping in a sum or difference of signed exponents.
    exponent = str.maketrans("0123456789−+()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾")
    value = re.sub(r"\^\{(−?[0-9]{1,3}[+−](?:[0-9]{1,3}|\(−[0-9]{1,3}\)))\}",
                   lambda m: m[1].translate(exponent), value)
    value = re.sub(r"\^\{−([0-9]{1,3})\}", lambda m: "⁻"+m[1].translate(SUP), value)
    value = re.sub(r"\\mathrm\{([,.;])\}", r"\1", value)
    value = re.sub(r"_\{([xy])̂\}", lambda m: "_" + m[1] + "̂", value)
    for symbol, table in [("_", SUB), ("^", SUP)]:
        value = re.sub(re.escape(symbol) + r"(?:\{([0-9]{1,3})\}|([0-9]))",
                       lambda m: (m[1] or m[2]).translate(table), value)
    value = re.sub(r"_\{−([0-9]{1,3})\}", lambda m: "₋"+m[1].translate(SUB), value)
    # Preserve the entire subscript, including the offset in a_{n-1}.
    indices = str.maketrans("inmkxy+-−", "ᵢₙₘₖₓᵧ₊₋₋")
    value = re.sub(r"_(?:\{([inmkxy](?:[+−][0-9]{1,3})?)\}|([inmkxy]))",
                   lambda m: (m[1] or m[2]).translate(indices).translate(SUB), value)
    value = re.sub(r"_\{−([inmkxy])\}", lambda m: "₋"+m[1].translate(indices), value)
    letters = dict(zip("inmkxy", "ⁱⁿᵐᵏˣʸ"))
    # Keep both the exponent and its offset in the superscript.
    value = re.sub(r"\^\{([inmkxy]?)−([inmkxy]|[0-9]{1,3})\}",
                   lambda m: letters.get(m[1], "") + "⁻" + letters.get(m[2], m[2].translate(SUP)), value)
    value = re.sub(r"\^(?:\{([inmkxy])\}|([inmkxy]))", lambda m: letters[m[1] or m[2]], value)
    atom = r"[a-zA-Z0-9αβγδΔπθελσ∞̂₀-₉₋₊ᵢₙₘₖₓᵧ⁻⁺⁽⁾⁰¹²³⁴⁵⁶⁷⁸⁹ⁱⁿᵐᵏˣʸ%…().,;|=±×·+−≤≥<>≈≠/]"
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
    # Preserve the braces of a single hatted numerator or denominator
    # until all fraction arguments have been parsed.
    value = re.sub(r"\{([a-zA-Z]̂)\}", r"\1", value)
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
    if ";" in value and any("=" not in part for part in value.split(";")):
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
    power = re.search(r"(?:^|=)10⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})=([0-9]+[.,][0-9]+)\.?$", value)
    if power:
        exponent = int(power[1].translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")))
        return Decimal(power[2].replace(",", ".")) == Decimal(1).scaleb(-exponent)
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
    delta_hint = False
    hatted_condition = False
    if condition:
        opposite = ">" if condition[1] == "<" else "<"
        # A digit-like italic variable must have a separate circumflex
        # and a non-numeric body. The relation and RHS must match the hint.
        hatted_condition = ("̂" in value and re.fullmatch(
            r"\s*[\w]\s*" + condition[1] + r"\s*0[.,]?\s*", context) is not None)
        if not hatted_condition and (not independent or re.search(r"[0-9+−=≤≥-]", context)
                                     or opposite in context):
            return False
    else:
        # Match every integer immediately inside parentheses, in order.
        # Require both renderings of each sign to agree with the pixels.
        anchors = re.findall(r"\(1([+−±])", value)
        if not anchors or len(anchors) != len(re.findall(r"[01]", value)):
            return False
        hints = re.findall(r"\(\s*(\d+)\s*([+−±-]?)", context.replace("-", "−"))
        # OCR can read a lower-case delta as zero and leave only one
        # horizontal stroke of ±. Verify the whole glyph sequence below.
        delta_hint = (independent and anchors == ["±"] and hints == [("1", "−")]
                      and "(1±δ)" in value and re.findall(r"\d+", context) == ["1", "0"]
                      and re.search(r"\(\s*1\s*[-−]\s*0\s*\)", context)
                      and count_plus_minus(crop) == 1)
        if delta_hint:
            hints = [("1", "±")]
        if (independent and anchors == ["±"] and hints[:1] == [("1", "+")]
                and count_plus_minus(crop) == 1 and not re.search(r"\d{2,}", context)):
            # An OCR plus may lack the lower stroke. Still validate every
            # glyph position, the literal one and the lower stroke below.
            hints = [("1", "±")]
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
    components = sorted(cv2.connectedComponentsWithStats(mask)[2][1:].tolist())
    for x, y, w, h, area in components:
        # Ignore a speck enclosed in the box of a real stroke. Never
        # erase a detached decimal point or a small exponent in a gap.
        if area <= 2 and any(u < x and x+w < u+a and v < y and y+h < v+b
                             for u,v,a,b,_ in components):
            continue
        if h == 1 and (y == 0 or y == crop.height-1) and not mask[1 if y == 0 else -2].any():
            continue
        if min(x, y, crop.width-x-w, crop.height-y-h) <= 0 or area < 3:
            return False
        if spans and x < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], x+w)
        else:
            spans.append([x, x+w])
    symbols = value.replace("̂", "")
    if len(spans) != len(symbols):
        return False
    if delta_hint:
        # A bent stem in the upper right, then a loop in the lower half.
        # An oval extends to the upper left and has no central stem.
        a, b = spans[symbols.index("±δ") + 1]
        patch = mask[:, a:b]
        _, y, w, h = cv2.boundingRect(patch)
        if h < .45*crop.height or not .3*h < w < .85*h:
            return False
        glyph = cv2.resize(patch[y:y+h].astype("float32"), (9,12), interpolation=cv2.INTER_AREA)
        if (glyph[:4,:3].mean() > .1 or glyph[:2,6:].mean() < .4
                or glyph[2:5,4:6].mean() < .55 or glyph[7:10,3:5].mean() > .25
                or min(glyph[7:10,:2].mean(), glyph[7:10,6:8].mean(), glyph[-1,2:6].mean()) < .4):
            return False
    if hatted_condition:
        left, right = spans[0]
        body = mask[:, left:right]
        _, yy, ww, hh = cv2.boundingRect(body)
        glyph = body[yy:yy+hh]
        gaps = np.flatnonzero(~glyph.any(axis=1))
        if not len(gaps) or gaps[0] < .12*hh or gaps[-1] > .45*hh:
            return False
        top = cv2.resize(glyph[:gaps[0]].astype("float32"), (9, 6), interpolation=cv2.INTER_AREA)
        if (top[:3, 3:6].mean() < .35 or top[3:, :3].mean() < .2 or top[3:, 6:].mean() < .2
                or top[:2, :2].mean() > .25 or top[:2, -2:].mean() > .25):
            return False
        # Without another engine, only a clear diagonal crossing is reliable.
        if not independent:
            base = cv2.resize(glyph[gaps[-1]+1:].astype("float32"), (5,5), interpolation=cv2.INTER_AREA)
            if (value[0] != "x" or base[2,2] < .55 or max(base[2,0], base[2,4]) > .3 or
                    min(base[0,3:].max(), base[4,:2].max()) < .5 or
                    min(base[:2,:2].sum(), base[3:,3:].sum()) < .35):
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


def without_pointer(crop):
    """Remove a hollow arrow only above an equals sign or beyond a wide gap."""
    if crop.width < 3*crop.height or crop.height < 40:
        return crop
    gray = np.asarray(crop.convert("L"))
    mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    stats = cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
    for x, y, w, h, area in stats:
        if (not 15 <= h <= min(44, crop.height*.45) or not .48*h < w < .78*h
                or not .33*w*h < area < .7*w*h or min(x, y, crop.width-x-w, crop.height-y-h) < 2):
            continue
        arrow = mask[y:y+h, x:x+w]
        # Upright left edge, diagonal top, hollow centre and a short stem.
        if (arrow[:3*h//4, :w//3].mean(0).max() < .75 or arrow[:h//4, 2*w//3:].any()
                or arrow[h//2:2*h//3, w//3:2*w//3].mean() > .36
                or not arrow[-h//6:, w//2:].any() or arrow[-2:, :w//4].sum() > 1):
            continue
        bars = [(v,a) for u,v,a,b,_ in stats if y+h < v < y+h*2 and
                1.6*w < a < 3*w and a > 4*b and u < x and x+w < u+a]
        over_equals = len(bars) == 2 and abs(bars[0][1]-bars[1][1]) < .2*w
        detached = x > .8*crop.width and not mask[:, x+w:].any() and not mask[:, x-3*h:x].any()
        if (not over_equals and not detached) or mask[y-1:y+h+1, x-1:x+w+1].sum() != area:
            continue
        clean = gray.copy()
        clean[y:y+h, x:x+w] = np.median(gray[y-2:y, x:x+w])
        return Image.fromarray(clean)
    return crop


def percent_ending(crop):
    """Check both rings and the slash, excluding a real additional subscript."""
    if crop is None:
        return False
    tail = np.asarray(crop.convert("L"))[:, -crop.height:]
    ink = cv2.threshold(tail, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    bodies = sorted(b for b in cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
                    if b[3] > .13*crop.height)
    if len(bodies) < 2:
        return False
    (x,y,w,h,_), (u,v,a,b,_) = bodies[-2:]
    if not (.3*crop.height < h < .7*crop.height and .55*h < w < h and
            x+.45*w < u < x+w and y+.35*h < v < y+.7*h and
            .35*h < b < .7*h and abs(v+b-y-h) < .15*h):
        return False
    roi = ink[y:max(y+h,v+b), x:u+a]
    contours, hierarchy = cv2.findContours(roi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = [cv2.boundingRect(c) for i,c in enumerate(contours)
             if hierarchy[0,i,3] >= 0 and cv2.contourArea(c) > .015*w*h]
    return (len(holes) == 2 and any(l < .4*w and t < .3*h for l,t,_,_ in holes) and
            any(l > .5*w and t > .4*h for l,t,_,_ in holes) and
            all(roi[j, max(0, int((1-j/h)*w)-4):int((1-j/h)*w)+6].any()
                for j in range(h//4, 3*h//4)))


def edge_inequality(crop, right=False, *, location=False):
    """Read an isolated angle with a separate lower stroke at a display edge."""
    if crop is None or crop.height < 30:
        return ""
    gray = np.asarray(crop.convert("L"))
    width = min(crop.width, crop.height)
    edge = gray[:, -width:] if right else gray[:, :width]
    mask = cv2.threshold(edge, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    bodies = [(i, *b) for i, b in enumerate(stats.tolist()) if i and b[4] >= 12]
    if len(bodies) < 2:
        return ""
    for i, x, y, w, h, _ in bodies:
        if (min(x, y, width-x-w, crop.height-y-h) <= 0 or h < 14
                or not .72*h <= w <= 1.4*h or not .12*crop.height < h < .70*crop.height):
            continue
        if any((u > x+w if right else u+a < x) for _, u, _, a, _, _ in bodies):
            continue
        angle = labels[y:y+h, x:x+w] == i
        # Both ends of the angle must be opposite its vertex.
        def center(band):
            cols = np.nonzero(band)[1]
            return cols.mean()/w if len(cols) else .5
        top, mid, bottom = center(angle[:h//5]), center(angle[2*h//5:3*h//5]), center(angle[-(h//5):])
        left = mid < .28 and min(top, bottom) > .67
        if not left and not (mid > .72 and max(top, bottom) < .33):
            continue
        for j, u, v, a, b, _ in bodies:
            if (abs(u-x) > .12*w or abs(a-w) > .15*w or not .65*h < v-y < 1.45*h
                    or not .06*h < b < .72*h or v+b <= y+h or v+b >= crop.height):
                continue
            bar = labels[v:v+b, u:u+a] == j
            if not np.all(bar.any(axis=0)):
                continue
            # A slanted lower stroke runs parallel to the lower arm.
            if b > .28*h:
                ys, xs = np.nonzero(bar)
                slope = np.corrcoef(xs, ys)[0, 1]
                if not (slope > .75 if left else slope < -.75):
                    continue
            sign = "≤" if left else "≥"
            if location:
                start = min(x, u)
                # Refuse to cut through another stroke, e.g. a fraction bar.
                if start < 2 or mask[:, start-2:start].any():
                    return ""
                return sign, start + (crop.width - width if right else 0)
            return sign
    return ""


def single_equals(crop):
    """Distinguish two parallel strokes from a separate fraction bar."""
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    bars = [(x, y, w, h) for x,y,w,h,_ in cv2.connectedComponentsWithStats(ink)[2][1:]
            if w > 4*h and w > .15*crop.height]
    return len(bars) == 3 and sum(
        abs(x-u) < .1*w and abs(w-a) < .12*w and .12*w < v-y < .5*w
        for x,y,w,_ in bars for u,v,a,_ in bars) == 1


def verified_pm_assignment(value, context, crop):
    """A plus-minus bottom stroke can be counted as an extra equals sign."""
    if (crop is not None and context.count("=") == 3 and not re.search(r"\d{2,}|=\s*\d+\s*$", context)
            and re.fullmatch(r"([a-zA-Z])=\1̂±([A-ZΑ-Ω])\(\1̂\),([a-zA-Z])=\3̂±\2\(\3̂\)[.,]?", value)
            and count_plus_minus(crop) == 2):
        ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1,
                            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        bars = sorted((x, y, w) for x, y, w, h, _ in cv2.connectedComponentsWithStats(ink)[2][1:]
                      if w > 4*h and w > .3*crop.height)
        # One aligned pair in each clause, no unmatched horizontal stroke.
        return (len(bars) == 4 and bars[1][0] < crop.width/2 < bars[2][0]
                and all(abs(x-u) <= 2 and abs(w-v) <= 3 and .18*w < abs(y-z) < .5*w
                        for (x,y,w), (u,z,v) in (bars[:2], bars[2:])))
    if (crop is None or not re.fullmatch(r"([a-zA-Z])=\1̂±[Α-Ωa-zA-Z][.,]?", value)
            or not re.fullmatch(r"[\s=—−-]*==[\s=—−-]*[А-ЯA-Z]{1,3}\s*[.,]?\s*", context)
            or count_plus_minus(crop) != 1):
        return False
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    bars = [(x, y, w) for x, y, w, h, _ in cv2.connectedComponentsWithStats(ink)[2][1:]
            if w > 4*h and w > .3*crop.height]
    return (len(bars) == 2 and abs(bars[0][0]-bars[1][0]) <= 2
            and abs(bars[0][2]-bars[1][2]) <= 3 and bars[0][0] < crop.width/2)


def visible_ones(value, crop):
    """Count isolated, full-sized printed ones with a stem and a foot."""
    if crop is None or not value.count("1"):
        return False
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    matches = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if h < max(18, crop.height*.19) or not .35*h < w < .65*h:
            continue
        patch = ink[y:y+h, x:x+w]
        if (patch.mean(0).max() > .9 and patch[-h//5:].mean(1).max() > .8
                and patch[:h//4].mean(1).max() > .35):
            matches.append(h)
    return len(matches) == value.count("1") and matches and max(matches) < 1.15*min(matches)


def repeated_denominator(value, crop):
    """Check that the same variable really repeats under each fraction bar."""
    denominators = re.findall(r"∕([^⟧]*)⟧", value)
    if not denominators or not re.fullmatch(r"[a-zA-Z]̂", denominators[0]):
        return False
    token = denominators[0]
    if any(not d.startswith(token) for d in denominators) or value.count(token) < 4:
        return False
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    stats = sorted(cv2.connectedComponentsWithStats(ink)[2][1:].tolist())
    h = crop.height
    bars = [(x, y, w) for x, y, w, b, _ in stats if .4*h < y < .55*h and w > 5*b and w > .18*h
            and any(x <= u < x+w and v > y+b and height > .13*h for u,v,_,height,_ in stats)]
    if len(bars) != len(denominators):
        return False
    left, top, width = bars[0]
    glyphs = [(x,y,w,b) for x,y,w,b,_ in stats if .12*h < b < .28*h and .5*b < w < 1.4*b]
    first = [g for g in glyphs if left <= g[0] < left+width and g[1] > top]
    if len(first) != 1:
        return False
    def shape(g):
        x, y, w, b = g
        return cv2.resize(ink[y:y+b, x:x+w], (28, 32))
    ref = shape(first[0])
    matches = [(x,y) for x,y,w,b in glyphs if abs(b-first[0][3]) <= 3 and
               cv2.matchTemplate(shape((x,y,w,b)), ref, cv2.TM_CCOEFF_NORMED)[0,0] >= .78]
    return len(matches) == value.count(token) and all(
        sum(x <= u < x+w and v > y for u,v in matches) == d.count(token)
        for (x,y,w),d in zip(bars, denominators))


def verified_tens(value, context, crop, independent=False):
    """Match printed powers of ten to aligned 1 and 0 components."""
    if crop is None or not re.search(r"10[ⁱⁿᵐᵏˣʸ⁻]", value):
        return False
    series, _, constraint = value.partition("≠")
    if constraint and (constraint.rstrip(".,") != "0" or not re.search(r"0[,.]?\s*$", context)):
        return False
    if (any(t not in ("10", "1") for t in re.findall("[0-9]+", series))
            or re.search(r"\d{2,}", context.replace("10", ""))):
        return False
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    stats = sorted(b for b in cv2.connectedComponentsWithStats(ink)[2][1:].tolist()
                   if b[3] >= max(18, crop.height*.18))
    tens = 0
    for (x,y,w,h,_), (u,v,a,b,_) in zip(stats, stats[1:]):
        if (abs(h-b) > .12*h or abs(y-v) > .1*h
                or not .28*h < w < .6*h or not .46*h < a < .78*h or not 0 <= u-x-w < .25*h):
            continue
        one = ink[y:y+h, x:x+w] > 0
        if one.mean(0).max() < .89 or one[-h//5:].mean(1).max() < .70:
            continue
        contours, _ = cv2.findContours(ink[v:v+b, u:u+a], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 2 and min(map(cv2.contourArea, contours)) > .2*a*b:
            tens += 1
    if tens != value.count("10"):
        return False
    # In a long series, require the same base at every term and no other
    # full-size numbers. A single power also needs its visible numerator.
    if tens >= 3:
        return not re.search("[0-9]", series.replace("10", "")) and "…" in series
    if (tens == 1 and independent and re.findall(r"[0-9]+", value) == ["10"]
            and any(sign in context and sign in value for sign in "<>≤≥=")
            and re.search(r"\b10\b", context)):
        return True
    if tens != 1 or "⟦1∕" not in value or value.count("1") != 2 or not visible_ones(value, crop):
        return False
    if re.search(r"\b10\b", context):
        return True
    # When prose OCR loses the base, corroborate the numerator's
    # position above the fraction bar and reject conflicting digits.
    if re.search("[2-9]", context) or value.count("⟦") != 1:
        return False
    bars = [(x,y,w) for x,y,w,h,_ in cv2.connectedComponentsWithStats(ink)[2][1:]
            if w > 6*h and w > .25*crop.height and .35*crop.height < y < .65*crop.height]
    return (len(bars) == 1 and any(x <= u and u+a <= x+w and v+b < y and .25*b < a < .6*b
                                   for x,y,w in bars for u,v,a,b,_ in stats))


def raised_digit(gray, exponent):
    """Read the isolated top right of a hatted base, never infer a power."""
    mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h, w = mask.shape
    if h < 30 or not .65*h < w < 1.35*h:
        return False
    # The hat can touch the raised digit, but the variable below must
    # end before it. The upper right region may not extend to baseline.
    lower = mask[h//2:]
    x, _, width, _ = cv2.boundingRect(lower)
    cut = max(x + width, round(.58*w))
    if not .48*w < cut < .74*w or not mask[:h//4, :cut].any():
        return False
    a, y, width, height = cv2.boundingRect(mask[:,cut:])
    if y > .15*h or not .32*h < height < .6*h or not .42*height < width < height:
        return False
    patch = gray[y:y+height, cut+a:cut+a+width]
    digit = exponent.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))
    return all(local_token(patch, "eng", mode, "0123456789") == digit for mode in ("7","8"))


def literal_signs(crop, signs):
    """Locate every isolated 1 and check the following sign in reading order."""
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1,
                        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    spans = ink_columns(ink)
    seen = []
    for (a,b), (c,d) in zip(spans, spans[1:]):
        _, y, w, h = cv2.boundingRect(ink[:,a:b])
        patch = ink[y:y+h,a:b]
        if (h < 18 or not .35*h < w < .65*h or patch.mean(0).max() < .9
                or patch[-h//5:].mean(1).max() < .8 or patch[:h//4].mean(1).max() < .35):
            continue
        _, r, width, height = cv2.boundingRect(ink[:,c:d])
        sign = ink[r:r+height,c:d]
        if not .7*h < width < 1.25*h or sign.mean(1).max() < .75:
            return False
        if height < .2*h and sign.mean() > .65:
            seen.append("−")
        elif .65*h < height < 1.2*h and sign.mean(0).max() > .8:
            seen.append("+")
        else:
            return False
    return signs == seen


def checked_absolute_terms(value, context, crop):
    if crop is None or "̂" not in value or "|" not in value or re.search(r"\d{2}", context):
        return False
    # The two formula views must also agree with the printed powers,
    # absolute-value bars and all signed ones in the original pixels.
    hint = context.translate(str.maketrans("-—–", "−−−"))
    terms = re.findall(r"(?<!\d)(\d+)\s*([+−])", hint)
    if not terms or terms != re.findall(r"(\d+)([+−])", value) or not visible_ones(value, crop):
        return False
    gray = np.asarray(crop.convert("L"))
    ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    signs = [op for _,op in terms]
    if (len(terms) >= 3 and value.count("|") >= 6 and value.count("=") == 1
            and "=|1" in value and "⟦" not in value and hint.count("=") == 1):
        bars = [x for x,y,w,h,_ in stats if h > .48*crop.height and h > 7*w]
        if len(bars) != value.count("|") or not literal_signs(clean_crop(crop), signs):
            return False
        # The relation is itself two strokes, distinct from a single angle.
        for x,y,w,h,_ in stats:
            if .28*crop.height < h < .5*crop.height and .8*h < w < 1.35*h and x > .2*crop.width:
                sign = edge_inequality(crop.crop((x-5,0,crop.width, crop.height)))
                if sign and sign in value and sign.translate(str.maketrans("≤≥","<>")) in hint:
                    return True
        return False
    power = re.search(r"∕[a-zA-Z]̂([⁰¹²³⁴⁵⁶⁷⁸⁹])·\|1[+−]", value)
    lines = [(x,y,w,h) for x,y,w,h,_ in stats if w > crop.height and w > 8*h]
    if (not power or len(lines) != 1 or len(terms) != 1 or value.count("⟦") != 1
            or value[0] not in "≤≥" or edge_inequality(crop) != value[0]):
        return False
    if any(w > .13*crop.height and w > 3*h and w < crop.height and area > .65*w*h
           for x,y,w,h,area in stats):
        return False
    x,y,w,h = lines[0]
    bottom = gray[y+h:,x:x+w]
    mask = ink[y+h:,x:x+w]
    spans = ink_columns(mask)
    if len(spans) < 6:
        return False
    a,b = spans[0]
    _,top,_,height = cv2.boundingRect(mask[:,a:b])
    c,d = spans[1]
    _,r,ww,hh = cv2.boundingRect(mask[:,c:d])
    if not (.08*height < hh < .2*height and .7*hh < ww < 1.5*hh and top+.3*height < r < top+.75*height):
        return False
    for a1,b1 in (spans[2],spans[-1]):
        _,_,bw,bh = cv2.boundingRect(mask[:,a1:b1])
        if bh < height or bh < 7*bw:
            return False
    return (literal_signs(Image.fromarray(bottom), signs) and
            raised_digit(bottom[top:top+height,a:b], power[1]))


def confirmed_literals(value, context, crop, independent):
    if verified_tens(value, context, crop, independent):
        return True
    if re.findall("[0-9]+", value) != ["1"] * value.count("1"):
        return False
    # A wrapped derivation must also pass the next-line check in C++.
    if (value.endswith(("≤", "≥")) and value.count("⟦") >= 2 and value.count("=") >= 2
            and value.count("1") == 1 and value.count("(1+") == 1
            and re.search(r"\(\s*1\s*\+", context) and not re.search(r"\d{2}", context)
            and edge_inequality(crop, True) == value[-1]):
        return visible_ones(value, crop) and repeated_denominator(value, crop)
    # OCR can read an opening absolute-value bar followed by 1 as 11.
    # Require both engines, matching signed terms and all the individual feet.
    if (independent and value.count("1") >= 3 and value.count("=") == 1
            and "=|1" in value and value.count("|") >= 6 and "̂" in value):
        hint = context.translate(str.maketrans("-—–", "−−−"))
        hint = re.sub(r"=\s*11(?=\s*[+−])", "=|1", hint)
        if (anchored_integers(value, hint) or
                (re.findall(r"(?<!\d)(\d+)\s*([+−])", hint) == re.findall(r"(\d+)([+−])", value)
                 and re.search(r"=\s*\|1[ ]*[+−]", hint)
                 and not re.search(r"\d{2}", hint))):
            return visible_ones(value, crop)
    return False


def printed_percent(crop, ink, slash, number):
    """Check all digits and punctuation together with the percent glyph."""
    x, width, _ = slash
    groups = ink_columns(ink)
    pos = next((i for i, (a, b) in enumerate(groups) if a <= x and b >= x+width), None)
    if pos is None or pos < len(number):
        return False
    left, right = groups[pos-len(number)][0], groups[pos][1]
    _, y, _, h = cv2.boundingRect(ink[:, left:right])
    patch = np.asarray(crop.convert("L"))[y:y+h, left:right]
    return normalize(local_token(patch, "eng", "7")) == normalize(number) + "%"


def checked_percentage(value, context, crop):
    """Check a numerical percentage against the printed precision and prose OCR.

    Two paired views are required by the caller. A predicted subscript
    on a percent sign is ambiguous unless its diagonal reaches the end
    of the glyph and no separate trailing digit is visible.
    """
    from decimal import Decimal, localcontext
    if crop is None or value.count("%") != 2 or "≈" not in value:
        return ""
    clean = value.replace("%₀", "%")
    parts = re.fullmatch(
        r"[α-ωΑ-Ωa-zA-Z][₀-₉]*=⟦([0-9]{1,4})∕([0-9]{1,4})⟧·10"
        r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾]+)·100%≈([0-9]+[.,][0-9]+)%[.,]?", clean)
    if not parts or not int(parts[2]):
        return ""
    exp = parts[3].translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁽⁾", "0123456789-+()"))
    powers = re.fullmatch(r"(-?[0-9]{1,2})(?:([-+])(?:([0-9]{1,2})|\((-[0-9]{1,2})\)))?", exp)
    if not powers:
        return ""
    power = int(powers[1]) + (-1 if powers[2] == "-" else 1) * int(powers[3] or powers[4] or 0)
    hints = re.findall(r"(?<![0-9.,])([0-9]+(?:[.,][0-9]+)?)\s*%", context)
    expected = ["100", normalize(parts[4])]
    # Never override an explicit, conflicting percentage in the text layer.
    if hints and list(map(normalize, hints)) != expected:
        return ""
    result = Decimal(parts[4].replace(",", "."))
    with localcontext() as ctx:
        ctx.prec = 256
        actual = (Decimal(parts[1])/Decimal(parts[2])).scaleb(power+2)
        if result <= 0 or abs(actual-result) > Decimal("0.5").scaleb(result.as_tuple().exponent):
            return ""
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    shapes = cv2.connectedComponentsWithStats(ink)[2][1:]
    slashes = []
    for x,y,w,h,_ in shapes:
        if not (.22*crop.height < h < .6*crop.height and .6*h < w < .85*h):
            continue
        band = ink[y:y+h, x:x+w]
        # The central slash must cross the white space between the rings.
        if all(band[j, max(0, round((1-j/h)*w)-4):round((1-j/h)*w)+5].any()
               for j in range(h//4, 3*h//4)):
            slashes.append((x,w,h))
    if len(slashes) != 2:
        return ""
    if not hints and not all(printed_percent(crop, ink, sign, number)
                             for sign, number in zip(sorted(slashes), expected)):
        return ""
    x,w,h = max(slashes)
    if crop.width-(x+w) > .4*h or any(u >= x+w and b > .25*h for u,v,a,b,_ in shapes):
        return ""
    return clean


def verified_dot_chain(value, context, crop):
    """Distinguish product dots from an OCR dash in a continued derivation."""
    if (crop is None or not value.endswith("=") or value.count("⟦") < 2 or "̂" not in value
            or not re.search("[≤≥]", value) or value.count("·") < 2 or "−" in value
            or re.search(r"\d", value) or re.search(r"\d{2}", context)
            or len(re.findall(r"[-−]", context)) > value.count("·")):
        return False
    ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1,
                        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    H = crop.height
    bars, fractions, dots = [], [], []
    for x,y,w,h,area in cv2.connectedComponentsWithStats(ink)[2][1:]:
        if w > 3*h and w > .1*H and area > .65*w*h:
            if w > H:
                fractions.append((x, x+w, y))
            else:
                bars.append((x,y,w))
        if (.029*H < h < .08*H and .7*h < w < 1.5*h and area > .5*w*h
                and x > 2 and x+w < crop.width-2 and not ink[y:y+h, x-2:x].any()
                and not ink[y:y+h, x+w:x+w+2].any()):
            dots.append((x,y))
    if (len(fractions) != value.count("⟦") or len(bars) != 2*value.count("=")
            or len(dots) != value.count("·")):
        return False
    bars.sort()
    if any(abs(x-u) > 2 or abs(w-v) > 3 or not .18*w < abs(y-z) < .5*w
           for (x,y,w), (u,z,v) in zip(bars[::2], bars[1::2])):
        return False
    # Account for the location of each dot above or below a fraction bar.
    for (a,b,y), (top,bottom) in zip(sorted(fractions), re.findall(r"⟦([^∕]+)∕([^⟧]+)⟧", value)):
        if (sum(a < x < b and j < y for x,j in dots) != top.count("·")
                or sum(a < x < b and j > y for x,j in dots) != bottom.count("·")):
            return False
    return True


def verified_nonzero(parts, hint, crop):
    """Two separately decoded clauses, joined by a verified Cyrillic и."""
    if (len(parts) != 2 or not re.fullmatch(r"[a-zA-Z]≠0", parts[0])
            or parts[1] != parts[0][0]+"̂≠0" or not re.search(r"0\s*$", hint)
            or re.search(r"[+=<>≤≥]|\d{2}", hint)):
        return False
    mask = cv2.threshold(np.asarray(crop.convert("L")), 0, 1,
                         cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    spans = ink_columns(mask)
    if len(spans) != 7:
        return False
    hat = ink_columns(mask[:, spans[4][0]:spans[4][1]].T)
    if len(hat) != 2 or hat[0][1] > .37*crop.height:
        return False
    for i in (1, 2):
        glyphs = []
        for a,b in (spans[i], spans[i+4]):
            band = mask[:, a:b]
            _, y, w, h = cv2.boundingRect(band)
            patch = band[y:y+h]
            if h < .4*crop.height or not .45*h < w < h:
                return False
            if i == 1:
                rows = ink_columns((patch.mean(axis=1) > .75)[None,:])
                top, bottom = np.where(patch[:h//5])[1], np.where(patch[-h//5:])[1]
                if (len(rows) != 2 or not .15*h < rows[1][0]-rows[0][0] < .45*h
                        or not len(top) or not len(bottom) or top.mean()-bottom.mean() < .32*w
                        or not patch.any(axis=1).all()):
                    return False
            else:
                contours = cv2.findContours(patch, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
                if len(contours) != 2 or min(map(cv2.contourArea, contours)) < .18*w*h:
                    return False
            glyphs.append(cv2.resize(patch.astype("float32"), (24,32), interpolation=cv2.INTER_AREA))
        if np.mean(abs(glyphs[0]-glyphs[1])) > .14:
            return False
    return True


def validate(value, context, votes, crop, *, independent=False, fraction_checked=False, paired=False):
    if not value or re.search(r"[0-9][a-zA-Z]{2}", value):
        return ""
    if paired and "≈" in value and value.count("%") == 2:
        return checked_percentage(value, context, crop)
    if (paired and re.search(r"·\d+%₀[.,]?$", value) and
            re.search(r"\d+\s*%[.,]?\s*$", context) and percent_ending(crop)):
        # OCR often reports the centred dot as a dash. Accept only if the
        # product has an isolated dot, not a dash, before the final number.
        expected = re.search(r"(\d+)\s*%[.,]?\s*$", context)[1]
        left, eq, right = context.partition("=")
        # A detached quote can be the two diagonal marks of a hat.
        # Verify the full percentage independently before ignoring it.
        if right.lstrip().startswith(("“", "‘", "’")) and single_equals(crop):
            ink = cv2.threshold(np.asarray(crop.convert("L")), 0, 1,
                                cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            groups = ink_columns(ink)
            if value.endswith((".", ",")):
                groups = groups[:-1]
            if groups and printed_percent(crop, ink, (groups[-1][0], 1, 0), expected):
                right = right.lstrip()[1:]
        if (eq and value.count("=") == 1 and "⟦" in value and "̂" in value
                and re.fullmatch(r"\s*[\w(]{1,3}\s*[-·.]\s*"+expected+r"\s*%[.,]?\s*", right)
                and re.fullmatch(r"\s*\w\(\w\)\s*", left)
                and re.findall(r"\d+", value) == [expected]):
            mask = cv2.threshold(np.asarray(crop.convert("L")), 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            components = sorted(cv2.connectedComponentsWithStats(mask)[2][1:].tolist())
            for x,y,w,h,area in components:
                if (.5*crop.width < x < .8*crop.width and .36*crop.height < y < .52*crop.height
                        and .06*crop.height < h < .16*crop.height and .75*h < w < 1.4*h
                        and area > .5*w*h and not mask[:, x-3:x].any() and not mask[:, x+w:x+w+3].any()):
                    return value[:-2] + value[-1] if value.endswith(("₀.", "₀,")) else value[:-1]
    if value.startswith(("<⟦", ">⟦", "≤⟦", "≥⟦")):
        sign = edge_inequality(crop)
        if sign:
            if (value[0] in "<≤") != (sign == "≤"):
                return ""
            value = sign + value[1:]
    # Two equations separated by a word can be decoded as a spurious
    # product. Route ambiguous joins to the layout splitter or image fallback.
    if value.count("=") > 1 and re.search(r"⟧[a-zA-Z]{2,}[α-ωΑ-Ω]", value):
        return ""
    if (context.count("=") > value.count("=") and
            not (independent and verified_pm_assignment(value, context, crop)) and
            not (paired and value.count("=") == 1 and "⟦" in value and
                 verified_tens(value, context, crop) and single_equals(crop))):
        return ""
    if (value.startswith(("×", "·", "/"))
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
    literals_checked = False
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
        if paired and digits != re.findall("[0-9]+", context) and digits == ["1"] * len(digits):
            literals_checked = checked_absolute_terms(value, context, crop)
        if digits != re.findall("[0-9]+", context) and not fraction_checked and not literals_checked and not (
                paired and (verified_symbols(value, context, crop, independent) or
                            confirmed_literals(value, context, crop, independent))):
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
        if (symbol == "−" and independent and "(1±δ)" in value
                and re.search(r"\(\s*1\s*[-−]\s*0\s*\)", context)
                and verified_symbols(value, context, crop, independent)):
            count += 1
        if len(visible) > count and not verified:
            if (symbol == "−" and literals_checked and "⟦" in value and len(visible) == 1
                    and "−" not in value and re.search(r"[a-zA-Z]\s*[-−]\s*1\s*\+", context)):
                continue
            if symbol == "−" and paired and verified_dot_chain(value, context, crop):
                continue
            return ""
    return value


def local_token(gray, language, mode, alphabet=""):
    """Read one isolated glyph group from the original pixels."""
    if not gray.size or min(gray.shape) < 3 or gray.shape[1] > 12 * gray.shape[0]:
        return ""
    sample = cv2.resize(gray, (round(60 * gray.shape[1] / gray.shape[0]), 60),
                        interpolation=cv2.INTER_CUBIC)
    sample = cv2.copyMakeBorder(sample, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=int(gray.max()))
    binary = ROOT.parent / "tesseract"
    args = [str(binary) if binary.is_file() else "tesseract", "stdin", "stdout",
            "--psm", mode, "-l", language]
    if alphabet:
        args += ["-c", "tessedit_char_whitelist=" + alphabet]
    try:
        proc = subprocess.run(args, input=cv2.imencode(".png", sample)[1].tobytes(),
                              capture_output=True, check=True, timeout=4)
        return proc.stdout.decode("utf-8").strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def ink_columns(ink):
    return np.flatnonzero(np.diff(np.r_[0, ink.any(axis=0), 0])).reshape(-1, 2).tolist()


def read_lowered_label(crop, index, result):
    """Locate a lowered word by the repeated base on either side of a plus."""
    gray = np.asarray(crop.convert("L"))
    ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    spans = ink_columns(ink)
    def glyph(left, right):
        x, y, w, h = cv2.boundingRect(ink[:, left:right])
        return gray[y:y+h, left+x:left+x+w]
    equals = []
    for i, (l, r) in enumerate(spans):
        bars = ink_columns(ink[:, l:r].T)
        if (len(bars) == 2 and r-l > .25*crop.height and
                all(b-a < .25*(r-l) and ink[a:b,l:r].mean() > .52 for a,b in bars)):
            equals.append(i)
    if len(equals) == 3 and equals[0] == 4:
        # A soft bridge can connect a subscript to its base. Split only if
        # the darker cores separate cleanly, then read the original pixels.
        a, b = spans[2]
        roi = gray[:, a:b]
        level = cv2.threshold(roi, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[0]
        cores = ink_columns(roi <= level - .18 * (level - roi.min()))
        if len(cores) == 2:
            cut = a + (cores[0][1] + cores[1][0]) // 2
            spans[2:3] = [(a, cut), (cut, b)]
            equals = [i+1 for i in equals]
    if len(equals) != 3 or equals[0] != 5 or equals[1] < 9:
        return ""
    # The digit must be visibly lower than the preceding variable.
    l, r = spans[3]
    _, y, _, h = cv2.boundingRect(ink[:, l:r])
    if y < .38*crop.height or y+h < .66*crop.height or h > .50*crop.height:
        return ""
    if local_token(glyph(l, r), "eng", "8", "0123456789") != index:
        return ""
    a, b = spans[6]
    c = spans[8][0]
    end = spans[equals[1]][0]
    base = glyph(a, b)
    if c+b-a >= end:
        return ""
    repeated = glyph(c, c+b-a)
    if (min(base.shape) < 10 or abs(repeated.shape[0]-base.shape[0]) > base.shape[0]*.2 or
            cv2.matchTemplate(cv2.resize(repeated, base.shape[::-1]), base,
                              cv2.TM_CCOEFF_NORMED)[0, 0] < .72):
        return ""
    left = c+b-a
    _, top, _, height = cv2.boundingRect(ink[:, left:end])
    if top < .4*crop.height or not .2*crop.height < height < .5*crop.height:
        return ""
    patch = glyph(left, end)
    label = local_token(patch, "rus", "7")
    if not re.fullmatch("[а-яё]{2,4}", label) or label != local_token(patch, "rus", "8"):
        return ""
    tail = glyph(spans[equals[-1]][1], crop.width)
    if normalize(local_token(tail, "eng", "8", "0123456789.,")) != normalize(result):
        return ""
    return label


def labelled_error(readings, context, crop):
    """Two math views must agree except for an unsupported text subscript.

    The short word is recovered independently. Arithmetic only vetoes an
    inconsistent prediction, never supplies a missing digit or operator.
    """
    from decimal import Decimal, localcontext
    if crop is None or len(readings) != 2 or not all(r"\mathrm" in s for s in readings):
        return ""
    candidates = []
    for raw in readings:
        body, n = re.subn(r"_\{\\mathrm\{(?:[a-zA-Z]{2,4}|\{[a-zA-Z]{2,4}\})\}\}(?==)",
                          "", "".join(raw.split()))
        if n != 1:
            return ""
        end = re.search(r"(?:\{\\mathrm\{;\}\}|;)$", body)
        parsed = expression(body[:end.start()] if end else body, context)
        candidates.append(parsed + ";" if parsed and end else parsed)
    value, alternate = candidates
    if not value or normalize(value) != normalize(alternate):
        return ""
    dec = r"([0-9]{1,10}[.,][0-9]{1,10})"
    match = re.fullmatch(r"([α-ωΑ-Ω])\([a-zA-Z]̂([₀-₉])\)=\1\+\1=" +
                         dec+r"\+\|"+dec+"−"+dec+r"\|="+dec+"[.;,]?", value)
    if not match:
        return ""
    numbers = list(map(normalize, match.groups()[2:]))
    hints = list(map(normalize, re.findall(dec, context)))
    if len(hints) != 4 or hints[:3] != numbers[:3]:
        return ""
    if hints[3] != numbers[3] and hints[3] != numbers[3][:-1]:
        return ""
    with localcontext() as ctx:
        ctx.prec = 48
        a, b, c, d = (Decimal(v.replace(",", ".")) for v in numbers)
        if a + abs(b-c) != d:
            return ""
    label = read_lowered_label(crop, str("₀₁₂₃₄₅₆₇₈₉".index(match[2])), numbers[3])
    if not label:
        return ""
    return value.replace("+"+match[1]+"=", "+"+match[1]+label+"=")


def consensus(readings, context, crop=None, *, pix_count=0):
    if pix_count == 2 and len(readings) == 2:
        labelled = labelled_error(readings, context, crop)
        if labelled:
            return labelled
    groups = {}
    parse_context = context
    if (pix_count == 2 and len(readings) >= 2 and all(r"\frac" in v and
            re.search(r"\\(?:le|ge)(?:q(?:slant)?)?\s*$", v) for v in readings[:2])):
        edge = edge_inequality(crop, True)
        if edge and not re.search("[<>≤≥]", context):
            parse_context += "<" if edge == "≤" else ">"
    for raw in readings:
        value = expression(raw, parse_context)
        if value:
            groups.setdefault(normalize(value), []).append(value)
    if not groups:
        return ""
    winner = max(groups.values(), key=len)
    if len(winner) < 2 or sum(len(g) == len(winner) for g in groups.values()) > 1:
        return ""
    paired = (pix_count == 2 and len(readings) >= 2 and
              all(normalize(expression(v, parse_context)) == normalize(winner[0])
                  for v in readings[:2]))
    other = expression(readings[-1], parse_context) if paired and len(readings) > 2 else ""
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
    """Formula recognizer. Use the local decoder, optionally with a per-image KV cache."""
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

    def merged_quotient(self, crop, hint):
        """Check an entire decimal quotient after neighbouring review crops merge."""
        from decimal import Decimal, localcontext
        percent = re.fullmatch(r"\((\d{1,8}(?:[.,]\d{1,8})?)%\)[.,;]?", hint)
        if not percent or self.window != 120 or crop.width < 3*crop.height:
            return ""
        token = local_token(np.asarray(crop.convert("L")), "eng", "7", "0123456789.,/=")
        decimal = r"(\d{1,10}[.,]\d{1,10})"
        terms = re.fullmatch(decimal + r"/(\d{1,10})=" + decimal, token)
        if not terms:
            return ""
        # Arithmetic is a veto. Neither the quotient nor the side annotation
        # can supply a missing decimal separator or digit.
        with localcontext() as ctx:
            ctx.prec = 48
            a,b,c,p = (Decimal(v.replace(",", ".")) for v in (*terms.groups(), percent[1]))
            if not b or b*c != a or c*100 != p:
                return ""
        alternate = scaled(deskew(crop))
        if alternate.size == crop.size:
            return ""
        for image in (crop, alternate):
            raw = self.pix_pass(image, 16, None)
            if "".join(raw.split()).replace(",", ".") != token.replace(",", "."):
                return ""
        return token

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
        if mixed and verified_nonzero(parts, hint, crop):
            return joined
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

    def continuation(self, crop, hint, deadline):
        """Retry an open derivation without the geometrically verified relation.

        Both views must agree on the entire body. The caller in SlideRegions
        also requires the same relation at the start of the following row.
        """
        edge = edge_inequality(crop, True, location=True)
        if not edge or crop.width < 2 * crop.height:
            return ""
        sign, start = edge
        if start < .7 * crop.width or hint.rstrip().endswith(">" if sign == "≤" else "<"):
            return ""
        body = crop.crop((0, 0, start, crop.height))
        clean = clean_crop(body)
        alternate = scaled(deskew(clean))
        if clean.size == alternate.size:
            return ""
        # The omitted relation sometimes makes the decoder add terminal
        # punctuation. Remove only a terminal token after a closed expression
        # and a verified blank gap; never discard an operand.
        readings = []
        for view in (clean, alternate):
            raw = self.pix_pass(view, 16, deadline)
            raw = re.sub(r"(?<=[|)}])(?:\s|\\[,! ])*(?:=|\\?\.)\s*$", "", raw)
            readings.append(raw)
        value = consensus(readings, hint, body, pix_count=2)
        if (not value or "=" not in value or value.endswith((".", ",", "=", "≤", "≥"))
                or not any(c in value for c in "|⟦()")):
            return ""
        return value + sign

    def formula(self, crop, hint, discover=False):
        if discover:
            crop = without_pointer(crop)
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
            # Preserve a directly confirmed expression. If the edge was
            # decoded as a spurious suffix, read the isolated body instead.
            if readings and edge_inequality(crop, True):
                continued = self.continuation(crop, hint, retry_deadline)
                if continued:
                    return continued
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

    def line(self, crop, context, heading=False, prose=False):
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
        if prose:
            # One uncertain word may contaminate the reading of the whole
            # line. Require independent margins and unchanged context in C++.
            ink = [score for c, score in kept if c.strip()]
            if ink and min(ink) >= .72 and sum(ink) / len(ink) >= .94:
                return prose_repair(context, "".join(c for c, _ in kept))
            return ""
        if heading:
            text = "".join(c for c, _ in kept).strip()
            scores = [p for c, p in kept if c.strip()]
            if (len(scores) >= 4 and min(scores) >= .70 and sum(scores)/len(scores) >= .94
                    and sum(c.isalpha() for c in text) >= .65 * len(text)
                    and re.fullmatch(r"[\w .,–—:?!()\-]{4,160}", text)):
                return text
            return ""
        if ")" in context and context.count(",") >= 2 and kept:
            # Fused final item in a parenthesized list. The caller repeats
            # this with a different margin before accepting any change.
            pair = enumeration_pair(context, "".join(c for c, _ in kept))
            if pair and min(p for c, p in kept if c.strip()) >= .70:
                return pair
        if not kept or min((p for c, p in kept if c.strip()), default=0) < .88:
            return ""
        return propose(context, "".join(c for c, _ in kept))


def prose_repair(context, result):
    """Return one bounded repair. Never rebuild a formula or infer a number."""
    old = context.split()
    # OCR often omits the space after a comma. Only restore it between words.
    new = re.sub(r"(?<=[а-яё]),(?=[а-яё])", ", ", result).split()
    if not any(re.search("[а-яё]{3,}", w) for w in old):
        return ""
    # A fused group inside a list of single digits. All other tokens,
    # including punctuation and the leading two digits, must be identical.
    for i in range(2, len(old)):
        if not (re.fullmatch(r"\(?[0-9],", old[i-2]) and re.fullmatch(r"[0-9],", old[i-1])):
            continue
        if new[:i] != old[:i] or len(new) < i+3 or new[i+1] != "и":
            continue
        a, b = new[i], new[i+2]
        if not (re.fullmatch("[0-9]", a) and re.fullmatch(r"[0-9]\)?[.,;:]?", b)):
            continue
        token = old[i].replace("З", "3")
        if new[i+3:] == old[i+1:] and token in (a+"и"+b, a+"."+a+b):
            return f"{i} 1 {a} и {b}"
        if token == a+"и" and old[i+1:] == new[i+2:]:
            return f"{i} 1 {a} и"
    # Two adjacent words misread entirely as uppercase Latin glyphs
    # (occasionally with a leading digit) in lower-case Russian prose.
    if len(new) != len(old):
        return ""
    changes = [i for i, pair in enumerate(zip(old, new)) if pair[0] != pair[1]]
    if len(changes) != 2 or changes[1] != changes[0]+1:
        return ""
    i, j = changes
    if not i or j+1 == len(old) or not all(re.search("[а-яё]", old[k]) for k in (i-1, j+1)):
        return ""
    if not all(re.fullmatch(r"[0-9A-Z][A-Z]{2,19}", old[k]) and
               re.fullmatch("[а-яё]{3,20}", new[k]) and len(old[k]) == len(new[k])
               for k in (i, j)):
        return ""
    if not any(w[0].isdigit() for w in old[i:j+1]):
        return ""
    return f"{i} 2 {new[i]} {new[j]}"


def enumeration_pair(context, result):
    old, new = context.split(), result.split()
    if len(new) != len(old) + 2 or not re.search("[а-яё]{3,}", context):
        return ""
    for i, token in enumerate(old):
        if (not re.fullmatch(r"[0-9А-Я][.и][0-9]?[0-9]\)[.,;:]?", token)
                or not re.search(r"\([0-9](?:, [0-9])+,?$", " ".join(old[:i]))
                or new[:i] != old[:i] or new[i+3:] != old[i+1:]):
            continue
        a, conj, b = new[i:i+3]
        if (conj == "и" and re.fullmatch("[0-9]", a) and re.fullmatch(r"[0-9]\)[.,;:]?", b)
                and token.endswith(b) and (token[0] == a or not token[0].isdigit())):
            return f"pair {i} {a} {b}"
    return ""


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
    if (0 < i < len(old)-1 and re.fullmatch(r"\d[а-яё]{4,}", a)
            and re.fullmatch("[а-яё]", b[:1]) and a[1:] == b[1:]
            and all(re.search("[а-яё]{3,}", old[j]) for j in (i-1, i+1))):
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
            if mode == b"P":
                return reader.line(image, meta.decode("utf-8"), prose=True)
            if mode == b"Q":
                return reader.merged_quotient(image.convert("L"), meta.decode("utf-8"))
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
