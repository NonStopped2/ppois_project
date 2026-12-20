"""Audit whole equations in a notes PDF. No models or network required.

Run with a JSON list of pages (equations, words) and the corresponding PDF.
Optional audit entries classify each unmatched reference by its 1-based position
after inspecting the original and the rendered page. A bitmap anywhere on a
slide is not sufficient evidence for a particular equation.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import unicodedata

from full_photo_benchmark import score_words

RELATIONS = "=≤≥<>≈≠"
REVIEW = {"image", "partial", "wrong", "missing", "extraction"}


def canonical(text):
    """Preserve grouping, literals, operators, connectors and decimal precision."""
    text = unicodedata.normalize("NFC", "".join(text.split())).replace("-", "−")
    return re.sub(r"(?<=\d)\.(?=\d)", ",", text).strip(".,;:")


def pages(pdf, mode="-raw"):
    # Content stream order keeps combining marks with their bases. In layout
    # order Poppler may put a small index on a separate line.
    text = subprocess.check_output(["pdftotext", mode, pdf, "-"], text=True)
    text = re.sub(r"(?m)^[ \t]*LECTURE2PDF[ \t]+КОНСПЕКТ[ \t]*$", "", text.replace("\f", "\n"))
    labels = list(re.finditer(r"(?m)^[ \t]*СЛАЙД[ \t]+(\d+)[ \t]*$", text))
    if not labels or any(int(m[1]) != i for i, m in enumerate(labels, 1)):
        raise ValueError("Missing, repeated or out-of-order slide labels")
    return [text[m.end():labels[i+1].start() if i+1 < len(labels) else len(text)]
            for i, m in enumerate(labels)]


def math_runs(line):
    """Keep short attached labels such as Eкин, but split on Russian prose."""
    start = 0
    for m in re.finditer(r"[А-Яа-яЁё]+|[;:]", line):
        # A text layer may flatten a subscript onto the baseline. Require
        # adjacency to the variable and retain every letter for comparison.
        if (m.start() and re.fullmatch(r"[a-zA-Zα-ωΑ-Ω]", line[m.start()-1])
                and re.fullmatch(r"[а-яё]{1,4}", m[0])
                and m[0] not in {"при", "или", "и"}):
            continue
        yield line[start:m.start()]
        start = m.end()
    yield line[start:]


def equations(text):
    """Extract maximal relations, never matching substrings inside a longer one."""
    # Keep both the condition and the alternative. An 'и' between separate
    # assignments separates them, except for a paired nonzero condition.
    text = re.sub(r"(?<=\S)[ \t]*\n[ \t]*(?=или\s)", " ", text)
    text = re.sub(r"([=≤≥])[ \t]*\n[ \t]*\1", r"\1", text)
    # An opening absolute-value bar may end a wrapped line in inline math.
    # Require the closing stroke on the next line, before any prose.
    text = re.sub(r"([=+−≤≥]\s*\|)[ \t]*\n[ \t]*(?=[^А-Яа-яЁё\n|]+\|)", r"\1", text)
    result = []
    for line in text.splitlines():
        # Isolate runs of math between prose words. Do not remove unrecognised
        # Latin tokens, which may be an OCR insertion in a formula.
        def connector(m):
            if not any(sign in m.string[:m.start()] for sign in RELATIONS):
                return m[0]
            return "①" if m[1] == "или" else "②"
        line = re.sub(r"(?<=\S)\s+(или|при)\s+", connector, line)
        if line.count("≠") >= 2:
            line = re.sub(r"\s+и\s+", "③", line)
        for part in math_runs(line):
            part = canonical(part.translate(str.maketrans({"①": "или", "②": "при", "③": "и"})))
            for candidate in re.split(r",(?=[a-zA-Zα-ωΑ-Ω][̂₀-₉ᵢₙₘₖ]*[=≠]−?[0-9])", part):
                if any(c in RELATIONS for c in candidate):
                    result.append(candidate)
    return result


def compare(reference, text, review=None):
    remaining = Counter(equations(text))
    review = dict(review or {})
    checks = []
    for i, expected in enumerate(reference["equations"], 1):
        key = canonical(expected)
        if not any(c in RELATIONS for c in key):
            raise ValueError("Expected complete mathematical relations")
        if remaining[key]:
            status = "exact"
            remaining[key] -= 1
        else:
            status = review.pop(str(i), "unclassified")
            if status != "unclassified" and status not in REVIEW:
                raise ValueError("Unknown review status")
        checks.append({"expected": expected, "status": status})
    if review:
        raise ValueError("Review references an absent or already matched equation")
    words = reference.get("words", "").lower().replace("ё", "е")
    return {"checks": checks, "unmatched_output": list(remaining.elements()),
            "words": score_words(words, text.lower().replace("ё", "е"))}


def evaluate(reference, pdf, review=None):
    texts = pages(pdf)
    review = dict(review or {})
    if not reference or len(reference) != len(texts):
        raise ValueError("Slide count mismatch")
    results = [compare(row, text, review.pop(str(i), {}))
               for i, (row, text) in enumerate(zip(reference, texts), 1)]
    if review:
        raise ValueError("Unknown slide in review")
    counts = Counter(c["status"] for row in results for c in row["checks"])
    return {"counts": counts, "total": sum(counts.values()), "slides": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    audit = json.loads(args.review.read_text()) if args.review else None
    print(json.dumps(evaluate(json.loads(args.reference.read_text()), args.pdf, audit),
                     ensure_ascii=False, indent=2))
