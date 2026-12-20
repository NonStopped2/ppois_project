"""Private photo-to-PDF regression with Poppler. No network or bot token."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import unicodedata


def norm(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


def score_words(reference, text):
    """Count reference words in order, ignoring punctuation and formula insertions."""
    words = re.findall(r"[а-яё]+", text.lower())
    row = [0] * (len(words) + 1)
    for expected in reference.lower().split():
        prev, row = row, [0]
        for j, actual in enumerate(words):
            row.append(max(prev[j + 1], row[-1], prev[j] + (actual == expected)))
    return row[-1], len(reference.split())


def split_notes(text):
    labels = list(re.finditer(r"(?m)^[ \t]*СЛАЙД[ \t]+(\d+)[ \t]*$", text))
    return {int(label[1]): text[label.end():labels[i+1].start() if i+1<len(labels) else len(text)]
            for i, label in enumerate(labels)}


def match_fragments(queries, target, consumed):
    """Match normalized fragments once, preferring complete expressions."""
    normalized = [norm(q) for q in queries]
    matches = [False] * len(queries)
    for i in sorted(range(len(queries)), key=lambda j: len(normalized[j]), reverse=True):
        query = normalized[i]
        if not query:
            continue
        pattern = re.escape(query)
        # A rounded value with trailing zeroes has different precision.
        # Do not let a shorter decimal claim part of a longer one.
        if re.fullmatch(r"[0-9]+[.,][0-9]+", query):
            pattern = r"(?<![0-9])" + pattern + r"(?![0-9])"
        for m in re.finditer(pattern, target):
            if all(m.end() <= a or m.start() >= b for a, b in consumed):
                consumed.add(m.span())
                matches[i] = True
                break
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--mode", choices=["notes", "text", "scan"], default="notes")
    parser.add_argument("--min-formulas", type=int, default=0)
    args = parser.parse_args()
    base = args.manifest.resolve().parent
    lectures = json.loads(args.manifest.read_text(encoding="utf-8"))
    formulas = total = 0
    for lecture in lectures:
        pages = lecture["pages"]
        if not pages:
            raise ValueError("Empty lecture")
        images = [base / p["image"] for p in pages]
        with tempfile.TemporaryDirectory(prefix="lecture2pdf-regression-") as directory:
            pdf = Path(directory) / "result.pdf"
            mode = [] if args.mode == "scan" else ["--" + args.mode]
            started = time.monotonic()
            subprocess.run([args.binary.resolve(), *mode, pdf, *images], check=True, stdout=subprocess.DEVNULL)
            seconds = time.monotonic()-started
            received = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True).split("\f")
            report = {"lecture": lecture["name"], "seconds": round(seconds, 2),
                      "pdf_pages": len(received)-1, "source_photos": len(pages), "checks": []}
            text = norm("".join(received))
            offset = 0
            notes = split_notes("".join(received))
            if args.mode == "notes" and list(notes) != list(range(1, len(pages) + 1)):
                raise ValueError("Unexpected slide labels")
            consumed = set()
            for index, page in enumerate(pages, 1):
                raw = notes.get(index, "") if args.mode == "notes" else (
                    received[index-1] if args.mode == "scan" else "".join(received))
                if args.mode != "text":
                    consumed.clear()
                target = norm(raw)
                entry = {"page": index, "words": score_words(page.get("words", ""), raw)}
                for key in ("heading", "prose"):
                    entry[key] = [bool(q) and q in target for q in map(norm, page.get(key, []))]
                entry["formulas"] = match_fragments(page.get("formulas", []), target, consumed)
                formulas += sum(entry["formulas"])
                total += len(entry["formulas"])
                anchor = page.get("anchor")
                if anchor:
                    hit = text.find(norm(anchor), offset)
                    entry["anchor_in_order"] = hit >= 0
                    if hit >= 0:
                        offset = hit + len(norm(anchor))
                report["checks"].append(entry)
            report["words_found"] = sum(x["words"][0] for x in report["checks"])
            report["words_total"] = sum(x["words"][1] for x in report["checks"])
            print(json.dumps(report, ensure_ascii=False))
    print(json.dumps({"formulas_found": formulas, "formulas_total": total}))
    return int(formulas < args.min_formulas)


if __name__ == "__main__":
    raise SystemExit(main())
