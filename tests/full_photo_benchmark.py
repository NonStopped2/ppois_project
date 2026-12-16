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
            subprocess.run([args.binary.resolve(), *mode, pdf, *images], check=True)
            seconds = time.monotonic()-started
            received = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True).split("\f")
            report = {"lecture": lecture["name"], "seconds": round(seconds, 2),
                      "pdf_pages": len(received)-1, "source_photos": len(pages), "checks": []}
            text = norm("".join(received))
            offset = 0
            consumed = set()
            for index, page in enumerate(pages, 1):
                entry = {"page": index}
                for key in ("heading", "prose", "formulas"):
                    queries = page.get(key, [])
                    target = text if args.mode != "scan" else norm(received[index-1] if index < len(received) else "")
                    entry[key] = []
                    for query in queries:
                        q = norm(query)
                        if key != "formulas" or args.mode == "scan":
                            entry[key].append(bool(q) and q in target)
                            continue
                        # Count each concrete text-layer occurrence at most once.
                        # Notes can reflow, so there is no reliable page attribution.
                        hit = next((m.span() for m in re.finditer(re.escape(q), target)
                                    if m.span() not in consumed), None) if q else None
                        entry[key].append(hit is not None)
                        if hit is not None:
                            consumed.add(hit)
                    if key == "formulas":
                        formulas += sum(entry[key])
                        total += len(queries)
                anchor = page.get("anchor")
                if anchor:
                    hit = text.find(norm(anchor), offset)
                    entry["anchor_in_order"] = hit >= 0
                    if hit >= 0:
                        offset = hit + len(norm(anchor))
                report["checks"].append(entry)
            print(json.dumps(report, ensure_ascii=False))
    print(json.dumps({"formulas_found": formulas, "formulas_total": total}))
    return int(formulas < args.min_formulas)


if __name__ == "__main__":
    raise SystemExit(main())
