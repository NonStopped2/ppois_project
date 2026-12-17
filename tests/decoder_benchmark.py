"""Measure incremental vs full-prefix MFR. Reads saved crops, never logs their text."""
import argparse
import json
from pathlib import Path
import resource
import statistics
import time

from PIL import Image, ImageOps

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recognizer_benchmark as benchmark


class Timed:
    def __init__(self, session):
        self.session = session
        self.seconds = 0

    def get_outputs(self):
        return self.session.get_outputs()

    def run(self, *args):
        start = time.perf_counter()
        result = self.session.run(*args)
        self.seconds += time.perf_counter() - start
        return result


def compare(model, regions, baseline, runs):
    saved = json.loads(baseline.read_text(encoding="utf-8"))["slides"]
    benchmark.verify(model, (benchmark.TOOLS / "pix.sha256").read_text())
    start = time.perf_counter()
    reader = benchmark.worker.PixReader(model)
    setup = time.perf_counter() - start
    if (model / "cache").is_dir() != (reader.context is not None):
        raise ValueError("Incomplete or unusable cache export")
    reader.encoder = Timed(reader.encoder)
    reader.decoder = Timed(reader.decoder)
    if reader.context:
        reader.context = Timed(reader.context)
    rows = []
    for repeat in range(runs):
        for key in sorted(saved, key=int, reverse=bool(repeat % 2)):
            with Image.open(regions / f"{key}-rectified.png") as original:
                image = ImageOps.expand(original.convert("L"), border=5, fill=255)
            for index, item in enumerate(saved[key]["crops"]):
                x, y, w, h = item["bounds"]
                if min(x, y) < 0 or min(w, h) <= 0 or x+w+10 > image.width or y+h+10 > image.height:
                    raise ValueError("Invalid crop")
                sample = benchmark.worker.clean_crop(image.crop((x, y, x+w+10, y+h+10)))
                start = time.monotonic()
                raw = reader(sample, start+16)
                elapsed = time.monotonic()-start
                parsed = benchmark.worker.expression(raw)
                expected = benchmark.worker.expression(item["raw"])
                rows.append(dict(run=repeat, slide=key, index=index, seconds=elapsed,
                                 raw_changed=raw != item["raw"], parsed_changed=parsed != expected,
                                 timeout=not raw and elapsed >= 16, empty=not raw))
    times = sorted(row["seconds"] for row in rows)
    return dict(load_s=setup, cached=bool(reader.context), runs=runs, count=len(rows),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                first_s=rows[0]["seconds"], median_s=statistics.median(times),
                p95_s=times[(95*len(times)-1)//100], total_s=sum(times),
                encoder_s=reader.encoder.seconds, decoder_s=reader.decoder.seconds,
                projection_s=reader.context.seconds if reader.context else 0,
                **{name: sum(row[name] for row in rows)
                   for name in ("raw_changed", "parsed_changed", "timeout", "empty")}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "regions", "baseline", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1 or args.output.exists():
        parser.error("Choose a positive run count and a new output file")
    report = compare(args.model, args.regions, args.baseline, args.runs)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print({k: v for k, v in report.items() if k != "rows"})
