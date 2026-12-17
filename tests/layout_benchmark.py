"""Offline reading-order and line recognition study on rectified lecture pages."""
import argparse
import csv
from collections import defaultdict
import io
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recognizer_benchmark as benchmark
from full_photo_benchmark import score_words
from compare_mfd import evaluate


def detect(layout, page):
    height, width = page.shape[:2]
    rgb = cv2.resize(page, (800, 800), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
    inputs = dict(image=rgb.transpose(2, 0, 1).astype("float32")[None] / 255.,
                  scale_factor=np.array([[800/height, 800/width]], np.float32),
                  im_shape=np.array([[800, 800]], np.float32))
    for name in layout.get_input_names():
        layout.get_input_handle(name).copy_from_cpu(np.ascontiguousarray(inputs[name]))
    layout.run()
    rows = layout.get_output_handle(layout.get_output_names()[0]).copy_to_cpu()
    if rows.ndim != 2 or rows.shape[1] != 7:
        raise ValueError("Unexpected PP-DocLayoutV3 output")
    return rows[rows[:, 1] >= .5].tolist()


def load_layout(directory):
    from paddle import inference
    benchmark.verify(directory, (benchmark.TOOLS / "layout-v3.sha256").read_text())
    cfg = inference.Config(str(directory / "inference.json"), str(directory / "inference.pdiparams"))
    cfg.disable_gpu()
    cfg.disable_mkldnn()
    cfg.disable_glog_info()
    cfg.set_cpu_math_library_num_threads(1)
    return inference.create_predictor(cfg)


def lines(page):
    proc = subprocess.run(["tesseract", "stdin", "stdout", "-l", "rus+eng", "--psm", "3", "-c", "tessedit_create_tsv=1"],
                          input=cv2.imencode(".png", page)[1].tobytes(), capture_output=True,
                          check=True, timeout=60)
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(proc.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] == "5" and row["text"]:
            groups[row["block_num"], row["par_num"], row["line_num"]].append(row)
    for group in groups.values():
        x, y = (min(int(row[field]) for row in group) for field in ("left", "top"))
        right = max(int(r["left"]) + int(r["width"]) for r in group)
        bottom = max(int(r["top"]) + int(r["height"]) for r in group)
        yield [x, y, right, bottom], " ".join(r["text"] for r in group)


def read_line(page, box, session, chars):
    x, y, r, b = box
    pad = max(2, (b-y)//10)
    line = page[max(0, y-pad):b+pad, max(0, x-pad):r+pad]
    width = round(48 * line.shape[1] / line.shape[0])
    if not 16 <= width <= 2400:
        return ""
    x = cv2.resize(line, (width, 48)).astype("float32").transpose(2, 0, 1) / 127.5 - 1
    scores = session.run(None, {session.get_inputs()[0].name: x[None]})[0][0]
    if scores.shape[1] != len(chars):
        raise ValueError("Wrong PP-OCRv5 dictionary")
    ids = scores.argmax(axis=-1)
    return "".join(chars[j] for i, j in enumerate(ids) if j and (not i or j != ids[i-1]))


def order(box, layout):
    x, y, r, b = box
    area = (r-x)*(b-y)
    overlap = [(max(0, min(r, c)-max(x, a))*max(0, min(b, d)-max(y, t)), -rank)
               for label, _, a, t, c, d, rank in layout if label not in (15, 11)]
    best, rank = max(overlap, default=(0, 0))
    return (-rank if best >= .5*area else float("inf"), y, x)


def run(args):
    refs = json.loads(args.reference.read_text(encoding="utf-8"))
    prose = args.prose.read_text(encoding="utf-8").splitlines()
    if set(refs) != {str(i+1) for i in range(len(prose))}:
        raise ValueError("Expected one prose line per numbered slide")
    saved = json.loads(args.saved.read_text()) if args.saved else None
    layout = None if saved else load_layout(args.layout)
    options = benchmark.worker.ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = benchmark.worker.ort.InferenceSession(str(args.ocr / "rec.onnx"), options,
                                                    providers=["CPUExecutionProvider"])
    chars = [""] + (args.ocr / "dict.txt").read_text(encoding="utf-8").splitlines() + [" "]
    output = {}
    for key, ref in refs.items():
        page = cv2.imread(str(args.regions / f"{key}-rectified.png"))
        if page is None or list(page.shape[1::-1]) != ref["size"]:
            raise ValueError("Wrong slide dimensions")
        rows = saved[key] if saved else detect(layout, page)
        proposals = [{"bounds": [x, y, r-x, b-y]} for label, _, x, y, r, b, _ in rows
                     if label in (5, 15) and r > x and b > y]
        results = [(box, text, read_line(page, box, session, chars)) for box, text in lines(page)]
        readings = {}
        for name, ordered in (("tess", results), ("layout", sorted(results, key=lambda a: order(a[0], rows)))):
            for idx, engine in enumerate(("tesseract", "pp"), 1):
                value = "\n".join(line[idx] for line in ordered)
                actual = re.findall("[а-яё]+", value.lower().replace("ё", "е"))
                hits, total = score_words(prose[int(key)-1].replace("ё", "е"), value.lower().replace("ё", "е"))
                readings[name+"_"+engine] = dict(text=value, found=hits, total=total,
                                                 additional=len(actual)-hits)
        output[key] = dict(layout=rows, math=evaluate(proposals, ref["boxes"]), readings=readings)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    for mode in next(iter(output.values()))["readings"]:
        print(mode, [sum(s["readings"][mode][f] for s in output.values())
                     for f in ("found", "total", "additional")])
    print("formula matches, extras, misses", [sum(len(s["math"][k]) for s in output.values())
                                             for k in ("matches", "extra", "missed")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("regions", "reference", "prose", "ocr", "output"):
        parser.add_argument(name, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--layout", type=Path)
    source.add_argument("--saved", type=Path)
    run(parser.parse_args())
