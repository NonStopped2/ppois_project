"""Conservative local splitting of two formula clauses around a Russian word."""
from pathlib import Path
import subprocess

import cv2
import numpy as np


def read_word(glyph):
    h, w = glyph.shape
    resized = cv2.resize(255 - glyph, (round(50*w/h), 50))
    pad = cv2.copyMakeBorder(resized, 15, 15, 20, 20, cv2.BORDER_CONSTANT, value=255)
    try:
        local = Path(__file__).absolute().with_name("tesseract")
        binary = str(local) if local.is_file() else "tesseract"
        proc = subprocess.run([binary, "stdin", "stdout", "--psm", "7", "-l", "rus"],
                              input=cv2.imencode(".png", pad)[1].tobytes(),
                              capture_output=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.decode("utf-8").strip().casefold()


def split_bounds(gray, bounds, identify=read_word):
    """Return left, connector and right in slide coordinates, or no split."""
    x, y, w, h = bounds
    if h < 20 or w < 5*h:
        return None
    crop = gray[y:y+h, x:x+w]
    ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    # The edge of a projected panel can cover every column. Mask it
    # only for gap detection. Leave both returned formula crops intact.
    # An interior fraction bar, an underline close to the ink and any
    # stroke attached to a glyph must survive.
    if h >= 40:
        for edge in (ink, ink[::-1]):
            rows = np.flatnonzero((edge[:h//10] != 0).mean(axis=1) > .40)
            if len(rows):
                end = rows[-1] + 1
                gap = max(3, h//30)
                if not edge[end:end+gap].any():
                    edge[:end] = 0
    blank = ink.max(axis=0) == 0
    gaps = np.where(np.diff(np.r_[0, blank, 0]))[0].reshape(-1, 2)
    gaps = [(int(a), int(b)) for a, b in gaps if b-a > .27*h]
    candidates = []
    for (a, b), (c, d) in zip(gaps, gaps[1:]):
        if min(a, w-d) < h or not .35*h < c-b < 1.5*h:
            continue
        band = ink[:, b:c]
        _, top, width, height = cv2.boundingRect(band)
        if not (.12*h <= height <= .9*h and 1.1*height <= width <= 4.5*height):
            continue
        if not ink[:, :a].any() or not ink[:, d:].any():
            continue
        candidates.append((a, b, c, d, top, height))
    if len(candidates) > 4:
        return None
    matches = []
    for a, b, c, d, top, height in candidates:
        word = identify(ink[top:top+height, b:c])
        if word in ("или", "при"):
            matches.append(([x, y, a, h], {"text": word, "bounds": [x+b, y+top, c-b, height]},
                            [x+d, y, w-d, h]))
    return matches[0] if len(matches) == 1 else None


def split_proposals(page, modes):
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    replacements = {}
    connectors = []
    result = {}
    for mode, items in modes.items():
        updated = []
        for item in items:
            key = tuple(item["bounds"])
            if key not in replacements:
                replacements[key] = split_bounds(gray, key)
            split = replacements[key]
            if not split:
                updated.append(item)
                continue
            left, word, right = split
            connectors.append(dict(word, mode=mode, parent=list(key)))
            for box in (left, right):
                # The original padded crop spans both halves. Do not reuse it.
                part = {k: v for k, v in item.items() if k != "crop"}
                updated.append(dict(part, bounds=box, parent=list(key)))
        result[mode] = updated
    return result, connectors
