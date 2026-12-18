"""Score a trained person detector on real drone photos it has never seen (HERIDAL's test set).

    .venv/bin/python -m training.heridal fetch-test          # once: 101 photos, ~0.5 GB
    .venv/bin/python evaluate_detector.py --model models/person.onnx

Prints AP50 (the standard detection score) and, at a few confidence thresholds, how many of the
people were found and how many false alarms per photo there were. Saves the numbers to
results/heridal_eval.json and a picture of found, missed and false-alarm examples.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from training.heridal import read_voc
from training.metrics import on_person, summarise

HERE = Path(__file__).resolve().parent


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(HERE / "models" / "person.onnx"))
    ap.add_argument("--data", default=str(HERE / "results" / "heridal_test"),
                    help="folder with images/ and annotations/ (python -m training.heridal fetch-test)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (quick check)")
    ap.add_argument("--confidence", type=float, default=0.35, help="threshold used for the example picture")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args(argv)

    from swarm.yolo import YoloDetector
    data = Path(args.data)
    photos = sorted((data / "images").glob("*.jpg"))
    if not photos:
        ap.error(f"no photos in {data / 'images'}; run: python -m training.heridal fetch-test")
    if args.limit:
        photos = photos[:args.limit]
    det = YoloDetector(args.model, confidence=0.05)  # keep weak detections; thresholds are applied below
    print(f"model input {det.size} px; {len(photos)} photos")

    results, t0 = [], time.time()
    for k, path in enumerate(photos):
        xml = data / "annotations" / f"{path.stem}.xml"
        people = read_voc(xml.read_bytes()) if xml.exists() else np.zeros((0, 4))
        rgb = np.asarray(Image.open(path).convert("RGB"))
        found = det(rgb)
        boxes = np.array([d.box for d in found], float).reshape(-1, 4)
        scores = np.array([d.score for d in found], float)
        results.append((boxes, scores, people))
        if (k + 1) % 10 == 0 or k + 1 == len(photos):
            print(f"  {k + 1}/{len(photos)} photos, {(time.time() - t0) / (k + 1):.1f} s each")

    s = summarise(results)
    s["model"] = Path(args.model).name
    print(f"\n{s['photos']} photos, {s['people']} people")
    print(f"AP50 (standard, IoU >= 0.5): {s['AP_iou50']:.3f}    AP (search rule): {s['AP_search']:.3f}")
    for key, v in s.items():
        if key.startswith("at "):
            print(f"confidence {key[3:]:>4}: found {v['found']}/{s['people']} ({v['recall']:.0%}), "
                  f"{v['false alarms']} false alarms ({v['false alarms per photo']:.2f} per photo)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "heridal_eval.json").write_text(json.dumps(s, indent=2))
    examples(photos, results, args.confidence, out / "heridal_examples.jpg")
    print(f"saved {out / 'heridal_eval.json'} and {out / 'heridal_examples.jpg'}")
    return s


def examples(photos, results, threshold, path, crop=200, per_row=6):
    """Crops of found people (green), missed people (red) and false alarms (yellow)."""
    found, missed, alarms = [], [], []
    for path_k, (boxes, scores, people) in zip(photos, results):
        keep = scores >= threshold
        boxes, scores = boxes[keep], scores[keep]
        hits = on_person(boxes, people)
        for j, p in enumerate(people):
            (found if len(boxes) and hits[:, j].any() else missed).append((path_k, p, "person"))
        for i, b in enumerate(boxes):
            if not len(people) or not hits[i].any():
                alarms.append((path_k, b, f"{scores[i]:.2f}"))
    rows = [("found", (60, 220, 110), found[:per_row]), ("missed", (240, 70, 60), missed[:per_row]),
            ("false alarm", (255, 210, 60), sorted(alarms, key=lambda a: -float(a[2]))[:per_row])]
    sheet = Image.new("RGB", (per_row * crop, len(rows) * (crop + 24)), (20, 24, 30))
    d = ImageDraw.Draw(sheet)
    cache = {}
    for r, (label, colour, items) in enumerate(rows):
        y = r * (crop + 24)
        d.text((6, y + 4), f"{label}", fill=colour)
        for c, (p, box, _) in enumerate(items):
            if p not in cache:
                cache = {p: Image.open(p).convert("RGB")}
            img = cache[p]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            x0 = int(np.clip(cx - crop / 2, 0, img.width - crop))
            y0 = int(np.clip(cy - crop / 2, 0, img.height - crop))
            tile = img.crop((x0, y0, x0 + crop, y0 + crop))
            ImageDraw.Draw(tile).rectangle([box[0] - x0 - 3, box[1] - y0 - 3, box[2] - x0 + 3, box[3] - y0 + 3],
                                           outline=colour, width=2)
            sheet.paste(tile, (c * crop, y + 24))
    sheet.save(path, quality=90)


if __name__ == "__main__":
    main()
