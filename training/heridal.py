"""HERIDAL: real drone photos of people in wilderness, for training and testing the detector.

HERIDAL (Bozic-Stulic, Marusic & Gotovac, IJCV 2019) has 1,546 training and 101 test photos,
4000 x 3000 px, taken from drones over Mediterranean wilderness in Croatia and Bosnia and
Herzegovina, with every person boxed. Licence: CC BY 3.0. We use the Pascal VOC copy on
Zenodo (doi:10.5281/zenodo.5662351, prepared by Pasi Pyrrö for the AIR detector).

People are only 27-190 px across in those photos, so for training each photo is cut into
overlapping tiles at the model's input size rather than shrunk.

    # on Colab, after downloading and unzipping the 8.3 GB zip:
    python -m training.heridal tiles --src heridal_keras_retinanet_voc --out heridal_yolo
    # on any machine: just the 101 test photos (~0.5 GB), for evaluate_detector.py
    python -m training.heridal fetch-test --out results/heridal_test
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from swarm.yolo import tile_origins

ZENODO_URL = "https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1"
ROOT = "heridal_keras_retinanet_voc"


def read_voc(text: str | bytes) -> np.ndarray:
    """Person boxes (x0, y0, x1, y1) from a Pascal VOC annotation."""
    root = ET.fromstring(text)
    boxes = []
    for obj in root.findall("object"):
        if obj.findtext("name", "").strip().lower() != "person":
            continue
        b = obj.find("bndbox")
        boxes.append([float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
    return np.array(boxes, float).reshape(-1, 4)


def boxes_in_tile(boxes: np.ndarray, x0: int, y0: int, tile_w: int, tile_h: int,
                  min_visible: float = 0.4) -> np.ndarray:
    """Boxes clipped to a tile, in the tile's pixels. Boxes with less than `min_visible` of
    their area inside are left out (too little of the person shows to count)."""
    if not len(boxes):
        return boxes.reshape(0, 4)
    clipped = np.clip(boxes - [x0, y0, x0, y0], 0, [tile_w, tile_h, tile_w, tile_h])
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    return clipped[inside >= min_visible * np.maximum(area, 1e-9)]


def yolo_label(boxes: np.ndarray, w: int, h: int) -> str:
    """YOLO label text: one 'class cx cy w h' line per box, normalised to the image size."""
    lines = []
    for x0, y0, x1, y1 in boxes:
        lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def split_ids(src: Path, split: str) -> list[str]:
    return (src / "ImageSets" / "Main" / f"{split}.txt").read_text().split()


def make_tiles(src: Path, out: Path, tile: int = 1024, overlap: int = 128, empty_keep: float = 0.1,
               seed: int = 0) -> dict:
    """Cut the train and val photos into YOLO-format tiles under out/images and out/labels.

    Every tile with a person is kept; a random `empty_keep` share of the empty ones is kept too,
    so the model also learns what is not a person (rocks, logs, bright clothes on a line...).
    """
    rng = np.random.default_rng(seed)
    counts = {}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        n_pos = n_neg = n_people = 0
        for ident in split_ids(src, split):
            xml = src / "Annotations" / f"{ident}.xml"
            boxes = read_voc(xml.read_bytes()) if xml.exists() else np.zeros((0, 4))
            photo = Image.open(src / "JPEGImages" / f"{ident}.jpg").convert("RGB")
            w, h = photo.size
            for y in tile_origins(h, tile, overlap):
                for x in tile_origins(w, tile, overlap):
                    tw, th = min(tile, w - x), min(tile, h - y)
                    inside = boxes_in_tile(boxes, x, y, tw, th)
                    if not len(inside):
                        if rng.random() >= empty_keep:
                            continue
                        n_neg += 1
                    else:
                        n_pos += 1
                        n_people += len(inside)
                    name = f"{ident}_{y}_{x}"
                    photo.crop((x, y, x + tw, y + th)).save(out / "images" / split / f"{name}.jpg", quality=95)
                    (out / "labels" / split / f"{name}.txt").write_text(yolo_label(inside, tw, th))
        counts[split] = {"tiles with people": n_pos, "empty tiles": n_neg, "people boxes": n_people}
    return counts


def fetch_test(out: Path, url: str = ZENODO_URL, log=print) -> int:
    """Download only HERIDAL's test photos and their annotations out of the remote zip."""
    from training.remote_zip import open_remote_zip
    z = open_remote_zip(url)
    names = set(z.namelist())
    ids = z.read(f"{ROOT}/ImageSets/Main/test.txt").decode().split()
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    for k, ident in enumerate(ids):
        img = out / "images" / f"{ident}.jpg"
        if not img.exists():
            data = z.read(f"{ROOT}/JPEGImages/{ident}.jpg")
            img.with_suffix(".part").write_bytes(data)
            img.with_suffix(".part").rename(img)
        xml = f"{ROOT}/Annotations/{ident}.xml"
        if xml in names:
            (out / "annotations" / f"{ident}.xml").write_bytes(z.read(xml))
        if (k + 1) % 10 == 0 or k + 1 == len(ids):
            log(f"  {k + 1}/{len(ids)} test photos")
    return len(ids)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiles", help="cut the unzipped training photos into YOLO tiles")
    t.add_argument("--src", required=True, help="the unzipped heridal_keras_retinanet_voc folder")
    t.add_argument("--out", required=True)
    t.add_argument("--tile", type=int, default=1024)
    t.add_argument("--overlap", type=int, default=128)
    t.add_argument("--empty-keep", type=float, default=0.1, help="share of tiles without people to keep")
    f = sub.add_parser("fetch-test", help="download only the 101 test photos (~0.5 GB)")
    f.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "heridal_test"))
    args = ap.parse_args(argv)
    if args.cmd == "tiles":
        counts = make_tiles(Path(args.src), Path(args.out), args.tile, args.overlap, args.empty_keep)
        for split, c in counts.items():
            print(split, c)
    else:
        print(f"fetched {fetch_test(Path(args.out))} test photos into {args.out}")


if __name__ == "__main__":
    main()
