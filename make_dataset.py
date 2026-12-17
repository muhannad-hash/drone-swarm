"""Make a YOLO training set from the simulator: drone-camera photos plus exact person boxes.

Boxes come from the renderer's object mask, so a person mostly hidden under a tree gets a
box only for the part that shows (and none if less than a few pixels do). Validation photos
come from different landscapes than training photos.

    .venv/bin/python make_dataset.py                    # ~2,400 photos in results/yolo_dataset.zip
    .venv/bin/python make_dataset.py --scenes 20 --per-scene 200
Then train with notebooks/train_yolo.ipynb on Colab.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image

from sim.scene import Scene
from swarm.planner import Area
from swarm.vision import Camera

GROUND = 1.5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "yolo_dataset"))
    ap.add_argument("--scenes", type=int, default=12, help="landscapes to build")
    ap.add_argument("--per-scene", type=int, default=200, help="photos per landscape")
    ap.add_argument("--val-scenes", type=int, default=2, help="of those, how many are kept for validation")
    ap.add_argument("--people", type=int, default=24, help="people per landscape")
    ap.add_argument("--first-seed", type=int, default=1000, help="seeds differ from the missions' default ones")
    args = ap.parse_args()
    if not 0 < args.val_scenes < args.scenes:
        ap.error("--val-scenes must be at least 1 and less than --scenes")

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    cam = Camera()
    area = Area(-30, 30, -30, 30)
    total_boxes = 0
    for k in range(args.scenes):
        split = "val" if k < args.val_scenes else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        seed = args.first_seed + k
        rng = np.random.default_rng(seed)
        client = p.connect(p.DIRECT)
        scene = Scene(client, area, args.people, seed, max_tree_height=float(rng.uniform(5.0, 6.5)))
        for i in range(args.per_scene):
            if rng.random() < 0.5:  # half the photos are aimed near someone, so there are enough examples
                x, y = scene.people[int(rng.integers(len(scene.people)))] + rng.uniform(-5, 5, 2)
            else:
                x, y = rng.uniform(-32, 32, 2)
            eye = np.array([x, y, float(scene.height(x, y)) + rng.uniform(7.5, 15.0)])
            photo, boxes = scene.labelled_photo(cam, eye, noise=float(rng.uniform(1.5, 5.0)))
            name = f"s{seed}_{i:04d}"
            Image.fromarray(photo).save(out / "images" / split / f"{name}.jpg", quality=92)
            lines = [f"0 {(c0 + c1) / 2 / cam.width:.6f} {(r0 + r1) / 2 / cam.height:.6f} "
                     f"{(c1 - c0) / cam.width:.6f} {(r1 - r0) / cam.height:.6f}" for c0, r0, c1, r1 in boxes]
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            total_boxes += len(boxes)
        p.disconnect(client)
        print(f"landscape {k + 1}/{args.scenes} ({split}) done")
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    archive = shutil.make_archive(str(out), "zip", out)
    print(f"{args.scenes * args.per_scene} photos, {total_boxes} person boxes -> {archive}")


if __name__ == "__main__":
    main()
