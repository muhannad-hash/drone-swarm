"""People detector using a YOLO model exported to ONNX (trained on Colab, see notebooks/).

Same output as `vision.detect_people`, so the mission can use either. Small photos (the
simulated drone camera) are scaled to the model's input size; large ones (real drone photos,
4000 x 3000) are cut into overlapping tiles so that people a few dozen pixels tall stay visible.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from swarm.vision import Detection


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float, contain: float | None = None) -> list[int]:
    """Indices of boxes (x0, y0, x1, y1) kept by greedy non-maximum suppression.

    With `contain`, a box is also dropped when that fraction of it lies inside a stronger box:
    a person cut in half by a tile edge gives a half box that plain IoU would keep.
    """
    order = list(np.argsort(-scores))
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        rest = np.array(order)
        w = np.clip(np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]), 0, None)
        h = np.clip(np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]), 0, None)
        inter = w * h
        drop = inter / (area[i] + area[rest] - inter + 1e-9) > iou
        if contain is not None:
            drop |= inter / (np.minimum(area[i], area[rest]) + 1e-9) > contain
        order = [j for j, d in zip(order, drop) if not d]
    return keep


def tile_origins(length: int, tile: int, overlap: int) -> list[int]:
    """Start positions of tiles covering 0..length, at least `overlap` apart from each other's ends.

    The last tile is pushed back to end exactly at `length` rather than running past it.
    """
    if length <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, length - tile, step))
    return starts + [length - tile]


class YoloDetector:
    def __init__(self, model_path: str, confidence: float = 0.35, iou: float = 0.5, overlap: int = 128):
        import onnxruntime as ort
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 256
        self.confidence, self.iou, self.overlap = confidence, iou, overlap

    def __call__(self, rgb: np.ndarray, metres_per_pixel: float | None = None) -> list[Detection]:
        """Find people in a photo of any size. Large photos are tiled; small ones are scaled up."""
        h, w = rgb.shape[:2]
        if max(h, w) <= 1.5 * self.size:
            boxes, scores = self._raw(rgb)
        else:
            parts = [(x, y, *self._raw(rgb[y:y + self.size, x:x + self.size]))
                     for y in tile_origins(h, self.size, self.overlap)
                     for x in tile_origins(w, self.size, self.overlap)]
            boxes = np.concatenate([b + [x, y, x, y] for x, y, b, _ in parts])
            scores = np.concatenate([s for *_, s in parts])
        if not len(scores):
            return []
        found = []
        for i in nms(boxes, scores, self.iou, contain=0.7):
            x0, y0, x1, y1 = boxes[i]
            found.append(Detection((x0 + x1) / 2, (y0 + y1) / 2,
                                   (int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))), float(scores[i])))
        return found

    def _raw(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Boxes (in this image's pixels) and scores above the threshold, before suppression."""
        h, w = rgb.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        # Letterbox: resize keeping the aspect ratio, pad to a square with grey (as in training).
        img = Image.fromarray(np.ascontiguousarray(rgb[..., :3]).astype(np.uint8))
        if (nw, nh) != (w, h):
            img = img.resize((nw, nh), Image.BILINEAR)
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = np.asarray(img)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: x})[0][0]  # (4 + classes, anchors)
        scores = out[4:].max(axis=0)
        ok = scores >= self.confidence
        if not ok.any():
            return np.zeros((0, 4)), np.zeros(0)
        cx, cy, bw, bh = out[:4, ok]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        boxes = (boxes - [left, top, left, top]) / scale
        boxes = np.clip(boxes, 0, [w, h, w, h])
        # Suppress within the tile now, so merging tiles only has to deal with their overlaps.
        keep = nms(boxes, scores[ok], self.iou)
        return boxes[keep], scores[ok][keep]
