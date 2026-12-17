"""People detector using a YOLO model exported to ONNX (trained on Colab, see notebooks/).

Same output as `vision.detect_people`, so the mission can use either.
"""
from __future__ import annotations

import numpy as np

from swarm.vision import Detection


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Indices of boxes (x0, y0, x1, y1) kept by greedy non-maximum suppression."""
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
        overlap = w * h / (area[i] + area[rest] - w * h + 1e-9)
        order = [j for j, o in zip(order, overlap) if o <= iou]
    return keep


class YoloDetector:
    def __init__(self, model_path: str, confidence: float = 0.35, iou: float = 0.5):
        import onnxruntime as ort
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 256
        self.confidence, self.iou = confidence, iou

    def __call__(self, rgb: np.ndarray, metres_per_pixel: float | None = None) -> list[Detection]:
        h, w = rgb.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        # Letterbox: resize keeping the aspect ratio, pad to a square with grey.
        rows = np.minimum((np.arange(nh) / scale).astype(int), h - 1)
        cols = np.minimum((np.arange(nw) / scale).astype(int), w - 1)
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = rgb[rows][:, cols, :3]
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: x})[0][0]  # (4 + classes, anchors)
        scores = out[4:].max(axis=0)
        ok = scores >= self.confidence
        if not ok.any():
            return []
        cx, cy, bw, bh = out[:4, ok]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        boxes = (boxes - [left, top, left, top]) / scale
        boxes = np.clip(boxes, 0, [w, h, w, h])
        scores = scores[ok]
        found = []
        for i in nms(boxes, scores, self.iou):
            x0, y0, x1, y1 = boxes[i]
            found.append(Detection((x0 + x1) / 2, (y0 + y1) / 2,
                                   (int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))), float(scores[i])))
        return found
