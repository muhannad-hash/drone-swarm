"""Scoring a person detector against labelled photos.

Two views of the same results:
- AP50, the standard object-detection score (a detection counts if its box overlaps a person's
  box by IoU >= 0.5), so the numbers compare with published results.
- What matters in a search: of the people in the photos, how many were found, and how many
  false alarms per photo a searcher would have to check. Here a detection finds a person if
  its centre lies on them or it overlaps their box by IoU >= 0.3; tiny boxes make IoU >= 0.5
  stricter than a rescuer needs.
"""
from __future__ import annotations

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N, 4) and every box in b (M, 4), as (N, M)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = w * h
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def on_person(dets: np.ndarray, people: np.ndarray, min_iou: float = 0.3) -> np.ndarray:
    """(N, M) True where detection n finds person m: its centre is on them or IoU >= min_iou."""
    dets, people = np.asarray(dets, float).reshape(-1, 4), np.asarray(people, float).reshape(-1, 4)
    cx, cy = (dets[:, 0] + dets[:, 2]) / 2, (dets[:, 1] + dets[:, 3]) / 2
    centre = ((cx[:, None] >= people[None, :, 0]) & (cx[:, None] <= people[None, :, 2]) &
              (cy[:, None] >= people[None, :, 1]) & (cy[:, None] <= people[None, :, 3]))
    return centre | (iou(dets, people) >= min_iou)


def match(dets: np.ndarray, scores: np.ndarray, people: np.ndarray, rule: str = "iou50") -> np.ndarray:
    """Greedy matching in order of score; each person can be matched once.

    Returns a True/False per detection (in the given order): True if it matched a person.
    rule: "iou50" (IoU >= 0.5) or "search" (see on_person).
    """
    dets = np.asarray(dets, float).reshape(-1, 4)
    ok = iou(dets, people) >= 0.5 if rule == "iou50" else on_person(dets, people)
    if rule == "iou50":
        strength = iou(dets, people)
    else:
        strength = iou(dets, people) + ok  # prefer the best overlap among the allowed matches
    taken = np.zeros(len(people), bool)
    hit = np.zeros(len(dets), bool)
    for i in np.argsort(-np.asarray(scores)):
        cand = np.where(ok[i] & ~taken)[0]
        if len(cand):
            j = cand[np.argmax(strength[i, cand])]
            taken[j] = hit[i] = True
    return hit


def average_precision(scores: np.ndarray, hits: np.ndarray, n_people: int) -> float:
    """Area under the precision-recall curve (all-point interpolation, as in Pascal VOC 2010+)."""
    if n_people == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores))
    tp = np.cumsum(np.asarray(hits)[order])
    fp = np.cumsum(~np.asarray(hits)[order])
    recall = np.concatenate([[0], tp / n_people, [tp[-1] / n_people if len(tp) else 0]])
    precision = np.concatenate([[1], tp / np.maximum(tp + fp, 1e-9), [0]])
    for k in range(len(precision) - 2, -1, -1):
        precision[k] = max(precision[k], precision[k + 1])
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def summarise(results: list[tuple[np.ndarray, np.ndarray, np.ndarray]], thresholds=(0.25, 0.35, 0.5)) -> dict:
    """results: per photo (detection boxes, scores, people boxes). Returns the scores as a dict."""
    n_people = sum(len(p) for _, _, p in results)
    out = {"photos": len(results), "people": n_people}
    for rule in ("iou50", "search"):
        s = np.concatenate([sc for _, sc, _ in results]) if results else np.zeros(0)
        h = np.concatenate([match(d, sc, p, rule) for d, sc, p in results]) if results else np.zeros(0, bool)
        out[f"AP_{rule}"] = average_precision(s, h, n_people)
    for t in thresholds:
        found = alarms = 0
        for d, sc, p in results:
            keep = np.asarray(sc) >= t
            d = np.asarray(d, float).reshape(-1, 4)[keep]
            hits = on_person(d, p)
            found += int(hits.any(axis=0).sum()) if len(p) else 0
            alarms += int((~hits.any(axis=1)).sum()) if len(d) else 0
        out[f"at {t:g}"] = {"found": found, "recall": found / max(n_people, 1),
                            "false alarms": alarms, "false alarms per photo": alarms / max(len(results), 1)}
    return out
