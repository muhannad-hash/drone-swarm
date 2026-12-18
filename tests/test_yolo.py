import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from swarm.yolo import YoloDetector, nms  # noqa: E402


def fake_model(path, predictions: np.ndarray, size=256):
    """ONNX model that ignores its input and returns fixed YOLO-style output (1, 5, anchors)."""
    out = predictions.astype(np.float32)[None]
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output0"], value=numpy_helper.from_array(out)),
         helper.make_node("Shape", ["images"], ["unused"])],
        "fake", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(out.shape))])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.save(model, path)


def test_nms_drops_overlapping_weaker_box():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert sorted(nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)) == [0, 2]


def test_decodes_boxes_back_to_photo_pixels(tmp_path):
    # A 256 x 192 photo is letterboxed into 256 x 256 with 32 px of padding above.
    preds = np.array([[100, 100, 30], [32 + 50, 32 + 51, 32 + 120], [10, 11, 6], [20, 20, 6],
                      [0.9, 0.6, 0.1]])  # rows: cx, cy, w, h, score; columns: anchors
    fake_model(tmp_path / "m.onnx", preds)
    det = YoloDetector(str(tmp_path / "m.onnx"), confidence=0.35)
    found = det(np.zeros((192, 256, 3), np.uint8))
    assert len(found) == 1  # the second box overlaps the first; the third is below the threshold
    d = found[0]
    assert (d.col, d.row) == pytest.approx((100, 50), abs=0.6)
    assert d.box == (95, 40, 105, 60)
    assert d.score == pytest.approx(0.9)


def test_large_photos_are_tiled_and_boxes_moved_to_photo_pixels(tmp_path):
    # The fake model sees one person at (100, 100) in every 256 px tile.
    preds = np.array([[100], [100], [20], [20], [0.9]])
    fake_model(tmp_path / "m.onnx", preds)
    det = YoloDetector(str(tmp_path / "m.onnx"), confidence=0.35, overlap=64)
    found = det(np.zeros((400, 600, 3), np.uint8))  # tiles start at x 0, 192, 344 and y 0, 144
    got = sorted((round(d.col), round(d.row)) for d in found)
    assert got == sorted((x + 100, y + 100) for x in (0, 192, 344) for y in (0, 144))
