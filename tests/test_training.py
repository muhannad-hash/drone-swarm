import numpy as np
import pytest
from PIL import Image

from swarm.yolo import nms, tile_origins
from training.heridal import boxes_in_tile, make_tiles, read_voc, yolo_label
from training.metrics import average_precision, iou, match, on_person, summarise

VOC = """<annotation><size><width>4000</width><height>3000</height></size>
<object><name>person</name><bndbox><xmin>2795</xmin><xmax>2843</xmax><ymin>122</ymin><ymax>191</ymax></bndbox></object>
<object><name>person</name><bndbox><xmin>10</xmin><xmax>50</xmax><ymin>20</ymin><ymax>90</ymax></bndbox></object>
</annotation>"""


def test_read_voc_gives_corner_boxes():
    boxes = read_voc(VOC)
    assert boxes.tolist() == [[2795, 122, 2843, 191], [10, 20, 50, 90]]
    assert read_voc("<annotation></annotation>").shape == (0, 4)


def test_tiles_cover_the_photo_and_overlap():
    xs = tile_origins(4000, 1024, 128)
    assert xs[0] == 0 and xs[-1] == 4000 - 1024
    assert all(b - a <= 1024 - 128 for a, b in zip(xs, xs[1:]))  # neighbours overlap by at least 128
    assert tile_origins(800, 1024, 128) == [0]


def test_boxes_in_tile_clips_and_drops_mostly_outside():
    boxes = np.array([[100, 100, 140, 180], [1000, 50, 1100, 150], [1010, 50, 1050, 90]], float)
    inside = boxes_in_tile(boxes, 0, 0, 1024, 1024)
    # first fully inside; second 24% inside (dropped); third 35% inside (dropped)
    assert inside.tolist() == [[100, 100, 140, 180]]
    inside = boxes_in_tile(boxes, 1000, 0, 1024, 1024)
    assert inside.tolist() == [[0, 50, 100, 150], [10, 50, 50, 90]]


def test_yolo_label_is_normalised():
    assert yolo_label(np.array([[0, 0, 50, 100]]), 100, 200) == "0 0.250000 0.250000 0.500000 0.500000\n"
    assert yolo_label(np.zeros((0, 4)), 100, 100) == ""


def test_make_tiles_writes_matching_images_and_labels(tmp_path):
    src = tmp_path / "voc"
    for d in ("Annotations", "JPEGImages", "ImageSets/Main"):
        (src / d).mkdir(parents=True)
    Image.new("RGB", (300, 200), (90, 120, 60)).save(src / "JPEGImages" / "a.jpg")
    (src / "Annotations" / "a.xml").write_text(
        "<annotation><object><name>person</name><bndbox><xmin>20</xmin><xmax>40</xmax>"
        "<ymin>30</ymin><ymax>60</ymax></bndbox></object></annotation>")
    Image.new("RGB", (300, 200), (90, 120, 60)).save(src / "JPEGImages" / "b.jpg")  # nobody in it
    (src / "ImageSets/Main/train.txt").write_text("a\n")
    (src / "ImageSets/Main/val.txt").write_text("b\n")
    counts = make_tiles(src, tmp_path / "out", tile=128, overlap=32, empty_keep=1.0)
    assert counts["train"]["tiles with people"] == 1 and counts["train"]["people boxes"] == 1
    assert counts["val"]["tiles with people"] == 0 and counts["val"]["empty tiles"] == 6  # 3 x 2 tiles
    labels = sorted((tmp_path / "out/labels/train").glob("*.txt"))
    images = sorted((tmp_path / "out/images/train").glob("*.jpg"))
    assert [p.stem for p in labels] == [p.stem for p in images]
    assert (tmp_path / "out/labels/train/a_0_0.txt").read_text().startswith("0 0.234375 0.351562")


def test_nms_contain_drops_half_box_inside_full_one():
    boxes = np.array([[0, 0, 20, 40], [0, 0, 20, 18]], float)  # a person and its top half
    assert nms(boxes, np.array([0.9, 0.6]), 0.5) == [0, 1]
    assert nms(boxes, np.array([0.9, 0.6]), 0.5, contain=0.7) == [0]


def test_iou_and_search_rule():
    a = np.array([[0, 0, 10, 10]], float)
    assert iou(a, np.array([[5, 0, 15, 10]]))[0, 0] == pytest.approx(1 / 3)
    # centre on the person counts even when the box is much bigger
    assert on_person(np.array([[-20, -20, 30, 30]]), a)[0, 0]
    assert not on_person(np.array([[20, 20, 30, 30]]), a)[0, 0]


def test_match_uses_each_person_once_in_score_order():
    people = np.array([[0, 0, 10, 10]], float)
    dets = np.array([[0, 0, 10, 10], [1, 1, 10, 10]], float)
    assert match(dets, np.array([0.5, 0.9]), people).tolist() == [False, True]


def test_average_precision():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), 2) == pytest.approx(1.0)
    # a false alarm ranked first: precision 1/2 at recall 1/2, then 2/3 at recall 1
    assert average_precision(np.array([0.9, 0.8, 0.7]), np.array([False, True, True]), 2) == pytest.approx(2 / 3)
    assert average_precision(np.array([0.9]), np.array([True]), 2) == pytest.approx(0.5)


def test_summarise_counts_found_people_and_false_alarms():
    people = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float)
    dets = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], float)
    s = summarise([(dets, np.array([0.9, 0.3]), people)], thresholds=(0.25, 0.5))
    assert s["people"] == 2
    assert s["at 0.25"] == {"found": 1, "recall": 0.5, "false alarms": 1, "false alarms per photo": 1.0}
    assert s["at 0.5"]["false alarms"] == 0
