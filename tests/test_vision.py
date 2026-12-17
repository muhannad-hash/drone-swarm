import numpy as np
import pytest

from swarm.vision import Camera, SightingMap, detect_people

CAM = Camera()
MPP = 10 / CAM.focal  # metres per pixel from 10 m up


def meadow(seed=0):
    rng = np.random.default_rng(seed)
    return np.clip([75, 100, 45] + rng.normal(0, 6, (CAM.height, CAM.width, 3)), 0, 255)


def paint(img, col, row, w_m, h_m, colour):
    w, h = int(w_m / MPP), int(h_m / MPP)
    img[row - h // 2:row - h // 2 + h, col - w // 2:col - w // 2 + w] = colour
    return img


def test_empty_meadow_has_no_people():
    assert detect_people(meadow(), MPP) == []


@pytest.mark.parametrize("colour", [(210, 40, 30), (30, 60, 180), (225, 225, 220), (230, 190, 25)])
def test_finds_a_person_sized_patch(colour):
    found = detect_people(paint(meadow(), 100, 80, 0.5, 1.2, colour), MPP)
    assert len(found) == 1
    assert (found[0].col, found[0].row) == pytest.approx((100, 80), abs=2)


@pytest.mark.parametrize("what, w, h, colour", [
    ("roof", 5.0, 4.0, (130, 60, 45)),
    ("speck", 0.15, 0.15, (210, 40, 30)),
    ("rock", 0.9, 0.7, (120, 116, 110)),
    ("shadow", 1.0, 1.0, (30, 35, 22)),
])
def test_ignores_other_things(what, w, h, colour):
    assert detect_people(paint(meadow(), 120, 90, w, h, colour), MPP) == []


def test_camera_projection_round_trip_on_sloping_ground():
    slope = lambda x, y: 0.1 * x + 0.05 * y
    eye = np.array([3.0, -2.0, 11.0])
    point = np.array([5.0, 0.5, slope(5.0, 0.5)])
    col, row = CAM.project(eye, point)
    assert col > CAM.width / 2 and row < CAM.height / 2  # right of and above the centre
    assert np.allclose(CAM.to_ground(eye, col, row, slope), point, atol=1e-3)


def test_camera_ignores_points_above_it():
    assert CAM.project(np.array([0, 0, 10.0]), np.array([0, 0, 12.0])) is None


def test_spot_is_confirmed_once_on_second_sighting():
    m = SightingMap(merge_radius=1.5, needed=2)
    assert m.add(np.array([0, 0, 0])) is None
    assert m.add(np.array([10, 0, 0])) is None
    s = m.add(np.array([0.4, 0, 0]))
    assert np.allclose(s.position, [0.2, 0, 0])
    assert m.add(np.array([0.2, 0, 0])) is None
    assert len(m.confirmed) == 1
