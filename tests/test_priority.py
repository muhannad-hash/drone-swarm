import numpy as np
import pytest

from swarm.battery import Battery, power
from swarm.planner import Area, CoverageGrid, PathFollower
from swarm.priority import distance_to_polyline, expected_find_time, feature_prior, priority_path
from swarm.planner import lawnmower_path

STRIP = Area(0, 12, -30, 30)


def test_distance_to_polyline():
    line = np.array([[0, 0], [10, 0], [10, 10]])
    d = distance_to_polyline(np.array([5, 12, -3]), np.array([2, 5, 0]), line)
    assert np.allclose(d, [2, 2, 3])


def test_prior_is_highest_on_features():
    value = feature_prior([np.array([[-10, 0], [10, 0]])], np.array([[0, 20]]))
    assert value(np.array(0.0), np.array(0.0)) > value(np.array(0.0), np.array(10.0))
    assert value(np.array(0.0), np.array(20.0)) > value(np.array(0.0), np.array(10.0))


def test_priority_path_starts_in_the_likely_area_and_covers_everything():
    value = lambda x, y: np.where((x > 6) & (y > 15), 5.0, 0.2)  # a plain sweep gets there last
    start = np.array([3.0, -36.0])
    path = priority_path(STRIP, 3.5, 11.5, value, start)
    plain = lawnmower_path(STRIP, 3.5, 11.5)
    assert path[0, 0] > 6  # starts on the likely lanes
    assert expected_find_time(path, value, start) < 0.6 * expected_find_time(plain, value, start)
    r = 1.8
    grid = CoverageGrid(STRIP, resolution=0.25)
    f = PathFollower(path, speed=1.0)
    for t in np.arange(0, f.length, 0.25):
        x, y, _ = f.target(t)
        grid.mark(x, y, r)
    assert grid.fraction > 0.97


def test_uniform_value_gives_a_plain_sweep_from_the_near_end():
    path = priority_path(STRIP, 8.5, 11.5, lambda x, y: np.ones_like(x), start=np.array([0.0, -36.0]))
    assert path[0, 1] == pytest.approx(-30)
    f = PathFollower(path, 1.0)
    assert f.length == pytest.approx(2 * 60 + 6)  # same as a lawnmower sweep


def test_battery_drains_faster_in_wind_and_plans_the_trip_home():
    calm, windy = Battery(400), Battery(400)
    calm.use(100, airspeed=0)
    windy.use(100, airspeed=8)
    assert windy.charge < calm.charge == pytest.approx(0.75)
    assert power(8) > power(0)
    b = Battery(400)
    near, far = b.needed_to_return(10, 10, 3, 0), b.needed_to_return(80, 10, 3, 5)
    assert 0.05 < near < far < 0.5


def test_priority_is_never_expected_slower_than_plain_and_barely_longer():
    value = feature_prior([np.array([[-5, 5], [20, 8]])], np.array([[6, -20]]))
    start = np.array([6.0, -36.0])
    path = priority_path(STRIP, 4.5, 11.5, value, start)
    plain = lawnmower_path(STRIP, 4.5, 11.5)
    assert expected_find_time(path, value, start) <= expected_find_time(plain, value, start)
    extra = PathFollower(path, 1).length - PathFollower(plain, 1).length
    assert extra <= STRIP.width + 1e-6
