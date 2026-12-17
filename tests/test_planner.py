import numpy as np
import pytest

from swarm.planner import (Area, CoverageGrid, PathFollower, lawnmower_path, plan_swarm, share_path,
                           split_into_strips, split_path)

AREA = Area(-4, 4, -4, 4)


def test_strips_tile_the_area():
    strips = split_into_strips(AREA, 5)
    assert strips[0].x_min == AREA.x_min and strips[-1].x_max == AREA.x_max
    for a, b in zip(strips, strips[1:]):
        assert a.x_max == pytest.approx(b.x_min)


def test_lawnmower_lanes_respect_spacing():
    path = lawnmower_path(Area(0, 2, 0, 5), lane_spacing=0.9, altitude=1.5)
    xs = np.unique(path[:, 0])
    assert len(xs) == 3
    assert np.all(np.diff(xs) <= 0.9)
    assert np.all(path[:, 2] == 1.5)


@pytest.mark.parametrize("n", [1, 3, 5, 8])
def test_planned_paths_cover_whole_area(n):
    r = 0.6
    grid = CoverageGrid(AREA, resolution=0.05)
    for path in plan_swarm(AREA, n, sensor_radius=r, altitude=1.5):
        f = PathFollower(path, speed=1.0)
        for t in np.arange(0, f.length + 0.05, 0.05):
            x, y, _ = f.target(t)
            grid.mark(x, y, r)
    # Only the far corners (outside every lane's circle near the strip ends) can be missed.
    assert grid.fraction > 0.97


def test_follower_moves_at_constant_speed_and_stops():
    f = PathFollower(np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]]), speed=1.0)
    assert np.allclose(f.target(1.5), [1.5, 0, 0])
    assert np.allclose(f.target(5.0), [3, 2, 0])
    assert np.allclose(f.target(100), [3, 4, 0])
    assert f.done(7.0) and not f.done(6.9)


def sweep(grid, path, radius, until=np.inf):
    f = PathFollower(path, speed=1.0)
    for t in np.arange(0, min(f.length, until) + 0.05, 0.05):
        x, y, _ = f.target(t)
        grid.mark(x, y, radius)


def test_follower_with_start_time():
    f = PathFollower(np.array([[0, 0, 0], [4, 0, 0]]), speed=2.0, start_time=10.0)
    assert np.allclose(f.target(5), [0, 0, 0])
    assert np.allclose(f.target(11), [2, 0, 0])
    assert f.end_time == 12.0
    assert f.done(12.0) and not f.done(11.9)


def test_path_from_keeps_only_waypoints_ahead():
    f = PathFollower(np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]]), speed=1.0)
    assert np.allclose(f.path_from(1.0), [[1, 0, 0], [3, 0, 0], [3, 4, 0]])
    assert np.allclose(f.path_from(3.0), [[3, 0, 0], [3, 4, 0]])
    assert np.allclose(f.path_from(f.length), [[3, 4, 0]])


def test_progress_at_uses_real_position_behind_the_carrot():
    f = PathFollower(np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]]), speed=1.0)
    assert f.progress_at(np.array([2.8, 0, 0]), t=3.5) == pytest.approx(2.8, abs=0.02)


def test_split_path_gives_equal_connected_pieces():
    pieces = split_path(np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]]), 4)
    for piece in pieces:
        assert np.linalg.norm(np.diff(piece, axis=0), axis=1).sum() == pytest.approx(7 / 4)
    for a, b in zip(pieces, pieces[1:]):
        assert np.allclose(a[-1], b[0])


@pytest.mark.parametrize("n", [2, 3, 5, 8])
@pytest.mark.parametrize("when", [0.0, 0.4, 0.9])
def test_survivors_cover_failed_drones_area(n, when):
    r = 0.6
    paths = plan_swarm(AREA, n, sensor_radius=r, altitude=1.5)
    for dead in range(n):
        grid = CoverageGrid(AREA)
        f = PathFollower(paths[dead], speed=1.0)
        s = when * f.length
        sweep(grid, paths[dead], r, until=s)
        others = [j for j in range(n) if j != dead]
        extra = share_path(f.path_from(s), {j: paths[j][-1] for j in others}, {j: 2.0 + j for j in others})
        assert dead not in extra
        for j in range(n):
            if j != dead:
                sweep(grid, paths[j], r)
                if j in extra:
                    # Only the extra sweep counts, not the transit to it (wps[0] is the climb).
                    sweep(grid, extra[j][1:], r)
        assert grid.fraction > 0.97


def test_shared_work_flies_at_each_drones_own_altitude():
    remaining = np.array([[0, 0, 1.5], [0, 8, 1.5]])
    alts = {j: 2.0 + j for j in range(4)}
    extra = share_path(remaining, {j: np.array([j, 0, 1.5]) for j in range(4)}, alts)
    assert len(extra) == 4
    for j, wps in extra.items():
        assert np.all(wps[:, 2] == alts[j])


def test_short_remainder_goes_to_nearest_drone_only():
    remaining = np.array([[0, 0, 1.5], [0, 0.5, 1.5]])
    extra = share_path(remaining, {0: np.array([5, 0, 1.5]), 1: np.array([1, 0, 1.5])}, {0: 2, 1: 3})
    assert list(extra) == [1]


def test_nothing_left_to_share():
    assert share_path(np.array([[0, 0, 1.5]]), {0: np.zeros(3)}, {0: 2}) == {}


def test_mark_box_marks_only_the_photo_footprint():
    grid = CoverageGrid(AREA)
    grid.mark_box(0, 0, 2, 1)
    assert grid.fraction == pytest.approx(8 / 64, abs=0.01)
