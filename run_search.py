"""Swarm search-and-rescue demo.

N simulated quadcopters search a hilly, wooded field for missing people, in wind, on limited
batteries. Each sweeps a strip and looks for people in photos from its own downward camera;
a spot seen in two photos is reported.
A drone that fails or runs low on battery hands its remaining area to the others.
Nothing in the search uses the people's true positions: those only score the reports.

    .venv/bin/python run_search.py                  # 3D window
    .venv/bin/python run_search.py --no-gui         # headless
    .venv/bin/python run_search.py --fail-drone 2   # drone 2 dies mid-sweep
    .venv/bin/python run_search.py --charge 100,100,100,25,100   # drone 3 starts low on battery
    .venv/bin/python run_search.py --record         # save results/mission.mp4
    .venv/bin/python run_search.py --detector yolo  # trained detector from models/person.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sim.mission import Mission, colour

RESULTS = Path(__file__).parent / "results"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drones", type=int, default=5)
    ap.add_argument("--targets", type=int, default=8, help="hidden people to find")
    ap.add_argument("--size", type=float, default=60.0, help="side of the square search area (m)")
    ap.add_argument("--altitude", type=float, default=10.0, help="sweep height above the average ground (m)")
    ap.add_argument("--speed", type=float, default=3.0, help="flying speed over the ground (m/s)")
    ap.add_argument("--photo-interval", type=float, default=1.0, help="seconds between a drone's photos")
    ap.add_argument("--seed", type=int, default=0, help="changes the landscape, the people and the gusts")
    ap.add_argument("--wind", type=float, default=4.0, help="mean wind speed (m/s); gusts add about 30%%")
    ap.add_argument("--wind-from", type=float, default=250.0, help="compass bearing the wind comes from (deg)")
    ap.add_argument("--battery", type=float, default=420.0, help="hover time on a full battery in calm air (s)")
    ap.add_argument("--charge", default="100", help="starting charge in %%: one value, or one per drone (90,80,...)")
    ap.add_argument("--priority", action="store_true",
                    help="start each sweep where people are most likely (near the trail and cabins); "
                         "made no measurable difference on these maps, see README")
    ap.add_argument("--detector", choices=["colour", "yolo"], default="colour",
                    help="people detector: hand-made colour rules, or a trained YOLO model (see notebooks/)")
    ap.add_argument("--model", default=str(Path(__file__).parent / "models" / "person.onnx"),
                    help="YOLO model file for --detector yolo")
    ap.add_argument("--no-gui", dest="gui", action="store_false")
    ap.add_argument("--realtime", action="store_true", help="slow the GUI down to real time")
    ap.add_argument("--fail-drone", type=int, help="index of a drone that loses power mid-mission")
    ap.add_argument("--fail-time", type=float, help="when it fails (s); default: halfway through its sweep")
    ap.add_argument("--record", nargs="?", const=str(RESULTS / "mission.mp4"), metavar="FILE",
                    help="save a video (opens the 3D window; needs ffmpeg). Default file: results/mission.mp4")
    ap.add_argument("--video-speed", type=float, default=2.0, help="how many times faster than real time the video runs")
    ap.add_argument("--video-size", type=int, nargs=2, default=(1080, 1080), metavar=("W", "H"),
                    help="video frame size; 1080 1350 suits a phone feed")
    args = ap.parse_args(argv)
    if args.drones < 1:
        ap.error("--drones must be at least 1")
    if args.size < 30:
        ap.error("--size must be at least 30")
    if args.altitude < 7:
        ap.error("--altitude must be at least 7 to clear the trees")
    if not 0 < args.speed <= 4:
        ap.error("--speed must be above 0 and at most 4; the controller loses the drone beyond that")
    if args.photo_interval <= 0:
        ap.error("--photo-interval must be positive")
    if not 0 <= args.wind <= 8:
        ap.error("--wind must be between 0 and 8 m/s")
    if args.battery <= 0:
        ap.error("--battery must be positive")
    try:
        args.charge = [float(c) for c in args.charge.split(",")]
    except ValueError:
        ap.error("--charge takes numbers, e.g. 100 or 100,80,25")
    if len(args.charge) not in (1, args.drones) or not all(0 < c <= 100 for c in args.charge):
        ap.error(f"--charge needs one value or {args.drones}, each above 0 and at most 100")
    if args.fail_drone is None:
        if args.fail_time is not None:
            ap.error("--fail-time needs --fail-drone")
    elif args.drones < 2:
        ap.error("--fail-drone needs at least 2 drones")
    elif not 0 <= args.fail_drone < args.drones:
        ap.error(f"--fail-drone must be between 0 and {args.drones - 1}")
    elif args.fail_time is not None and args.fail_time < 0:
        ap.error("--fail-time must not be negative")
    if args.video_speed <= 0 or min(args.video_size) < 320 or any(s % 2 for s in args.video_size):
        ap.error("--video-speed must be positive and --video-size even numbers of at least 320")
    if args.detector == "yolo" and not Path(args.model).exists():
        ap.error(f"no model at {args.model}; train one with notebooks/train_yolo.ipynb")
    if args.record:
        args.gui = True  # video frames come from the 3D window's renderer
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    mission = Mission(args)
    recorder = None
    if args.record:
        from sim.video import Recorder
        recorder = Recorder(mission, args.record, size=tuple(args.video_size), speed=args.video_speed)
    try:
        mission.run(on_step=recorder.on_step if recorder else None)
        overview = mission.scene.overview(gui=args.gui)
        s = mission.score()
        if recorder:
            recorder.finish(s)
    finally:
        if recorder:
            recorder.close()
        mission.close()

    found, real = s["found"], s["real"]
    times = s["find_times"]
    print("\n=== Mission report ===")
    print(f"drones: {args.drones}   area: {args.size:.0f} x {args.size:.0f} m   "
          f"wind: {args.wind:.0f} m/s from {args.wind_from:.0f} deg   priority search: {'on' if args.priority else 'off'}")
    print(f"search finished: {mission.search_done_at:.1f} s   all drones down: {mission.t:.1f} s (sim)")
    print(f"coverage: {mission.grid.fraction * 100:.1f}%   photos: {mission.photos}")
    print(f"people found: {found.sum()}/{len(found)}   false alarms: {(~real).sum()}"
          + (f"   average time to find: {times.mean():.1f} s" if len(times) else ""))
    print("batteries left: " + "  ".join(
        f"{d.id}:{d.battery.charge:.0%}" + ("" if d.state == "landed" else f" ({d.state})") for d in mission.drones))
    if args.fail_drone is not None and mission.failed_at is None:
        print(f"note: drone {args.fail_drone} was not searching any more at t={mission.fail_time:.1f} s, so it did not fail")
    print(f"wall-clock: {mission.wall_time:.1f} s")
    save_pictures(mission, s, overview, args)
    if recorder:
        print(f"saved video {args.record}")


def save_pictures(mission, s, overview, args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    area, scene, grid = mission.area, mission.scene, mission.grid
    found, real, spots = s["found"], s["real"], s["spots"]
    RESULTS.mkdir(exist_ok=True)
    Image.fromarray(overview).save(RESULTS / "overview.png")

    fig, ax = plt.subplots(figsize=(9, 8))
    h = scene.side / 2
    cx, cy = scene.centre
    ax.imshow(scene.ground_image.astype(np.uint8), origin="lower", extent=(cx - h, cx + h, cy - h, cy + h))
    unseen = np.where(grid.seen, np.nan, 1.0)
    ax.imshow(unseen.T, origin="lower", cmap="gray", alpha=0.6, vmin=1, vmax=2,
              extent=(area.x_min, area.x_max, area.y_min, area.y_max))
    ax.add_patch(plt.Rectangle((area.x_min, area.y_min), area.width, area.height, fill=False, ec="white", lw=1, ls="--"))
    for d in mission.drones:
        if d.trail:
            ax.plot(*np.array(d.trail)[:, :2].T, lw=1.6, color=colour(d.id), label=f"drone {d.id}")
    for pts, marker, c, label in [(scene.people[found], "*", "lime", "person found"),
                                  (scene.people[~found], "X", "red", "person missed"),
                                  (spots[~real], "s", "yellow", "false alarm")]:
        if len(pts):
            ax.scatter(*pts.T, marker=marker, s=170, c=c, edgecolors="k", label=label, zorder=5)
    if mission.failed_at is not None:
        j, xy = mission.failed_at
        ax.scatter(*xy, marker="P", s=180, c="orange", edgecolors="k", label=f"drone {j} failed", zorder=6)
    ax.set_xlim(area.x_min - 4, area.x_max + 4)
    ax.set_ylim(area.y_min - HOME_MARGIN, area.y_max + 4)
    ax.set_aspect("equal")
    ax.set_xlabel("metres")
    ax.set_title(f"{args.drones}-drone search: {grid.fraction * 100:.0f}% photographed, "
                 f"{found.sum()}/{len(found)} people found, {(~real).sum()} false alarms")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    fig.savefig(RESULTS / "coverage.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    reports = mission.reports
    if reports:
        cols = min(4, len(reports))
        rows = int(np.ceil(len(reports) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.0 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, r, ok in zip(axes.flat, reports, real):
            c0, r0, c1, r1 = r.box
            ax.imshow(r.photo)
            ax.add_patch(plt.Rectangle((c0 - 4, r0 - 4), c1 - c0 + 8, r1 - r0 + 8, fill=False, lw=2,
                                       ec="lime" if ok else "red"))
            ax.set_title(f"drone {r.drone}, t={r.t:.0f} s" + ("" if ok else " (false alarm)"), fontsize=9)
        fig.savefig(RESULTS / "detections.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    else:
        (RESULTS / "detections.png").unlink(missing_ok=True)  # don't leave an earlier mission's photos
    print(f"saved pictures in {RESULTS}")


HOME_MARGIN = 9.0

if __name__ == "__main__":
    main()
