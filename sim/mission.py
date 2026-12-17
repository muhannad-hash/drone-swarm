"""One search mission in the simulator: drones, wind, batteries, cameras, and handing work over.

Planning decisions come from `swarm/`; this module only connects them to the simulated world.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pybullet as p

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from sim.scene import DRONE_COLOURS, Scene
from swarm.battery import Battery, power
from swarm.planner import Area, CoverageGrid, PathFollower, share_path, split_into_strips
from swarm.priority import feature_prior, priority_path
from swarm.vision import Camera, SightingMap, detect_people

GROUND = 1.5  # average terrain height (m)
CORNER_TIME = 0.6  # smoothing of the target's motion, so drones don't tip over in turns (s)
MAX_CLIMB = 1.5  # vertical speed limit of the target (m/s)
MAX_ACCEL = 2.5  # acceleration limit of the target (m/s^2); harder stops cut the motors to idle
LAYER_GAP = 1.0  # vertical spacing of the drones' private transit layers (m)
HOME_OFFSET = 6.0  # take-off row, this far south of the search area (m)
LANDING_SPEED = 0.8  # final descent (m/s)
MAX_TIME = 900.0  # stop a mission that runs this long, whatever the drones are doing (s)


class WindyAviary(CtrlAviary):
    """CtrlAviary plus a steady wind with gusts, felt as aerodynamic drag on each drone."""

    DRAG = 0.00225  # N per (m/s)^2 of airspeed: a 5 m/s wind tilts a Crazyflie about 12 degrees
    GUST_TIME = 3.0  # s

    def __init__(self, *args, wind: np.ndarray, gust: float, seed: int, **kwargs):
        self.mean_wind = np.asarray(wind, float)
        self.gust_sd = gust
        self.gust = np.zeros(3)
        self._wind_rng = np.random.default_rng(seed + 1000)
        super().__init__(*args, **kwargs)

    @property
    def wind(self) -> np.ndarray:
        return self.mean_wind + self.gust

    def update_wind(self, dt: float) -> None:
        g = self.gust
        noise = self._wind_rng.normal(size=3) * [1, 1, 0.2]
        self.gust = g - g * dt / self.GUST_TIME + self.gust_sd * np.sqrt(2 * dt / self.GUST_TIME) * noise

    def _physics(self, rpm, nth_drone):
        super()._physics(rpm, nth_drone)
        body = int(self.DRONE_IDS[nth_drone])
        # Read the live state: the env's cached copy lags and misses manual repositioning.
        pos, _ = p.getBasePositionAndOrientation(body, physicsClientId=self.CLIENT)
        vel, _ = p.getBaseVelocity(body, physicsClientId=self.CLIENT)
        rel = self.wind - np.asarray(vel)
        p.applyExternalForce(body, -1, list(self.DRAG * np.linalg.norm(rel) * rel), pos, p.WORLD_FRAME,
                             physicsClientId=self.CLIENT)


@dataclass
class Drone:
    id: int
    home: np.ndarray  # landing spot on the ground
    layer: float  # private altitude for transits and extra work
    battery: Battery
    follower: PathFollower
    sweep_start: float  # distance along the follower's path where searching starts
    state: str = "search"  # search -> return -> landed, or failed
    landing: bool = False  # on the slow final descent
    carrot: np.ndarray = None  # smoothed target the controller chases
    carrot_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    upside_down: float = 0.0  # how long it has been tipped past 75 degrees (s)
    on_ground: bool = False  # down and held still
    next_photo: float = 0.0
    trail: list = field(default_factory=list)

    @property
    def flying(self) -> bool:
        return self.state in ("search", "return")


@dataclass
class Event:
    t: float
    kind: str  # person, failure, battery, handoff, home, done
    text: str
    drone: int | None = None
    pos: np.ndarray | None = None


@dataclass
class Report:
    t: float
    drone: int
    sighting: object
    photo: np.ndarray
    box: tuple


def near_teammate(cam: Camera, pos, det, others) -> bool:
    """True if a detection is just another drone in the picture; drones share their positions."""
    for other in others:
        px = cam.project(pos, other)
        if px is not None:
            reach = 1.0 * cam.focal / (pos[2] - other[2]) + 3
            if abs(px[0] - det.col) < reach and abs(px[1] - det.row) < reach:
                return True
    return False


class Mission:
    def __init__(self, cfg, log=print):
        self.cfg, self.log = cfg, log
        half = cfg.size / 2
        self.area = area = Area(-half, half, -half, half)
        self.cam = Camera()
        self.cruise = GROUND + cfg.altitude
        n = cfg.drones
        strips = split_into_strips(area, n)
        homes = np.array([[(s.x_min + s.x_max) / 2, area.y_min - HOME_OFFSET, 5.0] for s in strips])

        a = np.radians(cfg.wind_from)
        wind = -cfg.wind * np.array([np.sin(a), np.cos(a), 0.0])  # compass bearing the wind comes from
        # The simulator wants start positions before the hills exist, so drones are put on the ground afterwards.
        self.env = WindyAviary(drone_model=DroneModel.CF2X, num_drones=n, initial_xyzs=homes,
                               initial_rpys=np.zeros((n, 3)), physics=Physics.PYB, pyb_freq=240, ctrl_freq=48,
                               gui=cfg.gui, record=False, obstacles=False, user_debug_gui=False,
                               wind=wind, gust=0.3 * cfg.wind, seed=cfg.seed)
        self.client = c = self.env.getPyBulletClient()
        if cfg.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0, physicsClientId=c)
        p.removeBody(self.env.PLANE_ID, physicsClientId=c)
        log("building the landscape...")
        self.scene = scene = Scene(c, area, cfg.targets, cfg.seed, max_tree_height=min(6.5, cfg.altitude - 3.5))
        scene.add_drone_models(n)
        for j in range(n):
            homes[j, 2] = float(scene.height(*homes[j, :2])) + 0.1
            p.resetBasePositionAndOrientation(int(self.env.DRONE_IDS[j]), homes[j], [0, 0, 0, 1], physicsClientId=c)
        if cfg.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=c)
            p.configureDebugVisualizer(rgbBackground=[0.62, 0.76, 0.90], physicsClientId=c)
            p.resetDebugVisualizerCamera(cameraDistance=cfg.size * 0.75, cameraYaw=-25, cameraPitch=-32,
                                         cameraTargetPosition=[0, -0.1 * cfg.size, 0], physicsClientId=c)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1, physicsClientId=c)

        # Plan lanes for the narrowest view: the one over the highest ground.
        swath = self.cam.half_footprint(cfg.altitude - 1.35)[0]
        self.prior = feature_prior([scene.trail], np.array(scene.cabins)) if cfg.priority else (
            lambda x, y: np.ones_like(np.asarray(x, float)))
        self.drones = []
        for j, strip in enumerate(strips):
            path = priority_path(strip, 2 * swath * 0.8, self.cruise, self.prior, homes[j])
            route = np.vstack([homes[j], [*homes[j, :2], self.cruise], path])
            f = PathFollower(route, cfg.speed)
            charge = cfg.charge[j] if len(cfg.charge) > 1 else cfg.charge[0]
            self.drones.append(Drone(j, homes[j].copy(), self.cruise + LAYER_GAP * (1 + j),
                                     Battery(cfg.battery, charge / 100), f, sweep_start=f.cum[2],
                                     carrot=homes[j].copy(), next_photo=cfg.photo_interval * j / n))
        fail = cfg.fail_drone
        self.fail_time = None
        if fail is not None:
            d = self.drones[fail]
            self.fail_time = cfg.fail_time if cfg.fail_time is not None else (
                (d.sweep_start + d.follower.length) / 2 / cfg.speed)

        if getattr(cfg, "detector", "colour") == "yolo":
            from swarm.yolo import YoloDetector
            self.detect = YoloDetector(cfg.model)
        else:
            self.detect = detect_people
        self.ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(n)]
        self.action = np.zeros((n, 4))
        self.sightings = SightingMap()
        self.reports: list[Report] = []
        self.events: list[Event] = []
        self.grid = CoverageGrid(area, resolution=0.25)
        self.photos = 0
        self.t = 0.0
        self.obs = None
        self.search_done_at = None
        self.failed_at = None

    # --- decisions -------------------------------------------------------------------------

    def event(self, kind, text, drone=None, pos=None):
        self.events.append(Event(self.t, kind, text, drone, pos))
        self.log(f"[t={self.t:5.1f}s] {text}")

    def wind_speed(self) -> float:
        return float(np.linalg.norm(self.env.mean_wind))

    def return_need(self, d: Drone, frm: np.ndarray) -> float:
        dist = np.linalg.norm(frm[:2] - d.home[:2]) + abs(d.layer - frm[2])
        return d.battery.needed_to_return(dist, d.layer - d.home[2], self.cfg.speed, self.wind_speed())

    def can_help(self, d: Drone, extra_m: float) -> bool:
        """Whether a drone has the charge to finish its own work, `extra_m` metres more, and get home."""
        own = d.follower.length - d.follower.progress(self.t)
        seconds = (own + extra_m) / self.cfg.speed
        use = seconds * power(self.cfg.speed + self.wind_speed()) / d.battery.endurance_s
        return d.battery.charge - use - self.return_need(d, d.follower.wp[-1]) > 0.05

    def hand_off(self, d: Drone, pos: np.ndarray) -> None:
        """Give a drone's unswept path to the others."""
        cfg, t = self.cfg, self.t
        f = d.follower
        flown = f.progress_at(pos, t, max_lag=1.5 * cfg.speed)
        # Photos are taken at intervals, so step back to where the last one was surely taken.
        start = max(d.sweep_start, flown - cfg.photo_interval * cfg.speed)
        if start >= f.length - 1e-6:
            return
        remaining = f.path_from(start)
        metres = float(np.linalg.norm(np.diff(remaining[:, :2], axis=0), axis=1).sum())
        others = [o for o in self.drones if o.state == "search" and o is not d]
        helpers = [o for o in others if self.can_help(o, metres / max(1, len(others)) + 40)]
        if not helpers:
            self.event("handoff", f"no drone has the charge to take over {metres:.0f} m of drone {d.id}'s sweep", d.id)
            return
        extra = share_path(remaining, {o.id: o.follower.wp[-1] for o in helpers},
                           {o.id: o.layer for o in helpers}, min_piece=8.0)
        for j, wps in extra.items():
            o = self.drones[j]
            o.follower = PathFollower(np.vstack([o.follower.path_from(o.follower.progress(t)), wps]),
                                      cfg.speed, start_time=t)
            o.sweep_start = 0.0
        ids = [str(j) for j in sorted(extra)]
        who = f"drone {ids[0]} takes" if len(ids) == 1 else f"drones {', '.join(ids[:-1])} and {ids[-1]} take"
        self.event("handoff", f"{who} over drone {d.id}'s remaining {metres:.0f} m", d.id)

    def go_home(self, d: Drone, pos: np.ndarray) -> None:
        h = d.home
        route = np.array([pos, [*pos[:2], d.layer], [*h[:2], d.layer], [*h[:2], h[2] + 1.5]])
        d.follower = PathFollower(route, self.cfg.speed, start_time=self.t)
        d.state = "return"

    def land(self, d: Drone) -> None:
        """Slow final descent; the target is below ground so the drone settles onto it."""
        top = d.follower.wp[-1]
        d.follower = PathFollower(np.array([top, top - [0, 0, 2.5]]), LANDING_SPEED, start_time=self.t)
        d.landing = True

    def settle(self, d: Drone, pos, quat) -> None:
        """Rest a drone that is down on the ground and hold it there.

        A tiny falling drone can pass through the terrain between physics steps, and the wind
        would slide a resting one along; real ones stay where they come down.
        """
        body = int(self.env.DRONE_IDS[d.id])
        ground = float(self.scene.height(*pos[:2]))
        p.resetBasePositionAndOrientation(body, [pos[0], pos[1], ground + 0.03], quat, physicsClientId=self.client)
        p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0], physicsClientId=self.client)
        p.changeDynamics(body, -1, mass=0, physicsClientId=self.client)
        d.on_ground = True

    def lose(self, d: Drone, pos: np.ndarray, why: str) -> None:
        d.state = "failed"
        self.action[d.id, :] = 0.0  # motors off: it drops out of the sky
        self.failed_at = (d.id, pos[:2].copy())
        self.event("failure", f"drone {d.id} {why} at ({pos[0]:+.0f}, {pos[1]:+.0f})", d.id, pos.copy())

    # --- main loop ---------------------------------------------------------------------------

    def run(self, on_step=None) -> None:
        cfg, env, scene, cam = self.cfg, self.env, self.scene, self.cam
        dt = env.CTRL_TIMESTEP
        wall0 = time.time()
        for k in itertools.count():
            self.obs, *_ = env.step(self.action)
            obs = self.obs
            self.t = t = k / env.CTRL_FREQ
            env.update_wind(dt)
            if k % 2 == 0:
                for d in self.drones:
                    scene.move_drone_model(d.id, obs[d.id][0:3], obs[d.id][3:7])

            for d in self.drones:
                pos, vel = obs[d.id][0:3], obs[d.id][10:13]
                if not d.flying:
                    if not d.on_ground and pos[2] - float(scene.height(*pos[:2])) < 0.08:
                        self.settle(d, pos, obs[d.id][3:7])
                    continue
                d.trail.append(pos.copy())
                d.battery.use(dt, float(np.linalg.norm(vel - env.wind)))
                if d.id == cfg.fail_drone and t >= self.fail_time and d.state == "search":
                    self.lose(d, pos, "lost power")
                    self.hand_off(d, pos)
                    continue
                if d.battery.charge <= 0:
                    self.lose(d, pos, "ran out of battery")
                    if d.state == "search":
                        self.hand_off(d, pos)
                    continue
                if d.state == "search":
                    if k % 12 == 0 and pos[2] > self.cruise - 1 and d.battery.charge < self.return_need(d, pos):
                        self.event("battery", f"drone {d.id} is low on battery ({d.battery.charge:.0%}) "
                                              "and heads home", d.id, pos.copy())
                        self.hand_off(d, pos)
                        self.go_home(d, pos)
                    elif d.follower.done(t) and np.linalg.norm(d.carrot - d.follower.wp[-1]) < 0.5:
                        self.go_home(d, pos)
                        if all(o.state != "search" for o in self.drones):
                            self.search_done_at = t
                            self.event("done", "search complete; all drones heading home")
                elif not d.landing and d.follower.done(t) and np.linalg.norm(d.carrot - d.follower.wp[-1]) < 0.3:
                    self.land(d)
                elif d.landing and pos[2] - float(scene.height(*pos[:2])) < 0.25:
                    d.state = "landed"
                    self.action[d.id, :] = 0.0
                    self.event("home", f"drone {d.id} landed with {d.battery.charge:.0%} battery", d.id)
                    continue

                tilt = np.degrees(np.abs(obs[d.id][7:9])).max()
                d.upside_down = d.upside_down + dt if tilt > 75 else 0.0
                if d.upside_down > 0.5:
                    was_searching = d.state == "search"
                    self.lose(d, pos, "crashed")
                    if was_searching:
                        self.hand_off(d, pos)
                    continue
                velocity = (d.follower.target(t) - d.carrot) / CORNER_TIME
                velocity[2] = np.clip(velocity[2], -MAX_CLIMB, MAX_CLIMB)
                change = velocity - d.carrot_vel
                limit = MAX_ACCEL * dt
                if np.linalg.norm(change) > limit:
                    velocity = d.carrot_vel + change * limit / np.linalg.norm(change)
                d.carrot_vel = velocity
                d.carrot = d.carrot + velocity * dt
                self.action[d.id, :], _, _ = self.ctrl[d.id].computeControlFromState(
                    control_timestep=dt, state=obs[d.id], target_pos=d.carrot, target_rpy=np.zeros(3),
                    target_vel=velocity)
                if t >= d.next_photo and pos[2] > self.cruise - 1.0:
                    d.next_photo = t + cfg.photo_interval
                    self.take_photo(d, pos)

            if on_step is not None:
                on_step(self)
            if cfg.gui and cfg.realtime:
                time.sleep(max(0.0, t - (time.time() - wall0)))
            if all(not d.flying for d in self.drones) or t >= MAX_TIME:
                if t >= MAX_TIME:
                    self.event("done", f"mission stopped at the {MAX_TIME:.0f} s time limit")
                if self.search_done_at is None:
                    self.search_done_at = t
                break
        self.wall_time = time.time() - wall0

    def take_photo(self, d: Drone, pos: np.ndarray) -> None:
        cam, scene, area = self.cam, self.scene, self.area
        self.photos += 1
        eye = pos - [0, 0, 0.4]  # the camera hangs below the drone
        above_ground = eye[2] - float(scene.height(*eye[:2]))
        self.grid.mark_box(*eye[:2], *cam.half_footprint(above_ground))
        photo = scene.photo(cam, eye, gui=self.cfg.gui)
        d.last_photo = (self.t, eye, photo)
        others = [self.obs[o.id][0:3] for o in self.drones if o is not d]
        for det in self.detect(photo, above_ground / cam.focal):
            if near_teammate(cam, eye, det, others):
                continue
            spot = cam.to_ground(eye, det.col, det.row, scene.height)
            if not (area.x_min <= spot[0] <= area.x_max and area.y_min <= spot[1] <= area.y_max):
                continue
            new = self.sightings.add(spot)
            if new is not None:
                self.reports.append(Report(self.t, d.id, new, photo, det.box))
                self.event("person", f"drone {d.id} reports a person at ({spot[0]:+.0f}, {spot[1]:+.0f})",
                           d.id, spot)
                if self.cfg.gui and not getattr(self.cfg, "record", None):
                    p.addUserDebugLine(spot, spot + [0, 0, 8], [0, 1, 0.2], 4, physicsClientId=self.client)

    def close(self) -> None:
        self.env.close()

    # --- scoring (uses the true positions, which the search never sees) -----------------------

    def score(self, match_radius: float = 2.0) -> dict:
        people = self.scene.people
        spots = np.array([r.sighting.position[:2] for r in self.reports]).reshape(-1, 2)
        gaps = np.linalg.norm(people[:, None] - spots[None], axis=2)
        found = (gaps < match_radius).any(axis=1)
        real = (gaps < match_radius).any(axis=0)
        times = [min(r.t for r, g in zip(self.reports, gaps[i]) if g < match_radius)
                 for i in range(len(people)) if found[i]]
        return dict(found=found, real=real, spots=spots, find_times=np.array(times))


def colour(j: int):
    return DRONE_COLOURS[j % len(DRONE_COLOURS)]
