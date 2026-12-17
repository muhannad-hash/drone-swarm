"""Turns a running mission into a captioned video for sharing.

Each frame shows a moving camera over the scene, the live feed of one drone's camera, a map
that fills in as the area is searched, the drones' batteries, and captions for what happens.
Frames come from the 3D window's renderer and are piped to ffmpeg.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sim.mission import Mission, colour

FPS = 30
FONT_FILES = ["/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"]
WEIGHTS = {"Avenir Next.ttc": {"bold": 0, "demi": 2, "medium": 5, "regular": 7},
           "HelveticaNeue.ttc": {"bold": 1, "demi": 1, "medium": 10, "regular": 0}}
BASE_STRIP = 10.0  # metres of ground below the search area shown on the map, where the drones land
GREEN, YELLOW, RED, ORANGE = (60, 220, 110), (255, 210, 60), (240, 70, 60), (255, 150, 40)


def font(size: int, weight: str = "regular"):
    for f in FONT_FILES:
        if Path(f).exists():
            return ImageFont.truetype(f, size, index=WEIGHTS[Path(f).name][weight])
    return ImageFont.load_default(size)


def rgb(c) -> tuple:
    return tuple(int(255 * v) for v in c)


class Recorder:
    def __init__(self, mission: Mission, path: str, size=(1080, 1080), speed: float = 2.0):
        if shutil.which("ffmpeg") is None:
            raise SystemExit("--record needs ffmpeg (brew install ffmpeg)")
        self.m, self.path = mission, Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = size
        self.u = min(size) / 1080  # layout unit: sizes below are for a 1080 px frame
        self.speed = speed
        self.step = speed / FPS  # simulated seconds per frame
        self.next_t = 0.0
        self.frames = 0
        self.ff = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        m = mission
        cfg = m.cfg
        self.title = (f"What happens when a search drone fails mid-mission?" if cfg.fail_drone is not None
                      else f"{cfg.drones} drones search {cfg.size:.0f} × {cfg.size:.0f} m of hills and woods")
        self.fonts = {k: font(int(s * self.u), wgt) for k, (s, wgt) in {
            "title": (58, "bold"), "sub": (30, "medium"), "caption": (38, "demi"), "hud": (26, "medium"),
            "hudbig": (30, "bold"), "small": (21, "medium"), "label": (19, "demi"), "end": (88, "bold"),
            "endsub": (34, "medium")}.items()}
        # Camera: current and wanted (target xyz, distance, yaw, pitch).
        self.view = np.array([0.0, -0.1 * cfg.size, 2.0, 0.95 * cfg.size, -30.0, -38.0])
        self.shot = None  # (until_t, kind, drone or None, fixed target or None)
        self.seen_events = 0
        self.captions: list[list] = []  # [shown since (video s), line 1, line 2, event kind]
        self.feed_drone = 0
        self.feed_switch = 0.0
        self.last_frame = None
        self.pauses: list[dict] = []  # key moments waiting to be shown with the picture stopped
        self.pausing = False
        self.people_seen = 0
        self.toured = False  # the "how to read this screen" walk-through has been shown
        self._feed_cache = None  # while paused nothing moves, so the camera feed is drawn once
        self._refresh = False
        self.rects: dict[str, tuple] = {}  # where each panel sits on the frame
        self._vp = None  # view-projection matrix of the last main render
        self._toward_cam = np.zeros(2)
        self.homes = np.array([d.home for d in mission.drones])
        self._map_base = self._make_map_base()

    # --- director ------------------------------------------------------------------------------

    def _new_events(self) -> None:
        """Key moments become pauses (the picture stops and explains); routine news becomes a caption."""
        m = self.m
        for e in m.events[self.seen_events:]:
            vt = self.frames / FPS
            if e.kind == "person":
                self.people_seen += 1
                if self.people_seen == 1:
                    self.pauses.append(dict(
                        secs=4.0, ring=np.array(e.pos, float), shot=(e.t + 5, "person", e.drone, e.pos),
                        lines=[f"Drone {e.drone} found a person",
                               "Seen in two photos from the air, so it is not a false alarm.",
                               "Green box in the live camera, green dot on the map."]))
                else:
                    if self._caption_start(vt) <= vt + 0.5:  # routine news: skip it rather than fall behind
                        self.captions.append([vt, f"Drone {e.drone} found person {self.people_seen}",
                                              "position sent to the rescue team", e.kind])
                    self._focus(e.t + 5, "person", e.drone, e.pos)
            elif e.kind == "failure":
                what = e.text.split(" ", 2)[2].split(" at ")[0]  # "drone 2 lost power at (..)" -> "lost power"
                self.pauses.append(dict(
                    secs=4.5, ring_drone=e.drone, shot=(e.t + 7, "failure", e.drone, None),
                    lines=[f"Drone {e.drone} {what}", "Its motors stop and it falls."]))
            elif e.kind == "battery":
                self.pauses.append(dict(
                    secs=4.5, ring_drone=e.drone, shot=(e.t + 6, "battery", e.drone, None),
                    lines=[f"Drone {e.drone} is low on battery",
                           "It keeps just enough charge to fly home against the wind."]))
            elif e.kind == "handoff":
                text = e.text[0].upper() + e.text[1:]
                cause = next((q for q in reversed(self.pauses) if q.get("ring_drone") == e.drone), None)
                if cause is not None:  # explain it in the pause for what caused it
                    who = text.split(" over ")[0]  # "Drones 0, 1 and 4 take"
                    cause["lines"].append(f"{who} over the part it had not searched yet.")
                    cause["secs"] += 1.5
                    cause["handoff"] = True
                else:
                    self.captions.append([self._caption_start(vt), text, "", e.kind])
            elif e.kind == "home":
                if m.search_done_at is None:  # an early return; the rest land together at the end
                    self.captions.append([self._caption_start(vt), f"Drone {e.drone} landed safely at base",
                                          e.text.split(" with ")[1] + " left", e.kind])
            elif e.kind == "done":
                self.shot = None
                self.pauses.append(dict(
                    secs=3.5, lines=["The whole area has been searched", "Now every drone flies back to base."],
                    highlight="map"))
        self.seen_events = len(m.events)

    def _caption_start(self, vt: float) -> float:
        """Captions queue up, so that each stays readable for at least 3 s of video."""
        return max(vt, self.captions[-1][0] + 3.0) if self.captions else vt

    def _focus(self, until, kind, drone, spot, force=False):
        if self.shot is not None and not force and self.shot[1] in ("failure", "battery") and self.m.t < self.shot[0]:
            return  # don't cut away from a failure for a routine find
        self.shot = (until, kind, drone, None if spot is None else np.array(spot, float))
        if drone is not None:
            self.feed_drone, self.feed_switch = drone, self.m.t + 8

    def _wanted_view(self) -> np.ndarray:
        m, cfg = self.m, self.m.cfg
        if self.shot is not None and m.t > self.shot[0]:
            self.shot = None
        if self.shot is None:
            # Follow the middle of the swarm, close enough to see the drones, slowly circling.
            flying = [m.obs[d.id][0:3] for d in m.drones if d.flying] or [np.array([0.0, 0.0, 2.0])]
            centre = np.mean(flying, axis=0)
            spread = max(np.ptp(np.array(flying)[:, :2], axis=0).max() if len(flying) > 1 else 0.0, 10.0)
            yaw = -30 + 0.6 * m.t
            return np.array([centre[0], centre[1], 2.0, min(0.95 * cfg.size, 0.75 * spread + 18), yaw, -40.0])
        _, kind, drone, spot = self.shot
        yaw = self.view[4]
        if kind == "base":
            centre = self.homes.mean(axis=0)
            spread = max(np.ptp(self.homes[:, 0]), 6.0)
            # From above the search area looking back at the landing row: the ground past the edge reads as distance.
            want = np.array([centre[0], centre[1], centre[2] + 0.5, 0.95 * spread + 8, 180.0, -45.0])
        elif spot is not None:
            want = np.array([*spot[:2], spot[2] + 0.5, 17.0, yaw, -52.0])
        else:
            pos = m.obs[drone][0:3]
            want = np.array([*pos, 15.0 if kind == "failure" else 20.0, yaw, -28.0 if kind == "failure" else -35.0])
        # Aim a little in front of the subject, so it sits in the upper half, clear of the caption.
        want[:2] += 0.25 * want[3] * self._toward_cam
        return want

    def _move_camera(self) -> None:
        want = self._wanted_view()
        a = 1 - np.exp(-(1 / FPS) / 0.8)  # slow, smooth camera moves
        d = want - self.view
        d[4] = (d[4] + 180) % 360 - 180
        self.view = self.view + a * d

    # --- drawing -------------------------------------------------------------------------------

    def _render_main(self) -> Image.Image:
        tx, ty, tz, dist, yaw, pitch = self.view
        view = p.computeViewMatrixFromYawPitchRoll([tx, ty, tz], dist, yaw, pitch, 0, 2)
        proj = p.computeProjectionMatrixFOV(50, self.w / self.h, 0.5, 500)
        img = p.getCameraImage(self.w, self.h, view, proj, shadow=1, renderer=p.ER_BULLET_HARDWARE_OPENGL,
                               physicsClientId=self.m.client)
        v = np.array(view).reshape(4, 4).T
        self._vp = np.array(proj).reshape(4, 4).T @ v
        back = v[2, :2]  # camera's backward direction, on the ground
        self._toward_cam = back / (np.linalg.norm(back) + 1e-9)
        px = np.reshape(img[2], (self.h, self.w, 4))[..., :3].astype(float)
        sky = np.reshape(img[3], (self.h, self.w)) > 0.9999
        fade = np.linspace(0, 1, self.h)[:, None, None] ** 0.7
        blue = (1 - fade) * np.array([95, 150, 210]) + fade * np.array([215, 230, 240])
        # Nothing rendered but looking downwards: past the edge of the modelled ground. Show distant hazy land.
        down = self._ray_down()
        haze, land = np.array([205, 218, 222]), np.array([112, 128, 84])
        t = np.clip(down / 0.25, 0, 1)[..., None]
        far = haze * (1 - t) + land * t
        back = np.where((down > 0)[..., None], far, blue)
        return Image.fromarray(np.where(sky[..., None], back, px).astype(np.uint8))

    def _ray_down(self) -> np.ndarray:
        """For each pixel, how steeply its view ray points down (0 or less at and above the horizon)."""
        inv = np.linalg.inv(self._vp)
        xs = (np.arange(self.w) + 0.5) / self.w * 2 - 1
        ys = 1 - (np.arange(self.h) + 0.5) / self.h * 2
        gx, gy = np.meshgrid(xs, ys)
        pts = lambda z: np.stack([gx, gy, np.full_like(gx, z), np.ones_like(gx)], -1) @ inv.T
        near, far = pts(-1.0), pts(1.0)
        d = far[..., :3] / far[..., 3:] - near[..., :3] / near[..., 3:]
        return -d[..., 2] / np.linalg.norm(d, axis=-1)

    def _feed(self) -> Image.Image:
        """Live picture from the drone camera, with reported spots marked."""
        if self._feed_cache is not None:
            if self.pausing and not self._refresh:
                return self._feed_cache
            self._pick_feed_drone()
            pos = self.m.obs[self.feed_drone][0:3]
            if not any(d.flying for d in self.m.drones) or pos[2] - float(self.m.scene.height(*pos[:2])) < 4.0:
                return self._feed_cache  # near the ground its camera would see nothing useful
        self._refresh = False
        self._pick_feed_drone()
        self._feed_cache = self._live_feed()
        return self._feed_cache

    def _pick_feed_drone(self) -> None:
        m = self.m
        flying = [d.id for d in m.drones if d.state == "search"] or [d.id for d in m.drones if d.flying]
        if (self.feed_drone not in flying or m.t > self.feed_switch) and flying:
            nxt = [j for j in flying if j > self.feed_drone] or flying
            self.feed_drone, self.feed_switch = nxt[0], m.t + 8

    def _live_feed(self) -> Image.Image:
        m = self.m
        j = self.feed_drone
        cam = m.cam
        eye = m.obs[j][0:3] - [0, 0, 0.4]
        view = p.computeViewMatrix(list(eye), [eye[0], eye[1], eye[2] - 1], [0, 1, 0])
        proj = p.computeProjectionMatrixFOV(cam.fov_deg, cam.width / cam.height, 0.3, 300)
        img = p.getCameraImage(cam.width, cam.height, view, proj, shadow=1, renderer=p.ER_BULLET_HARDWARE_OPENGL,
                               physicsClientId=m.client)
        pic = Image.fromarray(np.reshape(img[2], (cam.height, cam.width, 4))[..., :3].astype(np.uint8))
        scale = 1.6 * self.u
        pic = pic.resize((int(cam.width * scale), int(cam.height * scale)), Image.BILINEAR)
        d = ImageDraw.Draw(pic)
        for s in m.sightings.sightings:
            px = cam.project(eye, s.position)
            if px is None:
                continue
            x, y = px[0] * scale, px[1] * scale
            if not (-20 < x < pic.width + 20 and -20 < y < pic.height + 20):
                continue
            c = GREEN if s.confirmed else YELLOW
            r = 26 * self.u
            d.rectangle([x - r, y - r, x + r, y + r], outline=c, width=max(2, int(3 * self.u)))
            label = "PERSON" if s.confirmed else "checking"
            lx = min(max(x - r, 2), pic.width - d.textlength(label, font=self.fonts["label"]) - 2)
            ly = y - r - 22 * self.u if y - r - 22 * self.u > 2 else y + r + 2
            d.text((lx, ly), label, fill=c, font=self.fonts["label"])
        return pic

    def _make_map_base(self) -> Image.Image:
        m = self.m
        a, scene = m.area, m.scene
        n = len(scene.ground_image)
        lo = scene.centre - scene.side / 2
        to_px = lambda v, o: int((v - o) / scene.side * n)
        self.map_y0 = a.y_min - BASE_STRIP
        img = scene.ground_image[to_px(self.map_y0, lo[1]):to_px(a.y_max, lo[1]), to_px(a.x_min, lo[0]):to_px(a.x_max, lo[0])]
        side = int(240 * self.u)
        tall = int(side * (a.y_max - self.map_y0) / a.width)
        base = Image.fromarray(img[::-1].astype(np.uint8)).resize((side, tall), Image.BILINEAR)
        d = ImageDraw.Draw(base)
        d.line([0, side, side, side], fill=(255, 255, 255), width=max(1, int(2 * self.u)))
        for h in self.homes:  # landing pads
            x, y = (h[0] - a.x_min) / a.width * side, (a.y_max - h[1]) / a.width * side
            r = 9 * self.u
            d.rectangle([x - r, y - r, x + r, y + r], outline=(255, 255, 255), width=max(1, int(2 * self.u)))
        return base

    def _map(self) -> Image.Image:
        m = self.m
        a = m.area
        base = self._map_base.copy()
        side = base.width
        seen = np.zeros((base.height, side), np.uint8)  # the base strip is never darkened
        seen[:side] = np.asarray(Image.fromarray((~m.grid.seen.T[::-1]).astype(np.uint8) * 255).resize((side, side)))
        dark = Image.new("RGB", base.size, (20, 24, 30))
        base = Image.composite(dark, base, Image.fromarray((seen * 0.62).astype(np.uint8)))
        d = ImageDraw.Draw(base)
        xy = lambda x, y: ((x - a.x_min) / a.width * side, (a.y_max - y) / a.height * side)
        for s in m.sightings.confirmed:
            x, y = xy(*s.position[:2])
            r = 7 * self.u
            d.ellipse([x - r, y - r, x + r, y + r], fill=GREEN, outline=(0, 0, 0))
        for dr in m.drones:
            pos = m.obs[dr.id][0:3]
            x, y = xy(*pos[:2])
            r = 6 * self.u
            if dr.state == "failed":
                d.line([x - r, y - r, x + r, y + r], fill=RED, width=int(4 * self.u))
                d.line([x - r, y + r, x + r, y - r], fill=RED, width=int(4 * self.u))
            else:
                d.ellipse([x - r, y - r, x + r, y + r], fill=rgb(colour(dr.id)), outline=(255, 255, 255),
                          width=max(1, int(2 * self.u)))
        return base

    def _panel(self, img: Image.Image, box, alpha=150, radius=14):
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle(box, radius=int(radius * self.u), fill=(12, 16, 22, alpha))
        img.alpha_composite(layer)

    def _compose(self, scene_img: Image.Image) -> Image.Image:
        m, u, F = self.m, self.u, self.fonts
        img = scene_img.convert("RGBA")
        W, H = img.size
        pad = int(28 * u)

        # Top left: what this is, and the numbers.
        self.rects["hud"] = (pad, pad, pad + int(430 * u), pad + int(232 * u))
        self._panel(img, list(self.rects["hud"]))
        d = ImageDraw.Draw(img)
        x, y = pad + int(20 * u), pad + int(14 * u)
        d.text((x, y), "SWARM SEARCH & RESCUE", fill=(255, 255, 255), font=F["hudbig"])
        d.text((x, y + int(38 * u)), f"simulation · video at {self.speed:g}× speed", fill=(170, 185, 200), font=F["small"])
        found = len(m.sightings.confirmed)
        mins, secs = divmod(int(m.t), 60)
        rows = [("Time", f"{mins}:{secs:02d}"), ("Area searched", f"{m.grid.fraction:.0%}"),
                ("People reported", str(found)), ("Wind", f"{np.linalg.norm(m.env.wind):.0f} m/s")]
        for i, (k, v) in enumerate(rows):
            yy = y + int((74 + 34 * i) * u)
            d.text((x, yy), k, fill=(200, 210, 220), font=F["hud"])
            d.text((x + int(390 * u), yy), v, fill=(255, 255, 255), font=F["hud"], anchor="ra")

        # Top right: live drone camera.
        feed = self._feed()
        fx, fy = W - pad - feed.width, pad
        self.rects["feed"] = (fx - int(8 * u), fy - int(8 * u), W - pad + int(8 * u), fy + feed.height + int(40 * u))
        self._panel(img, list(self.rects["feed"]), 190)
        img.paste(feed, (fx, fy))
        d = ImageDraw.Draw(img)
        d.rectangle([fx, fy, fx + feed.width - 1, fy + feed.height - 1], outline=rgb(colour(self.feed_drone)),
                    width=max(2, int(3 * u)))
        d.ellipse([fx, fy + feed.height + int(12 * u), fx + int(14 * u), fy + feed.height + int(26 * u)], fill=RED)
        d.text((fx + int(22 * u), fy + feed.height + int(7 * u)), f"LIVE · drone {self.feed_drone} camera",
               fill=(255, 255, 255), font=F["small"])

        # Bottom right: search map.
        mp = self._map()
        mx, my = W - pad - mp.width, H - pad - mp.height
        self.rects["map"] = (mx - int(8 * u), my - int(40 * u), W - pad + int(8 * u), H - pad + int(8 * u))
        self._panel(img, list(self.rects["map"]), 190)
        img.paste(mp, (mx, my))
        d = ImageDraw.Draw(img)
        d.text((mx, my - int(34 * u)), "Map · dark = not searched", fill=(255, 255, 255), font=F["small"])

        # Bottom left: batteries.
        n = len(m.drones)
        bh = int((22 + 30 * n) * u)
        bx, by = pad, H - pad - bh
        self.rects["drones"] = (bx, by - int(36 * u), bx + int(330 * u), H - pad)
        self._panel(img, list(self.rects["drones"]), 160)
        d = ImageDraw.Draw(img)
        d.text((bx + int(16 * u), by - int(28 * u)), "Drones", fill=(255, 255, 255), font=F["small"])
        for i, dr in enumerate(m.drones):
            yy = by + int((10 + 30 * i) * u)
            d.ellipse([bx + int(16 * u), yy + int(4 * u), bx + int(30 * u), yy + int(18 * u)], fill=rgb(colour(dr.id)))
            d.text((bx + int(40 * u), yy), str(dr.id), fill=(255, 255, 255), font=F["small"])
            x0, x1 = bx + int(66 * u), bx + int(186 * u)
            d.rectangle([x0, yy + int(5 * u), x1, yy + int(19 * u)], outline=(140, 150, 160), width=1)
            ch = dr.battery.charge
            fill = GREEN if ch > 0.4 else YELLOW if ch > 0.2 else RED
            if dr.state != "failed":
                d.rectangle([x0 + 2, yy + int(5 * u) + 2, x0 + 2 + int((x1 - x0 - 4) * ch), yy + int(19 * u) - 2], fill=fill)
            label = {"search": f"{ch:.0%}", "return": f"{ch:.0%} home", "landed": "landed", "failed": "LOST"}[dr.state]
            d.text((x1 + int(10 * u), yy), label, fill=RED if dr.state == "failed" else (220, 225, 230), font=F["small"])

        # Caption.
        vt = self.frames / FPS
        live = [c for c in self.captions if 0 <= vt - c[0] < 3.5]
        if live and not self.pausing:
            t0, l1, l2, _ = live[-1]
            a = min(1.0, (vt - t0) / 0.25, (3.5 - (vt - t0)) / 0.35)
            self._caption(img, [l1, l2] if l2 else [l1], a, y_mid=self.caption_y)

        # Opening title.
        if vt < 3.5:
            a = min(1.0, (3.5 - vt) / 0.6)
            self._title(img, self.title, "Simulated drone swarm · autonomous search", a)
        return img

    @property
    def caption_y(self) -> float:
        return 0.565 * self.h  # between the camera feed above and the map below

    def _caption(self, img, lines, a, y_mid):
        """A heading and, below it, any number of smaller lines (wrapped to fit)."""
        F, u = self.fonts, self.u
        d = ImageDraw.Draw(img)
        sub = [w for ln in lines[1:] for w in _wrap(d, ln, F["sub"], img.width - 220 * u)]
        bw = max([d.textlength(lines[0], font=F["caption"])] + [d.textlength(ln, font=F["sub"]) for ln in sub]) + 60 * u
        bh = (66 + 38 * len(sub) + (8 if sub else 0)) * u
        x0, y0 = (img.width - bw) / 2, y_mid - bh / 2
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=int(18 * u), fill=(12, 16, 22, int(215 * a)))
        ld.text((img.width / 2, y0 + 12 * u), lines[0], fill=(255, 255, 255, int(255 * a)), font=F["caption"],
                anchor="ma")
        for i, ln in enumerate(sub):
            ld.text((img.width / 2, y0 + (64 + 38 * i) * u), ln, fill=(200, 215, 230, int(255 * a)), font=F["sub"],
                    anchor="ma")
        img.alpha_composite(layer)

    def _title(self, img, line, sub, a):
        F, u = self.fonts, self.u
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rectangle([0, 0, img.width, img.height], fill=(8, 12, 18, int(140 * a)))
        lines = _wrap(ld, line, F["title"], img.width - 160 * u)
        y = img.height / 2 - (len(lines) * 70 * u) / 2 - 30 * u
        for ln in lines:
            ld.text((img.width / 2, y), ln, fill=(255, 255, 255, int(255 * a)), font=F["title"], anchor="ma")
            y += 70 * u
        ld.text((img.width / 2, y + 24 * u), sub, fill=(190, 205, 220, int(255 * a)), font=F["sub"], anchor="ma")
        img.alpha_composite(layer)

    # --- output --------------------------------------------------------------------------------

    def on_step(self, m: Mission) -> None:
        if m.t + 1e-9 < self.next_t:
            return
        self.next_t += self.step
        self._new_events()
        if not self.toured and self.frames / FPS >= 3.6 and all(m.obs[d.id][2] > m.cruise - 1 for d in m.drones):
            self.toured = True
            self._tour()
        while self.pauses:
            self._pause(**self.pauses.pop(0))
        self._move_camera()
        frame = self._compose(self._render_main())
        self.last_frame = frame
        self._write(frame)

    # --- pauses --------------------------------------------------------------------------------

    def _tour(self) -> None:
        """Before the action starts, stop and point out what each part of the screen shows."""
        cfg = self.m.cfg
        wind = f", in {cfg.wind:g} m/s wind" if cfg.wind > 0 else ""
        steps = [
            ("hud", [f"{cfg.drones} drones search for missing people",
                     f"Each flies its own strip of a {cfg.size:g} × {cfg.size:g} m wooded hillside{wind}."]),
            ("feed", ["Live view from one drone's camera",
                      "Software looks for people in every photo. Nobody tells it where they are."]),
            ("map", ["The search map", "Dark = not searched yet. Coloured dots are the drones."]),
            ("drones", ["Battery of each drone",
                        "A drone flies home while it still has enough charge to get back."]),
        ]
        for key, lines in steps:
            self._pause(secs=3.2, lines=lines, highlight=key)

    def _pause(self, secs, lines, ring=None, ring_drone=None, shot=None, highlight=None, handoff=False,
               ring_drones=()):
        """Stop the mission for `secs` of video while the camera moves in and a caption explains."""
        m = self.m
        if shot is not None:
            until, kind, drone, spot = shot
            self.shot = (until, kind, drone, None if spot is None else np.array(spot, float))
            if drone is not None:
                self.feed_drone, self.feed_switch = drone, m.t + 8
        if handoff:
            highlight = "map"  # where the unsearched part it leaves behind shows as dark
        start = self.frames / FPS
        self.pausing, self._refresh = True, True  # draw the feed once, then hold it
        n = int(secs * FPS)
        for k in range(n):
            self._move_camera()
            img = self._compose(self._render_main())
            a = min(1.0, (k + 1) / (0.3 * FPS), (n - k) / (0.3 * FPS))
            pulse = 0.5 + 0.5 * np.sin(2 * np.pi * k / (1.2 * FPS))
            where = m.obs[ring_drone][0:3] if ring_drone is not None else ring
            if where is not None:
                self._ring(img, where, a, pulse, RED if shot and shot[1] == "failure" else YELLOW)
            for j in ring_drones:
                self._ring(img, m.obs[j][0:3], a, pulse, rgb(colour(j)), size=0.6)
            if highlight is not None:
                self._outline(img, self.rects[highlight], a, pulse)
            self._badge(img, a)
            self._caption(img, lines, a, self.caption_y)
            self.last_frame = img
            self._write(img)
        self.pausing = False
        for c in self.captions:  # captions waiting their turn should not be lost under the pause
            if c[0] >= start:
                c[0] += secs

    def _screen(self, xyz):
        clip = self._vp @ np.array([*xyz, 1.0])
        if clip[3] <= 1e-6:
            return None
        ndc = clip[:3] / clip[3]
        return (ndc[0] + 1) / 2 * self.w, (1 - ndc[1]) / 2 * self.h

    def _ring(self, img, xyz, a, pulse, colour_, size=1.0):
        at = self._screen(xyz)
        if at is None:
            return
        x, y = at
        r = (48 + 10 * pulse) * self.u * size
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).ellipse([x - r, y - r, x + r, y + r], outline=(*colour_, int(255 * a)),
                                      width=max(3, int(5 * self.u)))
        img.alpha_composite(layer)

    def _outline(self, img, rect, a, pulse):
        g = (6 + 3 * pulse) * self.u
        x0, y0, x1, y1 = rect
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle([x0 - g, y0 - g, x1 + g, y1 + g], radius=int(18 * self.u),
                                                outline=(*YELLOW, int(255 * a)), width=max(3, int(5 * self.u)))
        img.alpha_composite(layer)

    def _badge(self, img, a):
        """A small "paused" sign at the top, so nobody thinks the video froze."""
        u, F = self.u, self.fonts
        x, y = self.w / 2, int(30 * u)
        bw, bh = 150 * u, 40 * u
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        d.rounded_rectangle([x - bw / 2, y, x + bw / 2, y + bh], radius=int(bh / 2), fill=(*YELLOW, int(235 * a)))
        bx = x - bw / 2 + 20 * u
        for i in range(2):
            d.rectangle([bx + i * 10 * u, y + 11 * u, bx + i * 10 * u + 5 * u, y + bh - 11 * u], fill=(20, 20, 20, int(255 * a)))
        d.text((bx + 30 * u, y + bh / 2), "PAUSED", fill=(20, 20, 20, int(255 * a)), font=F["label"], anchor="lm")
        img.alpha_composite(layer)

    def _write(self, frame: Image.Image) -> None:
        self.ff.stdin.write(frame.convert("RGB").tobytes())
        self.frames += 1

    def finish(self, score: dict) -> None:
        """Closing card with the results, over the last frame."""
        if self.last_frame is None:
            return
        m, F, u = self.m, self.fonts, self.u
        landed = sum(d.state == "landed" for d in m.drones)
        lost_n = sum(d.state == "failed" for d in m.drones)
        if not any(d.flying for d in m.drones):
            self.shot = (np.inf, "base", None, None)
            self._pause(secs=4.5, highlight="drones", ring_drones=[d.id for d in m.drones if d.state == "landed"],
                        lines=["All drones are back at base",
                               f"{landed} landed safely" + (f", {lost_n} lost in the field" if lost_n else "") + "."])
        found, real = score["found"], score["real"]
        lost = sum(d.state == "failed" for d in m.drones)
        low = sum(e.kind == "battery" for e in m.events)
        mins, secs = divmod(int(round(m.search_done_at)), 60)
        lines = [(f"{found.sum()} of {len(found)}", "people found"),
                 (f"{(~real).sum()}", "false alarms"),
                 (f"{m.grid.fraction:.0%}", "of the area searched"),
                 (f"{mins}:{secs:02d}", "search time (simulated)")]
        events = []
        if lost:
            events.append(f"{lost} drone lost" if lost == 1 else f"{lost} drones lost")
        if low:
            events.append(f"{low} sent home on low battery")
        blurred = self.last_frame.convert("RGB").filter(ImageFilter.GaussianBlur(8 * u)).convert("RGBA")
        for k in range(int(5.5 * FPS)):
            a = min(1.0, k / (0.6 * FPS))
            img = Image.blend(self.last_frame, blurred, a)
            layer = Image.new("RGBA", img.size, (8, 12, 18, int(170 * a)))
            ld = ImageDraw.Draw(layer)
            top = img.height / 2 - 300 * u
            for i, (big, small) in enumerate(lines):
                y = top + i * 130 * u
                ld.text((img.width / 2 - 20 * u, y), big, fill=(255, 255, 255, int(255 * a)), font=F["end"], anchor="ra")
                ld.text((img.width / 2 + 10 * u, y + 36 * u), small, fill=(200, 215, 230, int(255 * a)),
                        font=F["endsub"])
            if events:
                ld.text((img.width / 2, top + 545 * u), " · ".join(events) + ", the others covered for them",
                        fill=(255, 200, 120, int(255 * a)), font=F["sub"], anchor="ma")
            ld.text((img.width / 2, img.height - 70 * u), "Python · PyBullet · gym-pybullet-drones",
                    fill=(150, 165, 180, int(255 * a)), font=F["small"], anchor="ma")
            img.alpha_composite(layer)
            self._write(img)

    def close(self) -> None:
        if self.ff.stdin and not self.ff.stdin.closed:
            self.ff.stdin.close()
        self.ff.wait()


def _wrap(d, text, fnt, width):
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if d.textlength(trial, font=fnt) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur]
