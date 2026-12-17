"""Outdoor world for the simulation: hills, grass, trees, cabins, rocks and people. 1 unit = 1 m."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image
from scipy import ndimage

from swarm.planner import Area
from swarm.vision import Camera

MARGIN = 20.0  # scenery continues this far past the search area
SUN = (40, -30, 70)  # direction towards the sun
CLOTHES = [(0.85, 0.15, 0.12), (0.95, 0.45, 0.05), (0.12, 0.25, 0.70), (0.90, 0.90, 0.88),
           (0.90, 0.75, 0.10), (0.45, 0.12, 0.50), (0.10, 0.50, 0.65)]
TROUSERS = [(0.12, 0.15, 0.30), (0.10, 0.10, 0.11), (0.35, 0.30, 0.24)]
SKIN = [(0.90, 0.72, 0.58), (0.72, 0.50, 0.36), (0.42, 0.27, 0.18)]
DRONE_COLOURS = [(0.12, 0.47, 0.71), (1.0, 0.5, 0.05), (0.17, 0.63, 0.17), (0.84, 0.15, 0.16), (0.58, 0.4, 0.74),
                 (0.55, 0.34, 0.29), (0.89, 0.47, 0.76), (0.5, 0.5, 0.5), (0.74, 0.74, 0.13), (0.09, 0.75, 0.81)]


def _noise(rng, n: int, cells: int) -> np.ndarray:
    """Smooth n x n noise, zero mean and unit variance, with about `cells` blobs across."""
    m = min(n, cells * 8)  # blur a small image and enlarge it: far quicker for big blobs
    img = ndimage.gaussian_filter(rng.normal(size=(m, m)), m / cells / 2.5, mode="wrap")
    if m < n:
        img = ndimage.zoom(img, n / m, order=1, mode="grid-wrap", grid_mode=True)
    return (img - img.mean()) / img.std()


# --- meshes: each returns (vertices, uvs, triangles) -------------------------------------------

def _revolve(radii, heights, rng=None, rough=0.0, sides=14):
    """Solid of revolution around z, optionally with a lumpy surface."""
    a = np.linspace(0, 2 * np.pi, sides + 1)
    v, uv, tri = [], [], []
    for i, (r, z) in enumerate(zip(radii, heights)):
        bump = 1 + rough * rng.normal(size=sides + 1) if rng is not None else np.ones(sides + 1)
        bump[-1] = bump[0]
        v.append(np.column_stack([r * bump * np.cos(a), r * bump * np.sin(a), np.full(sides + 1, z)]))
        uv.append(np.column_stack([a / np.pi, np.full(sides + 1, i / len(radii) * 2)]))
    n = sides + 1
    for i in range(len(radii) - 1):
        for j in range(sides):
            q = i * n + j
            tri += [(q, q + 1, q + n + 1), (q, q + n + 1, q + n)]
    return np.vstack(v), np.vstack(uv), np.array(tri)


def _merge(*meshes):
    v, uv, tri, base = [], [], [], 0
    for mv, mu, mt in meshes:
        v.append(mv); uv.append(mu); tri.append(mt + base)
        base += len(mv)
    return np.vstack(v), np.vstack(uv), np.vstack(tri)


def _moved(mesh, offset, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    return mesh[0] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + offset, mesh[1], mesh[2]


def _ball(rng=None, rough=0.0):
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    return _revolve(np.cos(a), np.sin(a), rng, rough)


def _pine():
    """Unit-height conifer: overlapping cones."""
    tiers = [_revolve([0, 0.26 * s, 0], [z, z, z + 0.36], sides=12)
             for z, s in [(0.12, 1.0), (0.30, 0.82), (0.48, 0.62), (0.64, 0.42)]]
    return _merge(*tiers)


def _gable_roof(lx, ly, h):
    x, y = lx / 2, ly / 2
    v = np.array([[-x, -y, 0], [x, -y, 0], [x, 0, h], [-x, 0, h],
                  [x, y, 0], [-x, y, 0], [x, 0, h], [-x, 0, h],
                  [-x, -y, 0], [-x, 0, h], [-x, y, 0], [x, -y, 0], [x, 0, h], [x, y, 0]], float)
    uv = np.array([[0, 0], [4, 0], [4, 2], [0, 2]] * 2 + [[0, 0], [1, 1], [2, 0]] * 2, float)
    tri = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 7], [4, 7, 6], [8, 9, 10], [11, 13, 12]])
    return v, uv, tri


class Scene:
    """Builds the world in a running PyBullet client. Everything is determined by `seed`."""

    def __init__(self, client: int, area: Area, n_people: int, seed: int, max_tree_height: float = 6.5):
        self.client, self.area, self.rng = client, area, np.random.default_rng(seed)
        self.side = max(area.width, area.height) + 2 * MARGIN
        self.centre = np.array([(area.x_min + area.x_max) / 2, (area.y_min + area.y_max) / 2])
        self._waves = [(amp, *(2 * np.pi / self.rng.uniform(*wl) * self._unit()), self.rng.uniform(0, 2 * np.pi))
                       for amp, wl in [(0.7, (45, 70)), (0.45, (30, 45)), (0.2, (20, 28))]]
        self._tmp = tempfile.TemporaryDirectory()
        self.obstacles: list[tuple[float, float, float]] = []  # x, y, clearance radius
        self.cabins: list[tuple[float, float]] = []
        self.person_bodies: list[list[int]] = []  # PyBullet bodies of each person, for labelling photos
        self._shadows: list[tuple[float, float, float, float]] = []  # x, y, height, radius
        self._drones: list[tuple[int, int]] = []
        self._build_terrain()
        self._load_textures()
        self._build_cabins()
        self._build_trees(max_tree_height)
        self._bake_shadows()
        self._build_rocks()
        self.people = self._build_people(n_people)
        self._tmp.cleanup()

    def _unit(self):
        a = self.rng.uniform(0, 2 * np.pi)
        return np.array([np.cos(a), np.sin(a)])

    def height(self, x, y):
        """Ground height (m). Stands in for the elevation map a real mission would carry."""
        return 1.5 + sum(a * np.sin(kx * np.asarray(x) + ky * np.asarray(y) + ph) for a, kx, ky, ph in self._waves)

    # --- helpers ---------------------------------------------------------------------------

    def _mesh(self, mesh, colour, scale=(1, 1, 1)) -> int:
        v, uv, tri = mesh
        f = Path(self._tmp.name) / f"m{len(list(Path(self._tmp.name).iterdir()))}.obj"
        a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
        face = np.cross(b - a, c - a)
        normals = np.zeros_like(v)
        for k in range(3):
            np.add.at(normals, tri[:, k], face)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
        lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in v] + [f"vt {u:.4f} {w:.4f}" for u, w in uv]
        lines += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in normals]
        lines += ["f " + " ".join(f"{i}/{i}/{i}" for i in t) for t in tri + 1]
        f.write_text("\n".join(lines) + "\n")
        self._last_mesh = str(f)
        return p.createVisualShape(p.GEOM_MESH, fileName=str(f), meshScale=list(scale), rgbaColor=[*colour, 1],
                                   specularColor=[0, 0, 0], physicsClientId=self.client)

    def _place(self, visual, pos, rpy=(0, 0, 0), texture=None) -> int:
        body = p.createMultiBody(0, -1, visual, list(pos), p.getQuaternionFromEuler(list(rpy)),
                                 physicsClientId=self.client)
        if texture is not None:
            p.changeVisualShape(body, -1, textureUniqueId=texture, physicsClientId=self.client)
        return body

    def _texture(self, name, rgb) -> int:
        f = Path(self._tmp.name) / f"{name}.png"
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(f)
        return p.loadTexture(str(f), physicsClientId=self.client)

    def _free(self, x: float, y: float, clearance: float) -> bool:
        return all(np.hypot(x - ox, y - oy) > clearance + r for ox, oy, r in self.obstacles)

    def _spot(self, clearance: float, margin: float, tries: int = 400):
        """Random free position; negative margin stays inside the area, positive may go outside it."""
        a = self.area
        for _ in range(tries):
            x = self.rng.uniform(a.x_min - margin, a.x_max + margin)
            y = self.rng.uniform(a.y_min - margin, a.y_max + margin)
            if all(np.hypot(x - ox, y - oy) > clearance + r for ox, oy, r in self.obstacles):
                return x, y
        return None

    # --- world -----------------------------------------------------------------------------

    def _build_terrain(self) -> None:
        n = int(self.side / 2) + 1
        g = np.linspace(-self.side / 2, self.side / 2, n)
        gx, gy = np.meshgrid(g + self.centre[0], g + self.centre[1], indexing="ij")
        z = self.height(gx, gy)
        # A textured mesh rather than a Bullet heightfield: the 3D window tiles a texture over each
        # heightfield cell, and a falling drone can pass through a heightfield between two steps.
        base = [*self.centre, float(z.mean())]
        u, w = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
        q = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
        tri = np.vstack([np.column_stack([q, q + n, q + n + 1]), np.column_stack([q, q + n + 1, q + 1])])
        visual = self._mesh((np.column_stack([gx.ravel() - base[0], gy.ravel() - base[1], z.ravel() - base[2]]),
                             np.column_stack([u.ravel(), w.ravel()]), tri), (1, 1, 1))
        solid = p.createCollisionShape(p.GEOM_MESH, fileName=self._last_mesh, flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
                                       physicsClientId=self.client)
        self.terrain = p.createMultiBody(0, solid, visual, base, physicsClientId=self.client)
        self.ground_image = self._paint_ground(2048)

    def _bake_shadows(self) -> None:
        """Paint soft shadows into the ground image (the renderer's own do not reach this far)."""
        n = len(self.ground_image)
        shade = np.zeros((n, n))
        g = (np.arange(n) + 0.5) / n * self.side - self.side / 2
        for x, y, h, radius in self._shadows:
            dx, dy = -h * SUN[0] / SUN[2] * 0.6, -h * SUN[1] / SUN[2] * 0.6
            c, r = x + dx - self.centre[0], y + dy - self.centre[1]
            i = slice(*np.searchsorted(g, [r - 2 * radius, r + 2 * radius]))
            j = slice(*np.searchsorted(g, [c - 2 * radius, c + 2 * radius]))
            d = np.hypot(g[i][:, None] - r, g[j][None, :] - c)
            shade[i, j] = np.maximum(shade[i, j], np.clip((radius - d) / 0.5, 0, 1))
        self.ground_image = self.ground_image * (1 - 0.5 * shade[..., None])
        p.changeVisualShape(self.terrain, -1, textureUniqueId=self._texture("ground", self.ground_image[::-1]),
                            rgbaColor=[1, 1, 1, 1], specularColor=[0, 0, 0], physicsClientId=self.client)

    def _paint_ground(self, n: int) -> np.ndarray:
        """Aerial-photo-like meadow with dry patches, bare soil and a footpath. Row 0 is y_min."""
        rng = self.rng
        dry = np.clip(0.45 + 0.3 * _noise(rng, n, 9) + 0.12 * _noise(rng, n, 60), 0, 1)[..., None]
        img = (1 - dry) * np.array([72, 98, 44]) + dry * np.array([128, 128, 72])
        soil = np.clip((_noise(rng, n, 14) - 1.5) * 1.6, 0, 1)[..., None]
        xs = np.linspace(0, 1, n)
        track = 0.5 + 0.13 * np.sin(5 * xs + rng.uniform(0, 6)) + 0.04 * np.sin(13 * xs + rng.uniform(0, 6))
        off = np.abs(xs[:, None] - track[None, :]) * self.side
        soil = np.maximum(soil, np.clip(1.6 - off / 0.7, 0, 1)[..., None] * 0.9)
        img = (1 - soil) * img + soil * np.array([136, 114, 84])
        lo = self.centre - self.side / 2
        self.trail = np.column_stack([lo[0] + xs * self.side, lo[1] + track * self.side])[::16]
        for cells, amp in [(250, 5), (700, 8)]:
            img = img + amp * _noise(rng, n, cells)[..., None]
        return np.clip(img + rng.normal(0, 4, (n, n, 1)), 0, 255)

    def _load_textures(self) -> None:
        grain = _noise(self.rng, 128, 40)[..., None]
        self.leaf_tex = self._texture("leaf", 205 + 38 * grain * np.ones(3))
        tiles = np.full((128, 128, 3), 215.0)
        tiles[::16] -= 60
        tiles[:, ::32] -= 25
        self.roof_tex = self._texture("roof", tiles + 8 * grain)

    def _build_cabins(self) -> None:
        for colour in [(0.50, 0.24, 0.18), (0.36, 0.37, 0.40)]:
            spot = self._spot(5.0, -7.0)
            if spot is None:
                continue
            x, y = spot
            lx, ly, yaw = self.rng.uniform(5, 7), self.rng.uniform(4, 5), self.rng.uniform(0, np.pi)
            z = float(self.height(x, y))
            walls = p.createVisualShape(p.GEOM_BOX, halfExtents=[lx / 2, ly / 2, 1.6], rgbaColor=[0.55, 0.42, 0.30, 1],
                                        physicsClientId=self.client)
            self._place(walls, (x, y, z + 0.9), (0, 0, yaw))
            self._place(self._mesh(_gable_roof(lx + 0.8, ly + 0.8, 1.5), colour), (x, y, z + 2.5), (0, 0, yaw),
                        self.roof_tex)
            self.obstacles.append((x, y, 4.5))
            self.cabins.append((x, y))
            self._shadows.append((x, y, 3.0, 3.4))

    def _build_trees(self, max_height: float) -> None:
        rng = self.rng
        pine = _pine()
        leafy = [_merge(*[(b[0] * r + off, b[1], b[2]) for b, r, off in
                          [(_ball(rng, 0.08), 0.36, (0, 0, 0.62)), (_ball(rng, 0.08), 0.25, (0.2, 0.08, 0.5)),
                           (_ball(rng, 0.08), 0.25, (-0.16, 0.15, 0.52)), (_ball(rng, 0.08), 0.24, (0, -0.2, 0.5))]])
                 for _ in range(3)]
        trunk = _revolve([0.035, 0.025], [0, 0.5], sides=7)
        kinds = []  # a few shared shapes, reused for every tree
        for h in np.linspace(0.6, 1.0, 4) * max_height:
            kinds.append((h, self._mesh(pine, (0.13, 0.27, 0.13), (h, h, h)), 0.26 * h))
        for mesh, h, c in zip(leafy, (0.6 * max_height, 0.72 * max_height, 0.85 * max_height),
                              [(0.24, 0.38, 0.13), (0.30, 0.42, 0.16), (0.20, 0.34, 0.14)]):
            kinds.append((h, self._mesh(mesh, c, (h, h, h)), 0.42 * h))
        trunks = [self._mesh(trunk, (0.30, 0.22, 0.15), (h, h, h)) for h, _, _ in kinds]
        woods = [(self._spot(0, 5), rng.uniform(5, 9)) for _ in range(4)]
        for k in range(int(self.side ** 2 / 110)):
            i = int(rng.integers(len(kinds)))
            h, crown, radius = kinds[i]
            if k % 2:
                spot = self._spot(0.6 * radius, MARGIN - 3)
            else:
                (wx, wy), spread = woods[int(rng.integers(len(woods)))]
                spot = tuple(rng.normal((wx, wy), spread))
                if any(np.hypot(spot[0] - ox, spot[1] - oy) < 0.6 * radius + r for ox, oy, r in self.obstacles):
                    continue
                if np.abs(np.array(spot) - self.centre).max() > self.side / 2 - 3:
                    continue
            if spot is None:
                continue
            pos = (*spot, float(self.height(*spot)) - 0.05)
            yaw = (0, 0, rng.uniform(0, 2 * np.pi))
            self._place(crown, pos, yaw, self.leaf_tex)
            self._place(trunks[i], pos, yaw)
            self.obstacles.append((*spot, 0.6 * radius))
            self._shadows.append((*spot, h, radius))

    def _build_rocks(self) -> None:
        for _ in range(int(self.side ** 2 / 450)):
            spot = self._spot(0.8, MARGIN - 3)
            if spot is None:
                continue
            g, s = self.rng.uniform(0.36, 0.52), self.rng.uniform(0.25, 0.9)
            rock = self._mesh(_ball(self.rng, 0.12), (g, g * 0.97, g * 0.90), (s, 0.75 * s, 0.5 * s))
            self._place(rock, (*spot, float(self.height(*spot))), (0, 0, self.rng.uniform(0, 6)))
            self.obstacles.append((*spot, s))

    def _build_people(self, n: int) -> np.ndarray:
        """Most lost people stay near a trail or a building; the rest wander anywhere."""
        spots = []
        a = self.area
        anchors = np.vstack([self.trail, np.reshape(self.cabins, (-1, 2))])
        inside = anchors[(anchors[:, 0] > a.x_min) & (anchors[:, 0] < a.x_max) &
                         (anchors[:, 1] > a.y_min) & (anchors[:, 1] < a.y_max)]
        for _ in range(n):
            spot = None
            if len(inside) and self.rng.random() < 0.6:
                for _ in range(100):
                    x, y = inside[int(self.rng.integers(len(inside)))] + self.rng.normal(0, 4.0, 2)
                    if a.x_min + 1 < x < a.x_max - 1 and a.y_min + 1 < y < a.y_max - 1 and self._free(x, y, 0.7):
                        spot = (x, y)
                        break
            spot = spot or self._spot(0.7, -1.0)
            if spot is None:
                raise RuntimeError("no free space left for people; use a larger area")
            self.person_bodies.append([])
            self._person(*spot, pose=str(self.rng.choice(["lying", "sitting", "standing"], p=[0.5, 0.25, 0.25])))
            self.obstacles.append((*spot, 2.0))
            spots.append(spot)
        return np.array(spots, dtype=float).reshape(-1, 2)

    def _person(self, x: float, y: float, pose: str) -> None:
        """1.75 m tall figure. Joints are in body coordinates: x sideways, y forwards/headwards, z up."""
        rng = self.rng
        top, legs, skin = (c[int(rng.integers(len(c)))] for c in (CLOTHES, TROUSERS, SKIN))
        if pose == "lying":
            hip, neck, head, z = (0, 0, .13), (0, .52, .13), (0, .75, .13), .13
            knees, feet = [(-.13, -.42, z), (.16, -.40, z + .08)], [(-.16, -.85, .08), (.12, -.82, .08)]
            elbows, hands = [(-.38, .35, z), (.36, .55, z)], [(-.50, .10, .08), (.52, .80, .08)]
        elif pose == "sitting":
            hip, neck, head = (0, 0, .15), (0, -.08, .65), (0, -.03, .88)
            knees, feet = [(-.14, .42, .42), (.14, .42, .42)], [(-.14, .68, .06), (.14, .68, .06)]
            elbows, hands = [(-.28, .10, .42), (.28, .10, .42)], [(-.16, .36, .45), (.16, .36, .45)]
        else:
            hip, neck, head = (0, 0, .90), (0, 0, 1.42), (0, .02, 1.64)
            knees, feet = [(-.10, .03, .48), (.10, .03, .48)], [(-.12, 0, .06), (.12, 0, .06)]
            elbows, hands = [(-.42, .02, 1.55), (.42, .02, 1.55)], [(-.50, .05, 1.85), (.50, .05, 1.85)]  # waving
        yaw = rng.uniform(0, 2 * np.pi)
        base = np.array([x, y, float(self.height(x, y))])
        if pose == "lying":
            base = base - _rot(yaw) @ np.array([0, -0.05, 0])
        limb = lambda a, b, r, c: self._capsule(base + _rot(yaw) @ np.array(a), base + _rot(yaw) @ np.array(b), r, c)
        for side in (-1, 1):  # a torso is wider than it is deep
            off = np.array([0.09 * side, 0, 0])
            limb(off + hip, off + neck, 0.125, top)
        for i in range(2):
            s = np.array([0.18 * (-1, 1)[i], 0, 0])
            limb(s * 0.5 + hip, knees[i], 0.085, legs)
            limb(knees[i], feet[i], 0.065, legs)
            limb(s + neck, elbows[i], 0.055, top)
            limb(elbows[i], hands[i], 0.045, skin)
        ball = p.createVisualShape(p.GEOM_SPHERE, radius=0.12, rgbaColor=[*skin, 1], physicsClientId=self.client)
        self.person_bodies[-1].append(self._place(ball, base + _rot(yaw) @ np.array(head)))

    def _capsule(self, a, b, radius, colour) -> None:
        d = np.asarray(b, float) - np.asarray(a, float)
        length = float(np.linalg.norm(d))
        shape = p.createVisualShape(p.GEOM_CAPSULE, radius=radius, length=length, rgbaColor=[*colour, 1],
                                    specularColor=[0, 0, 0], physicsClientId=self.client)
        rpy = (0.0, float(np.arccos(np.clip(d[2] / length, -1, 1))), float(np.arctan2(d[1], d[0])))
        self.person_bodies[-1].append(self._place(shape, (np.asarray(a) + b) / 2, rpy))

    # --- drones and cameras ------------------------------------------------------------------

    def add_drone_models(self, n: int) -> None:
        """Visible 1 m quadcopters. Physics uses the 9 cm Crazyflie, too small to see at this scale."""
        with tempfile.TemporaryDirectory() as d:
            self._tmp.name = d
            hubs = [(x, y, 0.0) for x in (-.35, .35) for y in (-.35, .35)]
            body = _revolve([0, .16, .2, .14, 0], [-.09, -.08, 0, .08, .1], sides=10)
            arms = [_moved(_bar(1.0, .05), (0, 0, 0), yaw) for yaw in (np.pi / 4, -np.pi / 4)]
            motors = [_moved(_revolve([.05, .05, 0], [-.05, .08, .08], sides=8), h) for h in hubs]
            rotors = _merge(*[_moved(_revolve([0, .24, .24, 0], [.09, .09, .10, .10], sides=16), h) for h in hubs])
            frame = self._mesh(_merge(body, *arms, *motors), (0.12, 0.12, 0.13))
            for j in range(n):
                tinted = self._mesh(rotors, DRONE_COLOURS[j % len(DRONE_COLOURS)])
                self._drones.append((self._place(frame, (0, 0, -50)), self._place(tinted, (0, 0, -50))))

    def move_drone_model(self, j: int, pos, quat) -> None:
        for body in self._drones[j]:
            p.resetBasePositionAndOrientation(body, pos, quat, physicsClientId=self.client)

    def photo(self, cam: Camera, pos: np.ndarray, noise: float = 3.0, gui: bool = False) -> np.ndarray:
        """What a drone's camera sees from `pos`, with sensor noise."""
        rgb = self._render(self._down_view(pos), cam.width, cam.height, cam.fov_deg, gui)
        return np.clip(rgb + self.rng.normal(0, noise, rgb.shape), 0, 255).astype(np.uint8)

    def labelled_photo(self, cam: Camera, pos: np.ndarray, noise: float = 3.0, min_pixels: int = 12):
        """A photo plus the pixel box (col0, row0, col1, row1) of every person visible in it."""
        proj = p.computeProjectionMatrixFOV(cam.fov_deg, cam.width / cam.height, 0.3, 300)
        img = p.getCameraImage(cam.width, cam.height, self._down_view(pos), proj, shadow=1, **self._light,
                               renderer=p.ER_TINY_RENDERER, physicsClientId=self.client)
        rgb = np.reshape(img[2], (cam.height, cam.width, 4))[..., :3].astype(float)
        seg = np.reshape(img[4], (cam.height, cam.width))
        boxes = []
        for bodies in self.person_bodies:
            rows, cols = np.nonzero(np.isin(seg, bodies))
            if len(rows) >= min_pixels:
                boxes.append((int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1))
        rgb = np.clip(rgb + self.rng.normal(0, noise, rgb.shape), 0, 255).astype(np.uint8)
        return rgb, boxes

    @staticmethod
    def _down_view(pos):
        return p.computeViewMatrix(list(pos), [pos[0], pos[1], pos[2] - 1], [0, 1, 0])

    _light = dict(lightDirection=list(SUN), lightDistance=100, lightColor=[1, 0.98, 0.92], lightAmbientCoeff=0.55,
                  lightDiffuseCoeff=0.55, lightSpecularCoeff=0.0)

    def overview(self, width: int = 960, height: int = 600, gui: bool = False) -> np.ndarray:
        """Picture of the whole scene from the south-west."""
        eye = [self.centre[0] - 0.30 * self.side, self.centre[1] - 0.52 * self.side, 0.30 * self.side]
        view = p.computeViewMatrix(eye, [self.centre[0], self.centre[1] - 0.06 * self.side, 0], [0, 0, 1])
        img, sky = self._render(view, width, height, 45, gui, with_sky=True)
        fade = np.linspace(0, 1, height)[:, None, None]
        blue = (1 - fade) * np.array([120, 165, 215]) + fade * np.array([235, 240, 242])
        return np.where(sky[..., None], blue, img).astype(np.uint8)

    def _render(self, view, w, h, fov, gui, with_sky=False):
        proj = p.computeProjectionMatrixFOV(fov, w / h, 0.3, 300)
        img = p.getCameraImage(w, h, view, proj, shadow=1, **self._light, physicsClientId=self.client,
                               renderer=p.ER_BULLET_HARDWARE_OPENGL if gui else p.ER_TINY_RENDERER)
        rgb = np.reshape(img[2], (h, w, 4))[..., :3].astype(float)
        return (rgb, np.reshape(img[3], (h, w)) > 0.99999) if with_sky else rgb


def _rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _bar(length: float, width: float):
    x, w = length / 2, width / 2
    v = np.array([[sx * x, sy * w, sz * w] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    tri = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, np.zeros((8, 2)), tri
