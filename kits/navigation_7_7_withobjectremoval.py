

import argparse
import base64
import copy
import heapq
import importlib
import io
import json
import math
import os
import sys
import time

import numpy as np

os.environ.setdefault("LITELLM_LOG", "ERROR")

BASE_MODULE = os.environ.get(
    "SAGE_BASE_MODULE",
    "scene_7_7_2",
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    B = importlib.import_module(BASE_MODULE)
except Exception as e:
    raise RuntimeError(
        f"Could not import base module '{BASE_MODULE}'. Put this script in the "
        f"same directory as it, or set SAGE_BASE_MODULE. Underlying error: {e}"
    )

from isaacsim_utils import start_simulation_app, get_layout_scene_loaded
import isaacsim_utils


_REQUIRED_FROM_BASE = (
    "build_combined_layout", "remove_doors", "open_connecting_doorway",
    "add_dome_light", "add_invisible_ground_plane", "find_link",
    "attach_camera_to_link", "attach_marker",
)
_missing = [n for n in _REQUIRED_FROM_BASE if not hasattr(B, n)]
if _missing:
    raise RuntimeError(
        f"Base module '{BASE_MODULE}' is missing required function(s): "
        f"{_missing}. Your on-disk base is an older/different version than the "
        f"one this navigator was written against. Update the base file or set "
        f"SAGE_BASE_MODULE to the correct one."
    )

def _fallback_point_bbox_dist(px, py, b):
    dx = max(b[0] - px, 0.0, px - b[2])
    dy = max(b[1] - py, 0.0, py - b[3])
    return math.hypot(dx, dy)


def _fallback_bounds(room):
    xs, ys = [], []
    for w in room["walls"]:
        xs += [w["start_point"]["x"], w["end_point"]["x"]]
        ys += [w["start_point"]["y"], w["end_point"]["y"]]
    return min(xs), min(ys), max(xs), max(ys)


def _fallback_find_wall(room, wall_id):
    for w in room["walls"]:
        if w["id"] == wall_id:
            return w
    return None


def _fallback_door_center_world(wall, door):
    sx, sy = wall["start_point"]["x"], wall["start_point"]["y"]
    ex, ey = wall["end_point"]["x"], wall["end_point"]["y"]
    L = math.hypot(ex - sx, ey - sy)
    p = door["position_on_wall"]
    return sx + (ex - sx) * p, sy + (ey - sy) * p, L


def _fallback_wall_outward_normal(wall, b):
    sx, sy = wall["start_point"]["x"], wall["start_point"]["y"]
    ex, ey = wall["end_point"]["x"], wall["end_point"]["y"]
    L = math.hypot(ex - sx, ey - sy) or 1.0
    ux, uy = (ex - sx) / L, (ey - sy) / L
    nx, ny = -uy, ux
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    mx, my = (sx + ex) / 2.0, (sy + ey) / 2.0
    if (mx - cx) * nx + (my - cy) * ny < 0.0:
        nx, ny = -nx, -ny
    return nx, ny


def _fallback_room_containing(rooms, x, y, pad=0.05):
    best, best_d = None, None
    for r in rooms:
        minx, miny, maxx, maxy = _fallback_bounds(r)
        if minx - pad <= x <= maxx + pad and miny - pad <= y <= maxy + pad:
            return r
        cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
        d = (x - cx) ** 2 + (y - cy) ** 2
        if best_d is None or d < best_d:
            best, best_d = r, d
    return best


def _fallback_object_id(o):
    for k in ("id", "source_id", "instance_id", "uid", "asset_id"):
        if o.get(k) is not None:
            return o.get(k)
    return None


def _fallback_object_name(o):
    for k in ("name", "category", "label", "class", "object_name",
              "description", "caption"):
        v = o.get(k)
        if v:
            return v
    return o.get("place_id") or "object"


def _fallback_quat_to_yaw_degrees(quat_wxyz):
    w, x, y, z = quat_wxyz
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.degrees(np.arctan2(siny_cosp, cosy_cosp)))


for _name, _fb in (
    ("_point_bbox_dist", _fallback_point_bbox_dist),
    ("_bounds", _fallback_bounds),
    ("_find_wall", _fallback_find_wall),
    ("_door_center_world", _fallback_door_center_world),
    ("_wall_outward_normal", _fallback_wall_outward_normal),
    ("_room_containing", _fallback_room_containing),
    ("_object_id", _fallback_object_id),
    ("_object_name", _fallback_object_name),
    ("quat_to_yaw_degrees", _fallback_quat_to_yaw_degrees),
):
    if not hasattr(B, _name):
        print(f"[compat] base module lacks {_name}; using a local fallback.")
        setattr(B, _name, _fb)


GRID_RES        = 0.10
ROBOT_RADIUS    = 0.35
GRID_PAD        = 1.0

CRUISE_SPEED    = 0.6
DOOR_SPEED      = 0.35
MAX_LINEAR      = 1.0
MAX_ANGULAR     = 1.0
K_YAW           = 1.5
K_VEL           = 0.8
ALIGN_THRESH    = 0.45
WAYPOINT_TOL    = 0.35
GOAL_TOL        = 0.50

DOOR_APPROACH    = 0.70
DOOR_LATCH_MARGIN = 0.50

CROSS_CENTER_TOL  = 0.06
CROSS_RECENTER    = 0.12
CROSS_YAW_TOL     = 0.12
CROSS_REACH_MIN   = 0.55

GOAL_THROUGH     = 0.35
DOOR_POCKET_DEPTH = 0.80

ENABLE_FALL_RECOVERY = True
FALL_Z          = 0.55
FALL_HOLD_S     = 0.4
FALL_RECOVER_Z  = 1.05
MAX_FALL_RECOVERIES = 8

STUCK_SECONDS   = 4.0
STUCK_MOVE_EPS  = 0.08
STUCK_TURN_EPS  = 0.10
FOLLOW_GRACE_SECONDS = 3.0
WARMUP_SECONDS  = 1.2
DONE_LINGER_FRAMES = 30

REPLAN_SECONDS  = 3.0
CORRIDOR_HALF   = 0.60
REMOVE_IF_NO_OPEN_SPOT = False

LLM_MODEL       = os.environ.get("LLM_MODEL",
                                 "huggingface/Qwen/Qwen2.5-VL-72B-Instruct")
LLM_API_KEY     = os.environ.get("LLM_API_KEY", "")
LLM_API_BASE    = os.environ.get("LLM_API_BASE") or None
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.5"))
LLM_TIMEOUT     = 60

if LLM_API_BASE and LLM_MODEL.startswith("huggingface/"):
    LLM_MODEL = "openai/" + LLM_MODEL.split("/", 1)[1]
    print(f"[vlm] local api_base set -> routing OpenAI-style as '{LLM_MODEL}'")
if LLM_API_BASE and not LLM_API_KEY:
    LLM_API_KEY = "sk-local"

CAMERA_LINK = getattr(B, "CAMERA_LINK", "pelvis")
CAMERA_RES  = getattr(B, "CAMERA_RESOLUTION", (640, 480))

PHYSICS_DT   = 1 / 200
RENDERING_DT = 8 / 200

SAVE_DEBUG_GRID = True
DEBUG_DIR       = "nav_debug"

OPEN_POV_VIEWPORT = True
SLOWMO_SLEEP      = 0.0


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = _clamp(((px - ax) * dx + (py - ay) * dy) / l2, 0.0, 1.0)
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _convex_hull(points):
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _point_in_hull(hull, x, y, eps=1e-9):
    n = len(hull)
    if n < 3:
        return False
    for i in range(n):
        ax, ay = hull[i]
        bx, by = hull[(i + 1) % n]
        if (bx - ax) * (y - ay) - (by - ay) * (x - ax) < -eps:
            return False
    return True


def _room_hull(room):
    pts = []
    for w in room.get("walls", []):
        pts.append((w["start_point"]["x"], w["start_point"]["y"]))
        pts.append((w["end_point"]["x"], w["end_point"]["y"]))
    return _convex_hull(pts)


def _obj_radius(o):
    dims = o.get("dimensions", {}) or {}
    return 0.5 * max(dims.get("width", 0.0) or 0.0,
                     dims.get("length", 0.0) or 0.0)


def _floor_objects(room):
    return [o for o in room.get("objects", []) if o.get("place_id") == "floor"]


def find_exit_door(placed_rooms, probe=0.6):
    last = placed_rooms[-1]
    b_last = B._bounds(last)

    nav = last.get("_nav_exit")
    if nav is not None:
        cx, cy = nav["center"]
        nx, ny = nav["out_normal"]
        w = B._find_wall(last, nav.get("wall_id")) if nav.get("wall_id") else None
        if w is not None:
            sx, sy = w["start_point"]["x"], w["start_point"]["y"]
            ex, ey = w["end_point"]["x"], w["end_point"]["y"]
            L = math.hypot(ex - sx, ey - sy) or 1.0
            along_unit = ((ex - sx) / L, (ey - sy) / L)
        else:
            along_unit = (-ny, nx)
        return {
            "room": last, "wall": w, "door": None,
            "center": (cx, cy), "out_normal": (nx, ny),
            "along_unit": along_unit,
            "width": nav.get("width", 0.9),
            "goal_xy": (cx + nx * GOAL_THROUGH, cy + ny * GOAL_THROUGH),
        }

    room_bounds = [B._bounds(r) for r in placed_rooms]
    best = None
    best_score = None
    for d in last.get("doors", []):
        w = B._find_wall(last, d["wall_id"])
        if w is None:
            continue
        cx, cy, _ = B._door_center_world(w, d)
        nx, ny = B._wall_outward_normal(w, b_last)
        px, py = cx + nx * probe, cy + ny * probe
        inside_any = any(bb[0] <= px <= bb[2] and bb[1] <= py <= bb[3]
                         for bb in room_bounds)
        clr = min((B._point_bbox_dist(px, py, bb)
                   for bb in room_bounds if bb is not b_last), default=probe)
        score = (0 if inside_any else 1, clr)
        if best_score is None or score > best_score:
            sx, sy = w["start_point"]["x"], w["start_point"]["y"]
            ex, ey = w["end_point"]["x"], w["end_point"]["y"]
            L = math.hypot(ex - sx, ey - sy) or 1.0
            best_score = score
            best = {
                "room": last, "wall": w, "door": d,
                "center": (cx, cy), "out_normal": (nx, ny),
                "along_unit": ((ex - sx) / L, (ey - sy) / L),
                "width": d.get("width", 0.9),
                "goal_xy": (cx + nx * GOAL_THROUGH, cy + ny * GOAL_THROUGH),
            }
    if best is None:
        raise RuntimeError("Last room has no usable door; cannot define an exit.")
    if best_score[0] == 0:
        print("[exit] WARNING: the last room's chosen door does not clearly open "
              "to empty space; using the best available anyway.")
    return best


def find_connecting_door(room_a, room_b, probe=0.6, through=0.9):
    fwd = room_a.get("_nav_forward")
    if fwd is not None:
        cx, cy = fwd["center"]
        nx, ny = fwd["out_normal"]
        return {
            "center": (cx, cy), "out_normal": (nx, ny),
            "width": fwd.get("width", 0.9),
            "subgoal": (cx + nx * through, cy + ny * through),
        }

    b_a = B._bounds(room_a)
    b_b = B._bounds(room_b)
    cbx, cby = (b_b[0] + b_b[2]) / 2.0, (b_b[1] + b_b[3]) / 2.0

    best, best_key = None, None
    for d in room_a.get("doors", []):
        w = B._find_wall(room_a, d["wall_id"])
        if w is None:
            continue
        cx, cy, _ = B._door_center_world(w, d)
        nx, ny = B._wall_outward_normal(w, b_a)
        px, py = cx + nx * probe, cy + ny * probe
        inside_b = (b_b[0] <= px <= b_b[2] and b_b[1] <= py <= b_b[3])
        key = (0 if inside_b else 1, math.hypot(px - cbx, py - cby))
        if best_key is None or key < best_key:
            best_key = key
            best = {
                "center": (cx, cy), "out_normal": (nx, ny),
                "width": d.get("width", 0.9),
                "subgoal": (cx + nx * through, cy + ny * through),
            }
    return best


def build_subgoals(placed_rooms, exit_door):
    subgoals = []
    for k in range(len(placed_rooms) - 1):
        cd = find_connecting_door(placed_rooms[k], placed_rooms[k + 1])
        if cd is None:
            print(f"[subgoal] WARNING: no connecting door found from room {k + 1} "
                  f"to room {k + 2}; the chain may be broken here.")
            continue
        subgoals.append({"xy": cd["subgoal"], "center": cd["center"],
                         "out_normal": cd["out_normal"],
                         "room_idx": k, "kind": "doorway",
                         "desc": f"door from room {k + 1} into room {k + 2}"})
    subgoals.append({"xy": exit_door["goal_xy"], "center": exit_door["center"],
                     "out_normal": exit_door["out_normal"],
                     "room_idx": len(placed_rooms) - 1, "kind": "exit",
                     "desc": "exit door of the last room"})
    return subgoals


class OccupancyGrid:

    def __init__(self, placed_rooms, carve_specs, exit_door,
                 robot_radius=ROBOT_RADIUS, res=GRID_RES, pad=GRID_PAD):
        self.res = res
        self.rr = robot_radius

        pts = []
        for r in placed_rooms:
            pts.extend(_room_hull(r))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.minx, self.miny = min(xs) - pad, min(ys) - pad
        maxx, maxy = max(xs) + pad, max(ys) + pad
        self.nx = int(math.ceil((maxx - self.minx) / res))
        self.ny = int(math.ceil((maxy - self.miny) / res))
        self.occ = np.ones((self.ny, self.nx), dtype=bool)

        for r in placed_rooms:
            self._free_hull(_room_hull(r))
        for r in placed_rooms:
            for w in r.get("walls", []):
                self._occupy_segment(
                    (w["start_point"]["x"], w["start_point"]["y"]),
                    (w["end_point"]["x"], w["end_point"]["y"]),
                    0.5 * w.get("thickness", 0.1) + robot_radius)
        for r in placed_rooms:
            for o in _floor_objects(r):
                self._occupy_disc((o["position"]["x"], o["position"]["y"]),
                                  _obj_radius(o) + robot_radius)
        for s in carve_specs:
            self._free_doorway(s, robot_radius)
        self._free_pocket(exit_door, robot_radius)

    def w2c(self, x, y):
        return (int((x - self.minx) / self.res), int((y - self.miny) / self.res))

    def c2w(self, c, r):
        return (self.minx + (c + 0.5) * self.res,
                self.miny + (r + 0.5) * self.res)

    def _in(self, c, r):
        return 0 <= c < self.nx and 0 <= r < self.ny

    def is_free(self, cell):
        c, r = cell
        return self._in(c, r) and not self.occ[r, c]

    def _cells_in_bbox(self, minx, miny, maxx, maxy):
        c0, r0 = self.w2c(minx, miny)
        c1, r1 = self.w2c(maxx, maxy)
        c0 = max(0, c0 - 1); r0 = max(0, r0 - 1)
        c1 = min(self.nx - 1, c1 + 1); r1 = min(self.ny - 1, r1 + 1)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                yield c, r

    def _free_hull(self, hull):
        if len(hull) < 3:
            return
        xs = [p[0] for p in hull]; ys = [p[1] for p in hull]
        for c, r in self._cells_in_bbox(min(xs), min(ys), max(xs), max(ys)):
            x, y = self.c2w(c, r)
            if _point_in_hull(hull, x, y):
                self.occ[r, c] = False

    def _occupy_disc(self, center, R):
        cx, cy = center
        for c, r in self._cells_in_bbox(cx - R, cy - R, cx + R, cy + R):
            x, y = self.c2w(c, r)
            if math.hypot(x - cx, y - cy) <= R:
                self.occ[r, c] = True

    def _occupy_segment(self, a, b, R):
        (ax, ay), (bx, by) = a, b
        for c, r in self._cells_in_bbox(min(ax, bx) - R, min(ay, by) - R,
                                        max(ax, bx) + R, max(ay, by) + R):
            x, y = self.c2w(c, r)
            if _seg_dist(x, y, ax, ay, bx, by) <= R:
                self.occ[r, c] = True

    def _free_doorway(self, spec, robot_radius):
        (sx, sy), (ex, ey) = spec["S"], spec["E"]
        L = math.hypot(ex - sx, ey - sy) or 1.0
        ux, uy = (ex - sx) / L, (ey - sy) / L
        nx, ny = -uy, ux
        cx, cy = sx + ux * spec["along"], sy + uy * spec["along"]
        half_along = max(self.res, spec["width"] / 2.0 - 0.02)
        half_perp = 0.5 * spec.get("thickness", 0.1) + robot_radius + 0.15
        rad = half_along + half_perp + self.res
        for c, r in self._cells_in_bbox(cx - rad, cy - rad, cx + rad, cy + rad):
            x, y = self.c2w(c, r)
            pu = (x - cx) * ux + (y - cy) * uy
            pn = (x - cx) * nx + (y - cy) * ny
            if abs(pu) <= half_along and abs(pn) <= half_perp:
                self.occ[r, c] = False

    def _free_pocket(self, exit_door, robot_radius):
        cx, cy = exit_door["center"]
        nx, ny = exit_door["out_normal"]
        ux, uy = exit_door["along_unit"]
        half_along = max(self.res, exit_door["width"] / 2.0 - 0.02)
        depth = DOOR_POCKET_DEPTH
        rad = half_along + depth + self.res
        for c, r in self._cells_in_bbox(cx - rad, cy - rad, cx + rad, cy + rad):
            x, y = self.c2w(c, r)
            pu = (x - cx) * ux + (y - cy) * uy
            pn = (x - cx) * nx + (y - cy) * ny
            if abs(pu) <= half_along and -0.05 <= pn <= depth:
                self.occ[r, c] = False

    def _trav(self, cell, allowed_mask=None):
        c, r = cell
        if not (self._in(c, r) and not self.occ[r, c]):
            return False
        return allowed_mask is None or bool(allowed_mask[r, c])

    def nearest_free(self, cell, max_ring=25, allowed_mask=None):
        if self._trav(cell, allowed_mask):
            return cell
        c0, r0 = cell
        for ring in range(1, max_ring + 1):
            for dr in range(-ring, ring + 1):
                for dc in range(-ring, ring + 1):
                    if max(abs(dr), abs(dc)) != ring:
                        continue
                    if self._trav((c0 + dc, r0 + dr), allowed_mask):
                        return (c0 + dc, r0 + dr)
        return None

    def region_mask(self, hull, include_points=(), expand=0.4, pt_radius=0.9):
        mask = np.zeros((self.ny, self.nx), dtype=bool)
        if hull and len(hull) >= 3:
            xs = [p[0] for p in hull]
            ys = [p[1] for p in hull]
            for c, r in self._cells_in_bbox(min(xs) - expand, min(ys) - expand,
                                            max(xs) + expand, max(ys) + expand):
                x, y = self.c2w(c, r)
                if _point_in_hull(hull, x, y):
                    mask[r, c] = True
                else:
                    dmin = min(_seg_dist(x, y, hull[i][0], hull[i][1],
                                         hull[(i + 1) % len(hull)][0],
                                         hull[(i + 1) % len(hull)][1])
                               for i in range(len(hull)))
                    if dmin <= expand:
                        mask[r, c] = True
        for (px, py) in include_points:
            for c, r in self._cells_in_bbox(px - pt_radius, py - pt_radius,
                                            px + pt_radius, py + pt_radius):
                x, y = self.c2w(c, r)
                if math.hypot(x - px, y - py) <= pt_radius:
                    mask[r, c] = True
        return mask

    def _los(self, a, b, allowed_mask=None):
        (c0, r0), (c1, r1) = a, b
        dc, dr = abs(c1 - c0), abs(r1 - r0)
        sc = 1 if c0 < c1 else -1
        sr = 1 if r0 < r1 else -1
        err = dc - dr
        c, r = c0, r0
        while True:
            if not self._trav((c, r), allowed_mask):
                return False
            if c == c1 and r == r1:
                return True
            e2 = 2 * err
            if e2 > -dr:
                err -= dr; c += sc
            if e2 < dc:
                err += dc; r += sr

    def astar(self, start_xy, goal_xy, allowed_mask=None):
        start = self.nearest_free(self.w2c(*start_xy), allowed_mask=allowed_mask)
        goal = self.nearest_free(self.w2c(*goal_xy), allowed_mask=allowed_mask)
        if start is None or goal is None:
            return None

        def h(c, r):
            dc, dr = abs(c - goal[0]), abs(r - goal[1])
            return (dc + dr) + (math.sqrt(2) - 2) * min(dc, dr)

        nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]

        open_h = [(h(*start), 0.0, start)]
        g = {start: 0.0}
        came = {}
        closed = set()
        while open_h:
            _, gc, cur = heapq.heappop(open_h)
            if cur in closed:
                continue
            if cur == goal:
                break
            closed.add(cur)
            cc, cr = cur
            for dc, dr, cost in nbrs:
                nc, nr = cc + dc, cr + dr
                if not self._trav((nc, nr), allowed_mask):
                    continue
                if dc != 0 and dr != 0:
                    if not self._trav((cc + dc, cr), allowed_mask) or \
                       not self._trav((cc, cr + dr), allowed_mask):
                        continue
                ng = gc + cost
                if ng < g.get((nc, nr), float("inf")):
                    g[(nc, nr)] = ng
                    came[(nc, nr)] = cur
                    heapq.heappush(open_h, (ng + h(nc, nr), ng, (nc, nr)))
        if goal not in came and goal != start:
            return None

        path = [goal]
        while path[-1] != start:
            path.append(came[path[-1]])
        path.reverse()

        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._los(path[i], path[j], allowed_mask):
                j -= 1
            smoothed.append(path[j])
            i = j
        world = [self.c2w(*cell) for cell in smoothed]
        world[-1] = goal_xy
        return world

    def save_debug(self, path_world, robot_xy, goal_xy, idx):
        if not SAVE_DEBUG_GRID:
            return
        try:
            from PIL import Image
        except Exception:
            return
        os.makedirs(DEBUG_DIR, exist_ok=True)
        img = np.where(self.occ, 40, 220).astype(np.uint8)
        img = np.stack([img, img, img], axis=-1)
        if path_world:
            for x, y in path_world:
                c, r = self.w2c(x, y)
                if self._in(c, r):
                    img[r, c] = (0, 120, 255)
        for (x, y), col in ((robot_xy, (0, 200, 0)), (goal_xy, (220, 0, 0))):
            c, r = self.w2c(x, y)
            if self._in(c, r):
                img[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = col
        Image.fromarray(img[::-1]).save(
            os.path.join(DEBUG_DIR, f"grid_{idx:04d}.png"))


class PathFollower:

    def __init__(self, path):
        self.path = path
        self.idx = 1 if len(path) > 1 else 0

    def command(self, x, y, yaw):
        gx, gy = self.path[-1]
        if math.hypot(gx - x, gy - y) <= GOAL_TOL and self.idx >= len(self.path) - 1:
            return 0.0, 0.0, 0.0, True

        tx, ty = self.path[self.idx]
        if (math.hypot(tx - x, ty - y) <= WAYPOINT_TOL
                and self.idx < len(self.path) - 1):
            self.idx += 1
            tx, ty = self.path[self.idx]

        yaw_err = _wrap(math.atan2(ty - y, tx - x) - yaw)
        yaw_rate = _clamp(K_YAW * yaw_err, -MAX_ANGULAR, MAX_ANGULAR)
        dist = math.hypot(gx - x, gy - y)
        if abs(yaw_err) > ALIGN_THRESH:
            vx = 0.0
        else:
            vx = _clamp(min(CRUISE_SPEED, K_VEL * dist), 0.0, MAX_LINEAR)
        if dist <= DOOR_APPROACH + 0.6:
            vx = min(vx, DOOR_SPEED)
        return vx, 0.0, yaw_rate, False


def door_cross_square(x, y, yaw, cen, nrm, goal_xy, phase):
    ux, uy = nrm
    px, py = -uy, ux
    dxc, dyc = x - cen[0], y - cen[1]
    s = dxc * ux + dyc * uy
    e = dxc * px + dyc * py

    s_goal = (goal_xy[0] - cen[0]) * ux + (goal_xy[1] - cen[1]) * uy
    reach = max(CROSS_REACH_MIN, s_goal - 0.10)
    if s >= reach:
        return 0.0, 0.0, 0.0, True, phase

    def face(target_yaw, walk_speed):
        yaw_err = _wrap(target_yaw - yaw)
        yaw_rate = _clamp(K_YAW * yaw_err, -MAX_ANGULAR, MAX_ANGULAR)
        vx = 0.0 if abs(yaw_err) > ALIGN_THRESH else walk_speed
        return vx, yaw_rate, yaw_err

    axis_yaw = math.atan2(uy, ux)

    if phase == "CENTER":
        if abs(e) <= CROSS_CENTER_TOL:
            return 0.0, 0.0, 0.0, False, "ALIGN"
        side_dir = -1.0 if e > 0.0 else 1.0
        target_yaw = math.atan2(side_dir * py, side_dir * px)
        speed = min(DOOR_SPEED, K_VEL * abs(e))
        vx, yaw_rate, _ = face(target_yaw, speed)
        return vx, 0.0, yaw_rate, False, "CENTER"

    if phase == "ALIGN":
        yaw_err = _wrap(axis_yaw - yaw)
        if abs(yaw_err) <= CROSS_YAW_TOL:
            return 0.0, 0.0, 0.0, False, "THROUGH"
        yaw_rate = _clamp(K_YAW * yaw_err, -MAX_ANGULAR, MAX_ANGULAR)
        return 0.0, 0.0, yaw_rate, False, "ALIGN"

    if abs(e) > CROSS_RECENTER:
        return 0.0, 0.0, 0.0, False, "CENTER"
    vx, yaw_rate, _ = face(axis_yaw, DOOR_SPEED)
    return vx, 0.0, yaw_rate, False, "THROUGH"


def find_open_spot(room, exclude_ids, keep_clear_seg, obj_radius,
                   current_xy=None, min_move=0.30,
                   grid_step=0.20, margin=0.2):
    hull = _room_hull(room)
    minx, miny, maxx, maxy = B._bounds(room)
    (ax, ay), (bx, by) = keep_clear_seg
    cx = cy = None
    if current_xy is not None:
        cx, cy = float(current_xy[0]), float(current_xy[1])

    obstacles = []
    for o in _floor_objects(room):
        if (o.get("id") in exclude_ids) or (B._object_id(o) in exclude_ids):
            continue
        obstacles.append((o["position"]["x"], o["position"]["y"], _obj_radius(o)))

    def _search(clear_req, corridor_half, step):
        best, best_clr = None, -1.0
        xs = np.arange(minx + clear_req, maxx - clear_req + 1e-9, step)
        ys = np.arange(miny + clear_req, maxy - clear_req + 1e-9, step)
        for x in xs:
            for y in ys:
                if not _point_in_hull(hull, x, y):
                    continue
                if cx is not None and math.hypot(x - cx, y - cy) < min_move:
                    continue
                clr = min(_seg_dist(x, y, hull[i][0], hull[i][1],
                                    hull[(i + 1) % len(hull)][0],
                                    hull[(i + 1) % len(hull)][1])
                          for i in range(len(hull)))
                for (ox, oy, orad) in obstacles:
                    clr = min(clr, math.hypot(x - ox, y - oy) - orad)
                if clr < clear_req:
                    continue
                if _seg_dist(x, y, ax, ay, bx, by) < corridor_half + obj_radius:
                    continue
                if clr > best_clr:
                    best_clr, best = clr, (float(x), float(y))
        return best

    passes = [
        (obj_radius + margin, CORRIDOR_HALF,        grid_step),
        (obj_radius + margin, CORRIDOR_HALF * 0.5,  grid_step),
        (obj_radius + 0.05,   CORRIDOR_HALF * 0.5,  grid_step),
        (obj_radius + 0.02,   CORRIDOR_HALF * 0.35, grid_step * 0.75),
    ]
    for i, (clear_req, corr, step) in enumerate(passes):
        spot = _search(clear_req, corr, step)
        if spot is not None:
            if i > 0:
                print(f"[clear] placed via relaxed search (pass {i}).")
            return spot
    return None


_INFRA_KEYS = ("/h1", "doorwaywalls", "invisibleground", "groundplane",
               "domelight", "distantlight", "/marker", "pov_cam", "seg_cam",
               "hand_cam", "camera", "physicsscene", "/render", "/omni")

_DIAG_DUMPED = False


def _iter_object_candidates(stage):
    from pxr import Usd, UsdGeom
    root = stage.GetPrimAtPath("/World")
    out = []
    if not root.IsValid():
        return out
    rng = Usd.PrimRange(root)
    it = iter(rng)
    for prim in it:
        path = prim.GetPath().pathString
        if any(k in path.lower() for k in _INFRA_KEYS):
            it.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Xformable):
            continue
        try:
            m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default())
            t = m.ExtractTranslation()
        except Exception:
            continue
        out.append((prim, float(t[0]), float(t[1]), path.count("/")))
    return out


def _find_object_prim(stage, oid, near_xy=None, tol=0.6):
    from pxr import Usd, UsdGeom
    global _DIAG_DUMPED
    root = stage.GetPrimAtPath("/World")
    if not root.IsValid():
        return None
    oid = str(oid) if oid is not None else None
    if not oid:
        return None

    prim = stage.GetPrimAtPath(f"/World/{oid}")
    if prim and prim.IsValid():
        return prim

    best, best_depth = None, 10 ** 9
    for p in Usd.PrimRange(root):
        if p.GetName() == oid and p.IsA(UsdGeom.Xformable):
            d = p.GetPath().pathString.count("/")
            if d < best_depth:
                best_depth, best = d, p
    if best is not None:
        return best

    best, best_depth = None, 10 ** 9
    for p in Usd.PrimRange(root):
        pth = p.GetPath().pathString
        if oid in p.GetName() and p.IsA(UsdGeom.Xformable):
            d = pth.count("/")
            if d < best_depth:
                best_depth, best = d, p
    if best is not None:
        print(f"[relocate] WARNING: '{oid}' matched only by substring -> "
              f"{best.GetPath()} (this should be a unique id, not a source_id).")
        return best

    if not _DIAG_DUMPED:
        _DIAG_DUMPED = True
        print(f"[relocate] DIAGNOSTIC: no prim for id '{oid}'. Expected it at "
              f"'/World/{oid}'. First few object-like prims on the stage:")
        shown = 0
        for p in Usd.PrimRange(root):
            nm = p.GetName()
            if nm.startswith("room_") and p.IsA(UsdGeom.Mesh):
                print(f"    {p.GetPath()}")
                shown += 1
                if shown >= 10:
                    break
    print(f"[relocate] WARNING: could not resolve object '{oid}' to a prim.")
    return None


def _prim_authored_xy(prim):
    from pxr import Usd, UsdGeom
    try:
        api = UsdGeom.XformCommonAPI(prim)
        ok, translation, _rot, _scale, _pivot, _order = api.GetXformVectors(
            Usd.TimeCode.Default())
        if ok:
            return float(translation[0]), float(translation[1])
    except Exception:
        pass
    try:
        tx = ty = 0.0
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                v = op.Get()
                if v is not None:
                    tx += float(v[0]); ty += float(v[1])
        return tx, ty
    except Exception:
        return None


def _make_body_kinematic(prim):
    from pxr import UsdPhysics
    try:
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return True
        rb = UsdPhysics.RigidBodyAPI(prim)
        rb.CreateKinematicEnabledAttr().Set(True)
        try:
            rb.CreateVelocityAttr().Set((0.0, 0.0, 0.0))
            rb.CreateAngularVelocityAttr().Set((0.0, 0.0, 0.0))
        except Exception:
            pass
        return True
    except Exception as e:
        print(f"[relocate] WARNING: could not set kinematic on "
              f"'{prim.GetPath()}' ({e}).")
        return False


def move_object_on_stage(stage, oid, new_xy, near_xy=None, dz=0.0):
    from pxr import Usd, UsdGeom, Gf
    prim = _find_object_prim(stage, oid, near_xy=near_xy)
    if prim is None:
        print(f"[relocate] WARNING: could not resolve object '{oid}' to a prim.")
        return False

    if near_xy is None:
        print(f"[relocate] WARNING: no current position for '{oid}'; cannot "
              f"compute a move delta safely. Skipping.")
        return False
    dx = float(new_xy[0]) - float(near_xy[0])
    dy = float(new_xy[1]) - float(near_xy[1])
    dz = float(dz)

    _make_body_kinematic(prim)

    before = _prim_authored_xy(prim)

    authored = False
    try:
        api = UsdGeom.XformCommonAPI(prim)
        ok, translation, _rot, _scale, _pivot, _order = api.GetXformVectors(
            Usd.TimeCode.Default())
        cur = Gf.Vec3d(translation[0], translation[1], translation[2]) if ok \
            else Gf.Vec3d(0.0, 0.0, 0.0)
        authored = bool(api.SetTranslate(
            Gf.Vec3d(cur[0] + dx, cur[1] + dy, cur[2] + dz)))
    except Exception:
        authored = False

    if not authored:
        try:
            xf = UsdGeom.Xformable(prim)
            translate_op = None
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    translate_op = op
                    break
            if translate_op is not None:
                cur = translate_op.Get()
                cur = Gf.Vec3d(0, 0, 0) if cur is None else Gf.Vec3d(cur)
                translate_op.Set(Gf.Vec3d(cur[0] + dx, cur[1] + dy, cur[2] + dz))
            else:
                xf.AddTranslateOp(opSuffix="navclear").Set(
                    Gf.Vec3d(dx, dy, dz))
            authored = True
        except Exception as e:
            print(f"[relocate] WARNING: could not author translate for "
                  f"'{oid}' ({e}).")
            return False

    after = _prim_authored_xy(prim)
    if before is not None and after is not None and \
            (abs(after[0] - before[0]) > 1e-6 or abs(after[1] - before[1]) > 1e-6):
        zmsg = f", dz={dz:+.3f}" if abs(dz) > 1e-9 else ""
        print(f"[relocate] moved '{oid}' by ({dx:+.2f}, {dy:+.2f}) m{zmsg} "
              f"(authored xy {before} -> {after}).")
    else:
        print(f"[relocate] authored move on '{oid}' by ({dx:+.2f}, {dy:+.2f}) m.")
    return True


def _obj_uid(o):
    return o.get("id") or B._object_id(o)


def _is_floor_object(o):
    return o.get("place_id") == "floor"


def _root_support(room, obj):
    by_id = {_obj_uid(o): o for o in room.get("objects", [])}
    seen = set()
    cur = obj
    while cur is not None:
        pid = cur.get("place_id")
        if pid == "floor":
            return cur
        if pid in ("wall", "ceiling", None, ""):
            return None
        uid = _obj_uid(cur)
        if uid in seen:
            return None
        seen.add(uid)
        cur = by_id.get(pid)
    return None


def _resolve_group_prims(stage, objs):
    prims = {}
    for o in objs:
        uid = _obj_uid(o)
        prim = _find_object_prim(stage, uid)
        if prim is None:
            print(f"[relocate] ABORT: could not resolve '{uid}' (part of a "
                  f"support group); leaving the whole group untouched so "
                  f"nothing is left floating.")
            return None
        prims[uid] = prim
    return prims


def _supported_descendants(room, parent_obj):
    children = {}
    for o in room.get("objects", []):
        pid = o.get("place_id")
        if pid and pid not in ("floor", "wall"):
            children.setdefault(pid, []).append(o)

    out, seen = [], set()
    stack = [_obj_uid(parent_obj)]
    while stack:
        pid = stack.pop()
        for child in children.get(pid, []):
            cuid = _obj_uid(child)
            if cuid in seen:
                continue
            seen.add(cuid)
            out.append(child)
            stack.append(cuid)
    return out


def relocate_object(stage, room, obj, new_xy):
    root = _root_support(room, obj)
    if root is None:
        print(f"[relocate] '{_obj_uid(obj)}' is wall/ceiling-mounted (or its "
              f"support chain is broken); refusing to place it on the ground.")
        return False
    if _obj_uid(root) != _obj_uid(obj):
        print(f"[relocate] '{_obj_uid(obj)}' rests on another object; relocating "
              f"its floor-standing support '{_obj_uid(root)}' instead.")

    oid = _obj_uid(root)
    old_xy = (root["position"]["x"], root["position"]["y"])
    dx = float(new_xy[0]) - float(old_xy[0])
    dy = float(new_xy[1]) - float(old_xy[1])

    root_z = float(root["position"].get("z", 0.0))
    dz = -root_z
    if abs(dz) > 1e-6:
        print(f"[relocate] snapping '{oid}' to the ground (z {root_z:+.3f} -> 0).")

    deps = _supported_descendants(room, root)
    if _resolve_group_prims(stage, [root] + deps) is None:
        return False

    if not move_object_on_stage(stage, oid, new_xy, near_xy=old_xy, dz=dz):
        return False
    root["position"]["x"], root["position"]["y"] = new_xy
    root["position"]["z"] = root_z + dz

    carried = 0
    for child in deps:
        c_old = (child["position"]["x"], child["position"]["y"])
        c_new = (c_old[0] + dx, c_old[1] + dy)
        if move_object_on_stage(stage, _obj_uid(child), c_new,
                                near_xy=c_old, dz=dz):
            child["position"]["x"], child["position"]["y"] = c_new
            child["position"]["z"] = float(child["position"].get("z", 0.0)) + dz
            carried += 1
        else:
            print(f"[relocate] ERROR: rider '{_obj_uid(child)}' failed to move "
                  f"with '{oid}' -- it may now be floating.")
    if deps:
        print(f"[relocate] carried {carried}/{len(deps)} supported "
              f"object(s) along with '{oid}'.")
    return True


def remove_object_with_supported(stage, room, obj):
    root = _root_support(room, obj)
    if root is None:
        root = obj

    targets = [root] + _supported_descendants(room, root)
    prims = _resolve_group_prims(stage, targets)
    if prims is None:
        return 0

    target_uids = {_obj_uid(t) for t in targets}
    removed = 0
    for t in targets:
        stage.RemovePrim(prims[_obj_uid(t)].GetPath())
        removed += 1
    room["objects"] = [o for o in room.get("objects", [])
                       if _obj_uid(o) not in target_uids]
    return removed


def _rgba_to_png_b64(rgba):
    rgb = np.asarray(rgba)[:, :, :3].astype(np.uint8)
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _room_payload(room, robot_pose, door_center, door_desc):
    objs = []
    for o in _floor_objects(room):
        dims = o.get("dimensions", {}) or {}
        objs.append({
            "id": o.get("id") or B._object_id(o),
            "name": o.get("type") or B._object_name(o),
            "position": {"x": round(o["position"]["x"], 3),
                         "y": round(o["position"]["y"], 3)},
            "footprint": {"width": dims.get("width"), "length": dims.get("length")},
        })
    return {
        "room_id": room.get("id"),
        "robot": {"x": round(robot_pose[0], 3), "y": round(robot_pose[1], 3),
                  "yaw_deg": round(robot_pose[2], 1)},
        "target_door": {"description": door_desc,
                        "x": round(door_center[0], 3),
                        "y": round(door_center[1], 3)},
        "floor_objects": objs,
    }


_litellm = None


def _get_litellm():
    global _litellm
    if _litellm is None:
        import litellm
        try:
            litellm.set_verbose = False
        except Exception:
            pass
        _litellm = litellm
    return _litellm


def call_vlm(rgba, room, robot_pose, door_center, door_desc):
    payload = _room_payload(room, robot_pose, door_center, door_desc)
    system = (
        "You are a robot navigation planner. You receive a first-person camera "
        "image from a humanoid robot and a JSON description of the room it is in, "
        "including floor object positions and the door it must reach to leave the "
        "room (target_door). Identify which floor object(s) physically block a "
        "straight, walkable path from the robot to that door and must be moved "
        "aside. Respond with ONLY a JSON object, no prose, no markdown fences, of "
        'the form: {"blocking_objects": [{"id": "<id>", "reason": "..."}]}. '
        'Use the EXACT "id" string from the JSON for each object (these are '
        "unique per object). List objects nearest the robot first. If nothing "
        "truly blocks the path, return an empty list."
    )
    user_text = (
        "Room JSON:\n" + json.dumps(payload) +
        "\n\nThe attached image is the robot's forward-facing POV. Which floor "
        "object(s) must be relocated to open a walkable path to the target door "
        "so the robot can leave this room?"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + _rgba_to_png_b64(rgba)}},
        ]},
    ]
    try:
        litellm = _get_litellm()
        kwargs = dict(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=512,
            timeout=LLM_TIMEOUT,
            messages=messages,
        )
        if LLM_API_KEY:
            kwargs["api_key"] = LLM_API_KEY
        if LLM_API_BASE:
            kwargs["api_base"] = LLM_API_BASE
        resp = litellm.completion(**kwargs)
        content = resp["choices"][0]["message"]["content"]
        content = content.strip().removeprefix("```json").removeprefix("```")
        content = content.removesuffix("```").strip()
        parsed = json.loads(content)
        ids = []
        for e in parsed.get("blocking_objects", []):
            ids.append(e.get("id") if e.get("id") is not None
                       else e.get("source_id"))
        ids = list(dict.fromkeys(i for i in ids if i is not None))
        print(f"[vlm] blocking objects: {ids}")
        return ids
    except Exception as e:
        msg = str(e).splitlines()[0][:200]
        print(f"[vlm] call failed ({type(e).__name__}: {msg}); "
              f"using geometric fallback.")
        return None


def blocking_from_geometry(room, robot_xy, goal_xy, max_pick=2):
    (ax, ay), (bx, by) = robot_xy, goal_xy
    hits = []
    for o in _floor_objects(room):
        ox, oy = o["position"]["x"], o["position"]["y"]
        d = _seg_dist(ox, oy, ax, ay, bx, by)
        if d <= _obj_radius(o) + ROBOT_RADIUS:
            hits.append((math.hypot(ox - ax, oy - ay),
                         o.get("id") or B._object_id(o)))
    hits.sort()
    return [i for _, i in hits[:max_pick]]


def _obj_by_id(room, oid, near_seg=None):
    for o in room.get("objects", []):
        if o.get("id") == oid or B._object_id(o) == oid:
            if _is_floor_object(o):
                return o
            root = _root_support(room, o)
            if root is not None:
                print(f"[clear] '{oid}' rests on another object; treating its "
                      f"floor-standing support '{_obj_uid(root)}' as the blocker.")
                return root
            return None
    shared = [o for o in _floor_objects(room) if o.get("source_id") == oid]
    if not shared:
        return None
    if near_seg is None or len(shared) == 1:
        return shared[0]
    (ax, ay), (bx, by) = near_seg
    return min(shared, key=lambda o: _seg_dist(
        o["position"]["x"], o["position"]["y"], ax, ay, bx, by))


def remove_ceiling(stage):
    from pxr import Usd
    root = stage.GetPrimAtPath("/World")
    if not root.IsValid():
        return 0
    to_remove = [prim.GetPath() for prim in Usd.PrimRange(root)
                 if "ceiling" in prim.GetName().lower()
                 or "ceiling" in prim.GetPath().pathString.lower()]
    for path in sorted(to_remove, key=lambda p: p.pathString.count("/"),
                       reverse=True):
        stage.RemovePrim(path)
    print(f"[scene] removed {len(to_remove)} ceiling prim(s)")
    return len(to_remove)


def build_scene(room_paths):
    start_simulation_app()
    sim_app = isaacsim_utils.simulation_app

    combined_path, carve_specs, spawn_xyz, placed_rooms = B.build_combined_layout(
        room_paths, room1_door_index=getattr(B, "CONNECT_ROOM1_DOOR_INDEX", 0))
    print(f"[scene] combined layout -> {combined_path}")
    get_layout_scene_loaded(combined_path)

    import omni.usd
    stage = omni.usd.get_context().get_stage()
    B.remove_doors(stage)
    B.open_connecting_doorway(stage, carve_specs)
    remove_ceiling(stage)
    B.add_dome_light(stage)
    B.add_invisible_ground_plane(stage, z_height=0.0)

    from isaacsim.core.api import World
    from isaacsim.robot.policy.examples.robots import H1FlatTerrainPolicy
    from isaacsim.storage.native import get_assets_root_path

    world = World(stage_units_in_meters=1.0,
                  physics_dt=PHYSICS_DT, rendering_dt=RENDERING_DT)

    assets_root = get_assets_root_path()
    if assets_root is None:
        raise RuntimeError("Could not locate Isaac Sim assets.")
    h1_usd = assets_root + "/Isaac/Robots/Unitree/H1/h1.usd"
    print(f"[robot] loading H1 USD: {h1_usd}")
    h1 = H1FlatTerrainPolicy(prim_path="/World/H1", name="H1",
                             usd_path=h1_usd, position=np.array(spawn_xyz))
    B.attach_marker(stage, "/World/H1")

    pelvis = B.find_link(stage, "/World/H1", CAMERA_LINK) or "/World/H1"
    cam_path = B.attach_camera_to_link(stage, pelvis)
    from isaacsim.sensors.camera import Camera
    cam = Camera(prim_path=cam_path, resolution=CAMERA_RES)

    if OPEN_POV_VIEWPORT:
        try:
            from omni.kit.viewport.utility import create_viewport_window
            from pxr import Sdf
            create_viewport_window(name="H1 POV", width=CAMERA_RES[0],
                                   height=CAMERA_RES[1], position_x=60,
                                   position_y=60, camera_path=Sdf.Path(cam_path))
            print(f"[camera] POV viewport opened (camera = {cam_path})")
        except Exception as e:
            print(f"[camera] could not open POV viewport ({e}); main viewport "
                  f"still shows the scene.")

    return sim_app, world, stage, h1, cam, carve_specs, placed_rooms


class Commander:
    def __init__(self):
        self.vx = self.vy = self.yaw = 0.0

    def set(self, vx, vy, yaw):
        self.vx, self.vy, self.yaw = float(vx), float(vy), float(yaw)

    def stop(self):
        self.vx = self.vy = self.yaw = 0.0

    @property
    def command(self):
        return np.array([self.vx, self.vy, self.yaw], dtype=np.float32)


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("room_json_paths", type=str, nargs="+",
                        help="Layout JSONs to chain (first = room 1 / spawn; "
                             "the last room's open door is the exit goal).")
    args = parser.parse_args()

    (sim_app, world, stage, h1, cam,
     carve_specs, placed_rooms) = build_scene(args.room_json_paths)

    exit_door = find_exit_door(placed_rooms)
    subgoals = build_subgoals(placed_rooms, exit_door)
    print(f"[nav] {len(subgoals)} subgoal(s): "
          + " -> ".join(sg["desc"] for sg in subgoals))

    grid = OccupancyGrid(placed_rooms, carve_specs, exit_door)

    commander = Commander()
    state = {"first_step": True, "cam_ready": False}

    def on_physics_step(step_size):
        if state["first_step"]:
            h1.initialize()
            try:
                cam.initialize()
                state["cam_ready"] = True
            except Exception as e:
                print(f"[camera] init deferred ({e})")
            state["first_step"] = False
            print("[robot] policy initialized on first physics step")
        else:
            h1.forward(step_size, commander.command)

    world.reset()
    world.add_physics_callback("physics_step", on_physics_step)
    world.play()

    print("\n=== H1 room-by-room navigation to exit door (VLM-assisted clearing) ===")
    print(f"Rooms: {len(placed_rooms)} | VLM: {LLM_MODEL}"
          + (f" @ {LLM_API_BASE}" if LLM_API_BASE else " (LiteLLM provider)"))
    print("Per subgoal: PLAN -> FOLLOW -> (CLEAR via VLM if blocked) -> next\n")

    def robot_pose():
        pos, ori = h1.robot.get_world_pose()
        return (float(pos[0]), float(pos[1]),
                math.radians(B.quat_to_yaw_degrees(ori)))

    def robot_z():
        try:
            pos, _ = h1.robot.get_world_pose()
            return float(pos[2])
        except Exception:
            return FALL_RECOVER_Z

    def recover_fall(xy):
        px, py = xy
        try:
            h1.robot.set_world_pose(
                position=np.array([px, py, FALL_RECOVER_Z], dtype=float),
                orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
        except Exception as e:
            print(f"[fall] set_world_pose failed ({e}); relying on policy.")
        for setter, arg in (("set_linear_velocity", np.zeros(3)),
                            ("set_angular_velocity", np.zeros(3))):
            try:
                getattr(h1.robot, setter)(arg)
            except Exception:
                pass
        for attr in ("default_pos", "default_joint_pos", "_default_joint_pos"):
            dj = getattr(h1, attr, None)
            if dj is not None:
                try:
                    h1.robot.set_joint_positions(np.asarray(dj))
                    break
                except Exception:
                    pass

    mode = "WARMUP"
    follower = None
    clears = 0
    plan_id = 0
    sub_i = 0
    crossing = False
    cross_phase = None
    t_start = time.time()
    t_last_replan = 0.0
    t_follow_start = time.time()
    done_frames = 0
    progress_xy = None
    progress_yaw = None
    t_progress_ref = time.time()
    last_upright_xy = None
    t_fall_ref = None
    fall_recoveries = 0

    def cur_target():
        return subgoals[sub_i]

    try:
        while sim_app.is_running():
            world.step(render=True)
            if SLOWMO_SLEEP > 0.0:
                time.sleep(SLOWMO_SLEEP)
            if not (world.is_playing() and state["cam_ready"]):
                continue

            x, y, yaw = robot_pose()
            now = time.time()
            sg = cur_target()
            goal_xy = sg["xy"]

            if ENABLE_FALL_RECOVERY and mode not in ("WARMUP", "DONE"):
                z = robot_z()
                if z >= FALL_Z:
                    last_upright_xy = (x, y)
                    t_fall_ref = None
                else:
                    if t_fall_ref is None:
                        t_fall_ref = now
                    elif now - t_fall_ref >= FALL_HOLD_S:
                        if fall_recoveries >= MAX_FALL_RECOVERIES:
                            print(f"[fall] exceeded {MAX_FALL_RECOVERIES} "
                                  f"recoveries; stopping.")
                            commander.stop()
                            mode = "DONE"
                            continue
                        fall_recoveries += 1
                        spot = last_upright_xy or (x, y)
                        print(f"[fall] pelvis z={z:.2f} m -> restanding at "
                              f"({spot[0]:.2f}, {spot[1]:.2f}) "
                              f"[recovery {fall_recoveries}/{MAX_FALL_RECOVERIES}]")
                        commander.stop()
                        recover_fall(spot)
                        t_fall_ref = None
                        t_start = now
                        crossing = False
                        cross_phase = None
                        progress_xy = None
                        progress_yaw = None
                        mode = "WARMUP"
                        continue

            if mode == "WARMUP":
                commander.stop()
                if now - t_start >= WARMUP_SECONDS:
                    mode = "PLAN"
                continue

            if mode == "DONE":
                commander.stop()
                done_frames += 1
                if done_frames >= DONE_LINGER_FRAMES:
                    break
                continue

            if mode == "PLAN":
                room_k = placed_rooms[sg["room_idx"]]
                nrm = sg.get("out_normal")
                cen = sg.get("center")
                include = [(x, y), goal_xy]
                staging = None
                if nrm is not None and cen is not None:
                    staging = (cen[0] - nrm[0] * DOOR_APPROACH,
                               cen[1] - nrm[1] * DOOR_APPROACH)
                    include += [cen, staging]
                mask = grid.region_mask(_room_hull(room_k), include_points=include)

                if staging is not None:
                    dist_cen = math.hypot(cen[0] - x, cen[1] - y)
                    if dist_cen <= DOOR_APPROACH + DOOR_LATCH_MARGIN:
                        path = grid.astar((x, y), goal_xy, allowed_mask=mask)
                        if not crossing:
                            cross_phase = "CENTER"
                        crossing = True
                    else:
                        path = grid.astar((x, y), staging, allowed_mask=mask)
                        if path is not None:
                            path = path + [cen, goal_xy]
                        else:
                            path = grid.astar((x, y), goal_xy, allowed_mask=mask)
                        crossing = False
                        cross_phase = None
                else:
                    path = grid.astar((x, y), goal_xy, allowed_mask=mask)
                    crossing = False
                    cross_phase = None
                grid.save_debug(path, (x, y), goal_xy, plan_id)
                plan_id += 1
                if path is None:
                    print(f"[plan] no navigable path to {sg['desc']} within "
                          f"room {sg['room_idx'] + 1} -> CLEAR")
                    mode = "CLEAR"
                else:
                    print(f"[plan] path to {sg['desc']} "
                          f"({len(path)} waypoint(s), crossing={crossing}) "
                          f"-> FOLLOW")
                    follower = PathFollower(path)
                    mode = "FOLLOW"
                    t_last_replan = now
                    t_follow_start = now
                    if progress_xy is None:
                        progress_xy = (x, y)
                        progress_yaw = yaw
                        t_progress_ref = now
                continue

            if mode == "FOLLOW":
                cen = sg.get("center")
                nrm = sg.get("out_normal")
                if cen is not None and \
                        math.hypot(cen[0] - x, cen[1] - y) <= \
                        DOOR_APPROACH + DOOR_LATCH_MARGIN:
                    if not crossing:
                        cross_phase = "CENTER"
                    crossing = True

                if crossing and cen is not None and nrm is not None:
                    vx, vy, yaw_rate, reached, new_phase = door_cross_square(
                        x, y, yaw, cen, nrm, goal_xy, cross_phase or "CENTER")
                    if new_phase != cross_phase:
                        print(f"[cross] {sg['desc']}: {cross_phase} -> {new_phase}")
                        cross_phase = new_phase
                else:
                    vx, vy, yaw_rate, reached = follower.command(x, y, yaw)
                commander.set(vx, vy, yaw_rate)
                if reached:
                    if sg["kind"] == "exit":
                        print("[nav] reached the exit door of the last room. DONE.")
                        commander.stop()
                        mode = "DONE"
                        continue
                    print(f"[nav] passed through {sg['desc']}; entering "
                          f"room {sg['room_idx'] + 2}.")
                    sub_i += 1
                    crossing = False
                    cross_phase = None
                    progress_xy = None
                    progress_yaw = None
                    mode = "PLAN"
                    continue

                if not crossing and now - t_last_replan >= REPLAN_SECONDS:
                    mode = "PLAN"
                    continue

                moved = (progress_xy is None or
                         math.hypot(x - progress_xy[0], y - progress_xy[1])
                         > STUCK_MOVE_EPS)
                turned = (progress_yaw is None or
                          abs(_wrap(yaw - progress_yaw)) > STUCK_TURN_EPS)
                if moved or turned:
                    progress_xy = (x, y)
                    progress_yaw = yaw
                    t_progress_ref = now

                stuck_allowed = (not crossing
                                 and now - t_follow_start >= FOLLOW_GRACE_SECONDS)
                if stuck_allowed and (vx > 0.05 or abs(yaw_rate) > 0.05) and \
                        now - t_progress_ref >= STUCK_SECONDS:
                    print(f"[nav] no progress heading to {sg['desc']} -> CLEAR")
                    crossing = False
                    mode = "CLEAR"
                continue

            if mode == "CLEAR":
                commander.stop()
                crossing = False
                cross_phase = None

                room = placed_rooms[sg["room_idx"]]

                door_center = sg["center"]
                rgba = cam.get_rgba()
                if (rgba is None or rgba.ndim != 3 or rgba.size == 0
                        or int(np.asarray(rgba)[:, :, :3].max()) == 0):
                    continue

                print(f"[clear] path to {sg['desc']} blocked inside room "
                      f"{sg['room_idx'] + 1}; querying VLM (the viewport pauses "
                      f"until the model replies)...")
                ids = call_vlm(rgba, room, (x, y, math.degrees(yaw)),
                               door_center, sg["desc"])
                if not ids:
                    ids = blocking_from_geometry(room, (x, y), door_center)
                if not ids:
                    print("[clear] no blocking object identified; nudging replan.")
                    mode = "PLAN"
                    continue

                moved_any = False
                corridor = ((x, y), door_center)
                for oid in ids:
                    obj = _obj_by_id(room, oid, near_seg=corridor)
                    if obj is None:
                        print(f"[clear] id '{oid}' not found in room; skipping.")
                        continue
                    uid = obj.get("id") or B._object_id(obj)
                    cur_xy = (obj["position"]["x"], obj["position"]["y"])
                    spot = find_open_spot(
                        room, exclude_ids={oid, uid},
                        keep_clear_seg=corridor,
                        obj_radius=_obj_radius(obj),
                        current_xy=cur_xy)
                    if spot is not None and \
                            math.hypot(spot[0] - cur_xy[0],
                                       spot[1] - cur_xy[1]) < 0.20:
                        spot = None
                    if spot is None:
                        if REMOVE_IF_NO_OPEN_SPOT:
                            n_removed = remove_object_with_supported(
                                stage, room, obj)
                            if n_removed > 0:
                                print(f"[clear] no open spot for '{uid}' after "
                                      f"relaxed search; removed it and "
                                      f"{n_removed - 1} supported object(s) "
                                      f"(last resort).")
                                moved_any = True
                            else:
                                print(f"[clear] no open spot and could not resolve "
                                      f"'{uid}' to remove; skipping.")
                        else:
                            print(f"[clear] no open spot to move '{uid}' to; "
                                  f"leaving it in place (removal disabled).")
                        continue
                    if relocate_object(stage, room, obj, spot):
                        print(f"[clear] moved '{uid}' -> "
                              f"({spot[0]:.2f}, {spot[1]:.2f})")
                        moved_any = True

                clears += 1
                if moved_any:
                    grid = OccupancyGrid(placed_rooms, carve_specs, exit_door)
                    progress_xy = None
                    progress_yaw = None
                    mode = "PLAN"
                else:
                    print("[clear] ERROR: could not relocate any blocking object "
                          "(no open spot, or prim resolution failed). Stopping.")
                    mode = "DONE"
                continue

    except KeyboardInterrupt:
        print("\nExiting (Ctrl+C)...")
    finally:
        print(f"[nav] done. VLM clears used: {clears}. Final mode: {mode}.")
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        try:
            sim_app.close()
        except Exception as e:
            print(f"[nav] sim_app.close() raised ({e}); forcing exit.")
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os._exit(0 if mode == "DONE" else 1)


if __name__ == "__main__":
    main()