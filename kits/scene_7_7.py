
import argparse
import copy
import json
import math
import os
import tempfile
import time
import numpy as np
from isaacsim_utils import (
    start_simulation_app,
    get_layout_scene_loaded,
)
import isaacsim_utils

CONNECT_ROOM1_DOOR_INDEX = 0

OVERLAP_ACCEPT_EPS      = 1e-3
OVERLAP_WARN_THRESHOLD  = 0.05

ROBOT_SPAWN_Z       = 1.05
SPAWN_BODY_RADIUS   = 0.30
SPAWN_MIN_CLEARANCE = 0.50
SPAWN_GRID_STEP     = 0.25

MARKER_HEIGHT     = 0.4
MARKER_RADIUS     = 0.06
MARKER_Z_OFFSET   = 1.0
MARKER_COLOR_RGB  = (1.0, 0.1, 0.1)

CAMERA_NAME          = "pov_cam"
CAMERA_LINK          = "pelvis"
CAMERA_LOCAL_XYZ     = (0.2, 0.0, 0.6)
CAMERA_FOCAL_LENGTH  = 18.0
CAMERA_HORIZONTAL_APERTURE = 20.955
CAMERA_RESOLUTION    = (640, 480)
CAMERA_CLIPPING      = (0.05, 1000.0)
CAMERA_ORIENT_WXYZ   = (0.5, 0.5, -0.5, -0.5)
SNAPSHOT_DIR         = "h1_camera_frames"

ENABLE_HAND_CAMERAS  = True
HAND_CAMERAS = [
    {"name": "left_hand_cam",  "link": "left_elbow_link",
     "translate": (0.25, 0.0, 0.0)},
    {"name": "right_hand_cam", "link": "right_elbow_link",
     "translate": (0.25, 0.0, 0.0)},
]

OPEN_POV_VIEWPORT    = True
SHOW_OPENCV_WINDOW   = True
OPENCV_WINDOW_NAME   = "H1 POV (OpenCV)"

RECORD_FRAMES        = True
RECORD_FRAME_SKIP    = 10
RECORD_DIR           = "h1_recording"
FOV_HALF_ANGLE_DEG   = math.degrees(
    math.atan((CAMERA_HORIZONTAL_APERTURE / 2.0) / CAMERA_FOCAL_LENGTH))

ENABLE_SEGMENTATION_CAMERA = True
SEG_CAMERA_NAME            = "seg_cam"
SEG_INSTANCE_ID            = True
SEG_SEMANTIC               = False
APPLY_OBJECT_SEMANTICS     = False
SHOW_SEG_OPENCV_WINDOW     = True
SEG_OPENCV_WINDOW_NAME     = "H1 POV Segmentation"

SPEED_STEP_LINEAR  = 0.25
SPEED_STEP_ANGULAR = 0.5
MAX_LINEAR         = 1.0
MAX_ANGULAR        = 1.0

PHYSICS_DT   = 1 / 200
RENDERING_DT = 8 / 200

POSITION_REPORT_INTERVAL_S = 2.0


def _bounds(room):
    xs, ys = [], []
    for w in room["walls"]:
        xs += [w["start_point"]["x"], w["end_point"]["x"]]
        ys += [w["start_point"]["y"], w["end_point"]["y"]]
    return min(xs), min(ys), max(xs), max(ys)


def _wall_side(wall, b, tol=1e-3):
    minx, miny, maxx, maxy = b
    sx, sy = wall["start_point"]["x"], wall["start_point"]["y"]
    ex, ey = wall["end_point"]["x"], wall["end_point"]["y"]
    if abs(sy - maxy) < tol and abs(ey - maxy) < tol:
        return "north"
    if abs(sy - miny) < tol and abs(ey - miny) < tol:
        return "south"
    if abs(sx - maxx) < tol and abs(ex - maxx) < tol:
        return "east"
    if abs(sx - minx) < tol and abs(ex - minx) < tol:
        return "west"
    return "unknown"


def _find_wall(room, wall_id):
    for w in room["walls"]:
        if w["id"] == wall_id:
            return w
    return None


def _door_center_world(wall, door):
    sx, sy = wall["start_point"]["x"], wall["start_point"]["y"]
    ex, ey = wall["end_point"]["x"], wall["end_point"]["y"]
    L = math.hypot(ex - sx, ey - sy)
    p = door["position_on_wall"]
    return sx + (ex - sx) * p, sy + (ey - sy) * p, L


def _project_along(S, E, P):
    dx, dy = E[0] - S[0], E[1] - S[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    return (P[0] - S[0]) * ux + (P[1] - S[1]) * uy


def _wall_midpoint(wall):
    return ((wall["start_point"]["x"] + wall["end_point"]["x"]) / 2.0,
            (wall["start_point"]["y"] + wall["end_point"]["y"]) / 2.0)


def _wall_outward_normal(wall, b):
    sx, sy = wall["start_point"]["x"], wall["start_point"]["y"]
    ex, ey = wall["end_point"]["x"], wall["end_point"]["y"]
    L = math.hypot(ex - sx, ey - sy)
    ux, uy = (ex - sx) / L, (ey - sy) / L
    nx, ny = -uy, ux
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    mx, my = (sx + ex) / 2.0, (sy + ey) / 2.0
    if (mx - cx) * nx + (my - cy) * ny < 0.0:
        nx, ny = -nx, -ny
    return nx, ny


def _transform_room_rigid(room, theta_deg, tx, ty):
    room = copy.deepcopy(room)
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)

    def tf(px, py):
        return px * c - py * s + tx, px * s + py * c + ty

    pos = room.get("position", {})
    pos["x"], pos["y"] = tf(pos.get("x", 0.0), pos.get("y", 0.0))
    room["position"] = pos
    for w in room.get("walls", []):
        w["start_point"]["x"], w["start_point"]["y"] = tf(
            w["start_point"]["x"], w["start_point"]["y"])
        w["end_point"]["x"], w["end_point"]["y"] = tf(
            w["end_point"]["x"], w["end_point"]["y"])
    for o in room.get("objects", []):
        o["position"]["x"], o["position"]["y"] = tf(
            o["position"]["x"], o["position"]["y"])
        rot = o.get("rotation", {})
        rot["z"] = rot.get("z", 0.0) + theta_deg
        o["rotation"] = rot

    b = _bounds(room)
    pos = room.get("position", {})
    pos["x"], pos["y"] = b[0], b[1]
    room["position"] = pos
    dims = room.get("dimensions", {})
    dims["width"] = b[2] - b[0]
    dims["length"] = b[3] - b[1]
    room["dimensions"] = dims
    return room


def _setup_asset_dir(room_dirs):
    work = tempfile.mkdtemp(prefix="combined_layout_")

    def link_tree(src, dst):
        if not os.path.isdir(src):
            return
        for name in os.listdir(src):
            s = os.path.join(src, name)
            d = os.path.join(dst, name)
            if os.path.isdir(s):
                os.makedirs(d, exist_ok=True)
                link_tree(s, d)
            elif not os.path.exists(d):
                try:
                    os.symlink(os.path.abspath(s), d)
                except OSError:
                    pass

    seen = set()
    for rd in room_dirs:
        ap = os.path.abspath(rd)
        if ap in seen:
            continue
        seen.add(ap)
        link_tree(rd, work)
    return work


def _aabb_overlap(b1, b2):
    ox = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    oy = max(0.0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    return ox * oy


def _room_corners(room):
    pts = []
    for w in room["walls"]:
        pts.append((w["start_point"]["x"], w["start_point"]["y"]))
        pts.append((w["end_point"]["x"], w["end_point"]["y"]))
    pts = sorted(set((round(x, 6), round(y, 6)) for x, y in pts))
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


def _convex_intersection_area(polyA, polyB):
    if len(polyA) < 3 or len(polyB) < 3:
        return 0.0

    def clip(subject, a, b):
        out = []
        n = len(subject)
        ex, ey = b[0] - a[0], b[1] - a[1]
        def side(p):
            return ex * (p[1] - a[1]) - ey * (p[0] - a[0])
        for i in range(n):
            cur = subject[i]
            prv = subject[i - 1]
            sc, sp = side(cur), side(prv)
            if sc >= 0:
                if sp < 0:
                    t = sp / (sp - sc)
                    out.append((prv[0] + t * (cur[0] - prv[0]),
                                prv[1] + t * (cur[1] - prv[1])))
                out.append(cur)
            elif sp >= 0:
                t = sp / (sp - sc)
                out.append((prv[0] + t * (cur[0] - prv[0]),
                            prv[1] + t * (cur[1] - prv[1])))
        return out

    def signed_area(poly):
        s = 0.0
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % len(poly)]
            s += x1 * y2 - x2 * y1
        return 0.5 * s

    B = polyB if signed_area(polyB) > 0 else list(reversed(polyB))
    out = list(polyA)
    for i in range(len(B)):
        if len(out) < 3:
            return 0.0
        out = clip(out, B[i], B[(i + 1) % len(B)])
    return abs(signed_area(out)) if len(out) >= 3 else 0.0


def _room_overlap(roomA, roomB):
    ba, bb = _bounds(roomA), _bounds(roomB)
    if _aabb_overlap(ba, bb) <= 0.0:
        return 0.0
    return _convex_intersection_area(_room_corners(roomA), _room_corners(roomB))


def _wall_spec(wall, along, width):
    return {
        "wall_id":   wall["id"],
        "S":         (wall["start_point"]["x"], wall["start_point"]["y"]),
        "E":         (wall["end_point"]["x"],   wall["end_point"]["y"]),
        "thickness": wall["thickness"],
        "height":    wall["height"],
        "along":     along,
        "width":     width,
    }


def _wall_front_clearance(room, wall, b, door_w, depth=1.2, margin=0.15):
    sx, sy = wall["start_point"]["x"], wall["start_point"]["y"]
    ex, ey = wall["end_point"]["x"],   wall["end_point"]["y"]
    L = math.hypot(ex - sx, ey - sy)
    if L < 1e-9:
        return (10 ** 9, 0.0)
    ux, uy = (ex - sx) / L, (ey - sy) / L
    mx, my = (sx + ex) / 2.0, (sy + ey) / 2.0
    nx, ny = _wall_outward_normal(wall, b)
    inx, iny = -nx, -ny

    count = 0
    nearest = float("inf")
    for o in room.get("objects", []):
        if o.get("place_id") != "floor":
            continue
        ox, oy = o["position"]["x"], o["position"]["y"]
        d0, d1 = ox - mx, oy - my
        along = d0 * ux + d1 * uy
        perp = d0 * inx + d1 * iny
        dims = o.get("dimensions", {}) or {}
        r = 0.5 * max(dims.get("width", 0.0) or 0.0,
                      dims.get("length", 0.0) or 0.0)
        if abs(along) <= door_w / 2.0 + margin + r and -r <= perp <= depth + r:
            count += 1
            nearest = min(nearest, max(perp, 0.0))
    return (count, nearest)


def _rank_walls(room, b, door_w):
    door_wall_ids = {d.get("wall_id") for d in room.get("doors", [])}
    ranked = []
    for w in room["walls"]:
        count, nearest = _wall_front_clearance(room, w, b, door_w)
        is_door_wall = 1 if w["id"] in door_wall_ids else 0
        key = (count, -nearest, is_door_wall)
        ranked.append((w, key))
    ranked.sort(key=lambda item: item[1])
    return ranked


def _rank_doors(room, avoid_wall_id):
    doors = room.get("doors") or []
    preferred = [d for d in doors if d.get("wall_id") != avoid_wall_id]
    rest = [d for d in doors if d.get("wall_id") == avoid_wall_id]
    return preferred + rest


def _clear_doorway_objects(combined, c, u, n, door_w, depth=0.8, margin=0.15):
    cx, cy = c
    ux, uy = u
    nx, ny = n
    removed = 0
    for room in combined["rooms"]:
        kept = []
        for o in room.get("objects", []):
            ox, oy = o["position"]["x"], o["position"]["y"]
            d0, d1 = ox - cx, oy - cy
            along = d0 * ux + d1 * uy
            perp = d0 * nx + d1 * ny
            dims = o.get("dimensions", {}) or {}
            r = 0.5 * max(dims.get("width", 0.0) or 0.0,
                          dims.get("length", 0.0) or 0.0)
            if abs(along) <= door_w / 2.0 + margin + r and abs(perp) <= depth + r:
                removed += 1
                continue
            kept.append(o)
        room["objects"] = kept
    return removed


def find_spawn_xy(room, z, body_radius=SPAWN_BODY_RADIUS,
                  grid_step=SPAWN_GRID_STEP):
    minx, miny, maxx, maxy = _bounds(room)

    obstacles = []
    for o in room.get("objects", []):
        if o.get("place_id") != "floor":
            continue
        dims = o.get("dimensions", {}) or {}
        r = 0.5 * max(dims.get("width", 0.0) or 0.0,
                      dims.get("length", 0.0) or 0.0)
        obstacles.append((o["position"]["x"], o["position"]["y"], r))

    xs = np.arange(minx + body_radius, maxx - body_radius + 1e-9, grid_step)
    ys = np.arange(miny + body_radius, maxy - body_radius + 1e-9, grid_step)
    if xs.size == 0 or ys.size == 0:
        cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
        return (cx, cy, z, 0.0)

    best_gap = -1.0
    best_x, best_y = float(xs[len(xs) // 2]), float(ys[len(ys) // 2])
    for x in xs:
        for y in ys:
            gap = min(x - minx, maxx - x, y - miny, maxy - y)
            for (ox, oy, orad) in obstacles:
                d = math.hypot(x - ox, y - oy) - orad
                if d < gap:
                    gap = d
                    if gap <= best_gap:
                        break
            if gap > best_gap:
                best_gap, best_x, best_y = gap, float(x), float(y)
    return (best_x, best_y, z, best_gap)


def _object_id(o):
    for k in ("id", "source_id", "instance_id", "uid", "asset_id"):
        if o.get(k) is not None:
            return o.get(k)
    return None


def _object_name(o):
    for k in ("name", "category", "label", "class", "object_name",
              "description", "caption"):
        v = o.get(k)
        if v:
            return v
    return o.get("place_id") or "object"


def _room_containing(rooms, x, y, pad=0.05):
    best, best_d = None, None
    for r in rooms:
        minx, miny, maxx, maxy = _bounds(r)
        if minx - pad <= x <= maxx + pad and miny - pad <= y <= maxy + pad:
            return r
        cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
        d = (x - cx) ** 2 + (y - cy) ** 2
        if best_d is None or d < best_d:
            best, best_d = r, d
    return best


def objects_in_fov(room, x, y, yaw_deg, half_angle=FOV_HALF_ANGLE_DEG):
    if room is None:
        return []
    out = []
    for o in room.get("objects", []):
        ox, oy = o["position"]["x"], o["position"]["y"]
        dx, dy = ox - x, oy - y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        rel = math.degrees(math.atan2(dy, dx)) - yaw_deg
        rel = (rel + 180.0) % 360.0 - 180.0
        if abs(rel) <= half_angle:
            out.append({
                "id": _object_id(o),
                "name": _object_name(o),
                "place_id": o.get("place_id"),
                "source_id": o.get("source_id"),
                "angle_deg": round(rel, 1),
                "distance_m": round(dist, 3),
            })
    out.sort(key=lambda e: e["distance_m"])
    return out


def _point_bbox_dist(px, py, b):
    dx = max(b[0] - px, 0.0, px - b[2])
    dy = max(b[1] - py, 0.0, py - b[3])
    return math.hypot(dx, dy)


def _free_door_away_score(cur_t, mating_wall_id, avoid_rooms, probe=1.5):
    doors = cur_t.get("doors") or []
    free = [d for d in doors if d.get("wall_id") != mating_wall_id]
    if not free:
        return float("-inf")

    if avoid_rooms:
        gx = sum((_bounds(r)[0] + _bounds(r)[2]) / 2.0 for r in avoid_rooms) / len(avoid_rooms)
        gy = sum((_bounds(r)[1] + _bounds(r)[3]) / 2.0 for r in avoid_rooms) / len(avoid_rooms)
    else:
        gx = gy = 0.0

    b_cur = _bounds(cur_t)
    best = float("-inf")
    for d in free:
        w = _find_wall(cur_t, d["wall_id"])
        if w is None:
            continue
        cx, cy, _ = _door_center_world(w, d)
        nx, ny = _wall_outward_normal(w, b_cur)
        px, py = cx + nx * probe, cy + ny * probe
        if avoid_rooms:
            clearance = min(_point_bbox_dist(px, py, _bounds(r)) for r in avoid_rooms)
        else:
            clearance = probe
        vx, vy = cx - gx, cy - gy
        vn = math.hypot(vx, vy) or 1.0
        facing = (vx / vn) * nx + (vy / vn) * ny
        best = max(best, clearance + 2.0 * max(0.0, facing))
    return best


def _place_room_against(prev_room, cur_room, prev_facing_wall_id,
                        overlap_check_rooms, room1_door_index=0,
                        is_first_connection=False, steer_free_door_away=False):
    b_prev = _bounds(prev_room)
    pdoors = prev_room.get("doors") or []
    if not pdoors:
        return None

    if is_first_connection:
        first_idx = min(room1_door_index, len(pdoors) - 1)
        ordered_doors = ([pdoors[first_idx]] +
                          [d for i, d in enumerate(pdoors) if i != first_idx])
    else:
        ordered_doors = _rank_doors(prev_room, prev_facing_wall_id)

    b_cur = _bounds(cur_room)

    best_overlap = None
    best_result = None
    clean = []

    for pdoor in ordered_doors:
        pwall = _find_wall(prev_room, pdoor["wall_id"])
        if pwall is None:
            continue
        pcx, pcy, pL = _door_center_world(pwall, pdoor)
        pn = _wall_outward_normal(pwall, b_prev)

        for wm, wm_key in _rank_walls(cur_room, b_cur, pdoor["width"]):
            nm = _wall_outward_normal(wm, b_cur)
            theta = math.atan2(-pn[1], -pn[0]) - math.atan2(nm[1], nm[0])
            theta_deg = math.degrees(theta)

            cur_rot0 = _transform_room_rigid(cur_room, theta_deg, 0.0, 0.0)
            facing0 = _find_wall(cur_rot0, wm["id"])
            if facing0 is None:
                continue
            mx, my = _wall_midpoint(facing0)

            dx, dy = pcx - mx, pcy - my
            cur_t = _transform_room_rigid(cur_room, theta_deg, dx, dy)
            facing = _find_wall(cur_t, wm["id"])
            b_cur_t = _bounds(cur_t)

            overlap = 0.0
            for other in overlap_check_rooms:
                overlap += _room_overlap(cur_t, other)

            result = {
                "pwall": pwall, "pdoor": pdoor,
                "pcx": pcx, "pcy": pcy, "pL": pL, "pn": pn,
                "side_prev": _wall_side(pwall, b_prev),
                "wm": wm, "wm_key": wm_key,
                "theta_deg": theta_deg,
                "cur_t": cur_t, "facing": facing,
                "overlap": overlap,
            }

            if overlap <= OVERLAP_ACCEPT_EPS:
                if not steer_free_door_away:
                    return result
                clean.append(result)

            if best_overlap is None or overlap < best_overlap:
                best_overlap, best_result = overlap, result

    if steer_free_door_away and clean:
        avoid = list(overlap_check_rooms) + [prev_room]
        clean.sort(
            key=lambda r: _free_door_away_score(r["cur_t"], r["wm"]["id"], avoid),
            reverse=True)
        return clean[0]

    return best_result


def _dedupe_carve_specs(specs):
    seen = set()
    deduped = []
    for s in specs:
        wid = s["wall_id"]
        if wid in seen:
            print(f"[scene] WARNING: wall '{wid}' was queued for carving more "
                  f"than once; keeping the first carve spec and skipping the "
                  f"duplicate.")
            continue
        seen.add(wid)
        deduped.append(s)
    return deduped


def build_combined_layout(room_paths, room1_door_index=CONNECT_ROOM1_DOOR_INDEX):
    if len(room_paths) < 1:
        raise RuntimeError("Need at least one room layout path.")

    layouts = [json.load(open(p)) for p in room_paths]
    rooms = [lay["rooms"][0] for lay in layouts]
    dirs = [os.path.dirname(os.path.abspath(p)) for p in room_paths]

    ids = [r.get("id") for r in rooms]
    dupes = {i for i in ids if i is not None and ids.count(i) > 1}
    if dupes:
        print(f"[scene] WARNING: duplicate room id(s) {sorted(dupes)} across the "
              f"inputs; wall/prim lookups may be ambiguous.")

    placed = [copy.deepcopy(rooms[0])]
    facing_ids = [None]
    used_forward = {}
    specs = []
    removed_total = 0

    print(f"[scene] chaining {len(rooms)} room(s); robot spawns in room 1.")

    for k in range(1, len(rooms)):
        prev = placed[k - 1]
        prev_facing = facing_ids[k - 1]
        cur = rooms[k]

        result = _place_room_against(
            prev, cur, prev_facing,
            overlap_check_rooms=placed[:-1],
            room1_door_index=room1_door_index,
            is_first_connection=(k == 1),
            steer_free_door_away=(k == len(rooms) - 1),
        )

        if result is None:
            print(f"[scene] WARNING: room {k} has no door; cannot attach room "
                  f"{k + 1} onward. Stopping the chain here.")
            break

        pwall, pdoor = result["pwall"], result["pdoor"]
        pcx, pcy, pL, pn = result["pcx"], result["pcy"], result["pL"], result["pn"]
        side_prev = result["side_prev"]
        wm, wm_key = result["wm"], result["wm_key"]
        theta_deg = result["theta_deg"]
        cur_t, facing = result["cur_t"], result["facing"]
        overlap = result["overlap"]

        if overlap > OVERLAP_WARN_THRESHOLD:
            print(f"[scene] WARNING: room {k + 1} overlaps an earlier room by "
                  f"~{overlap:.2f} m^2 even after trying every door/wall "
                  f"combination (this room order + these room shapes may be too "
                  f"constrained for a fully clean chain).")

        used_forward[k - 1] = (pdoor["wall_id"], pdoor["position_on_wall"])
        placed.append(cur_t)
        facing_ids.append(wm["id"])

        specs.append(_wall_spec(pwall, pdoor["position_on_wall"] * pL,
                                pdoor["width"]))
        if facing is not None:
            S = (facing["start_point"]["x"], facing["start_point"]["y"])
            E = (facing["end_point"]["x"],   facing["end_point"]["y"])
            specs.append(_wall_spec(facing, _project_along(S, E, (pcx, pcy)),
                                    pdoor["width"]))

        u = ((pwall["end_point"]["x"] - pwall["start_point"]["x"]) / pL,
             (pwall["end_point"]["y"] - pwall["start_point"]["y"]) / pL)
        removed_total += _clear_doorway_objects(
            {"rooms": [prev, cur_t]}, (pcx, pcy), u, pn, pdoor["width"])

        obstr = wm_key[0] if wm_key else "?"
        wname = facing["id"] if facing is not None else "?"
        print(f"[scene] room {k} door ({side_prev}) -> room {k + 1} via its "
              f"wall '{wname}' (emptiest tried: {obstr} floor obj in front, "
              f"theta={theta_deg:+.0f} deg, overlap={overlap:.3f} m^2)")

    for idx, room in enumerate(placed):
        fwd = used_forward.get(idx)
        for d in room.get("doors", []):
            if fwd is not None and d.get("wall_id") == fwd[0] \
                    and abs(d.get("position_on_wall", 0.0) - fwd[1]) < 1e-9:
                continue
            w = _find_wall(room, d["wall_id"])
            if w is None:
                continue
            S = (w["start_point"]["x"], w["start_point"]["y"])
            E = (w["end_point"]["x"],   w["end_point"]["y"])
            Lw = math.hypot(E[0] - S[0], E[1] - S[1])
            specs.append(_wall_spec(w, d["position_on_wall"] * Lw, d["width"]))

    n_before = len(specs)
    specs = _dedupe_carve_specs(specs)
    if len(specs) != n_before:
        print(f"[scene] deduped carve specs: {n_before} -> {len(specs)} "
              f"(removed {n_before - len(specs)} duplicate wall carve(s))")

    combined = copy.deepcopy(layouts[0])
    combined["rooms"] = placed

    sx, sy, sz, gap = find_spawn_xy(placed[0], ROBOT_SPAWN_Z)
    if gap < SPAWN_MIN_CLEARANCE:
        print(f"[robot] WARNING: best spawn clearance in room 1 is only "
              f"{gap:.2f} m (< {SPAWN_MIN_CLEARANCE:.2f} m); it's cluttered.")
    print(f"[robot] auto spawn in room 1 at x={sx:.2f} y={sy:.2f} z={sz:.2f} "
          f"(clearance {gap:.2f} m)")

    work_dir = _setup_asset_dir(dirs)
    combined_path = os.path.join(work_dir, "combined_layout.json")
    with open(combined_path, "w") as f:
        json.dump(combined, f)

    print(f"[scene] placed {len(placed)} room(s); removed {removed_total} "
          f"object(s) from doorways; {len(specs)} wall opening(s) to carve.")
    print(f"[scene] assets staged in {work_dir}")
    return combined_path, specs, (sx, sy, sz), placed


def add_dome_light(stage, intensity=1500.0):
    from pxr import UsdLux, Sdf
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(intensity)
    return dome


def remove_doors(stage, include_joints=True):
    world = stage.GetPrimAtPath("/World")
    if not world.IsValid():
        return
    paths_to_remove = []
    for prim in world.GetChildren():
        name = prim.GetName()
        if name.startswith("door_") or (include_joints and "_hinge_joint" in name):
            paths_to_remove.append(prim.GetPath())
    for path in paths_to_remove:
        stage.RemovePrim(path)
    print(f"[scene] removed {len(paths_to_remove)} door-related prims")


def open_connecting_doorway(stage, specs):
    from pxr import UsdGeom, UsdPhysics, UsdShade, Gf, Usd

    def find_prim(substring):
        root = stage.GetPrimAtPath("/World")
        if not root.IsValid():
            return None
        for prim in Usd.PrimRange(root):
            if substring in prim.GetName() or substring in prim.GetPath().pathString:
                return prim
        return None

    def bound_material(prim):
        try:
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if mat and mat.GetPrim().IsValid():
                return mat
        except Exception:
            pass
        return None

    def make_segment(path, p0, p1, thickness, height, material):
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if L < 0.02:
            return

        existing = stage.GetPrimAtPath(path)
        if existing.IsValid():
            print(f"[doorway] WARNING: segment '{path}' already exists; "
                  f"skipping duplicate creation.")
            return

        cx = (p0[0] + p1[0]) / 2.0
        cy = (p0[1] + p1[1]) / 2.0
        ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, height / 2.0))
        xf.AddRotateZOp().Set(ang)
        xf.AddScaleOp().Set(Gf.Vec3f(L, thickness, height))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        if material is not None:
            UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(material)

    parent = "/World/_DoorwayWalls"
    UsdGeom.Scope.Define(stage, parent)

    carved_wall_ids = set()

    for s in specs:
        wid, S, E = s["wall_id"], s["S"], s["E"]
        t, h, a, w = s["thickness"], s["height"], s["along"], s["width"]

        if wid in carved_wall_ids:
            print(f"[doorway] WARNING: wall '{wid}' already carved this pass; "
                  f"skipping duplicate spec.")
            continue

        L = math.hypot(E[0] - S[0], E[1] - S[1])
        if L < 1e-4:
            continue
        ux, uy = (E[0] - S[0]) / L, (E[1] - S[1]) / L

        prim = find_prim(wid)
        material = None
        if prim is not None:
            material = bound_material(prim)
            stage.RemovePrim(prim.GetPath())
            print(f"[doorway] carved wall '{wid}' (removed {prim.GetPath()})")
        else:
            print(f"[doorway] WARNING: wall prim for '{wid}' not found; the "
                  f"original solid wall may still block the opening. Check how "
                  f"isaacsim_utils names wall prims.")

        a0 = max(0.0, a - w / 2.0)
        a1 = min(L, a + w / 2.0)
        safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in wid)
        if a0 > 0.02:
            make_segment(f"{parent}/{safe}_A", S,
                         (S[0] + ux * a0, S[1] + uy * a0), t, h, material)
        if a1 < L - 0.02:
            make_segment(f"{parent}/{safe}_B",
                         (S[0] + ux * a1, S[1] + uy * a1), E, t, h, material)

        carved_wall_ids.add(wid)

    print("[doorway] connecting doorway opened (door region left empty).")


def add_invisible_ground_plane(stage, z_height=0.0, size=40.0):
    from pxr import UsdGeom, UsdPhysics, Gf

    plane_root_path = "/World/InvisibleGround"
    if stage.GetPrimAtPath(plane_root_path).IsValid():
        return

    UsdGeom.Xform.Define(stage, plane_root_path)
    plane_path = plane_root_path + "/Plane"
    plane = UsdGeom.Mesh.Define(stage, plane_path)

    plane.CreatePointsAttr([
        Gf.Vec3f(-size, -size, z_height),
        Gf.Vec3f( size, -size, z_height),
        Gf.Vec3f( size,  size, z_height),
        Gf.Vec3f(-size,  size, z_height),
    ])
    plane.CreateFaceVertexCountsAttr([4])
    plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plane.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)

    UsdGeom.Imageable(plane).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

    print(f"[scene] added invisible ground plane at z={z_height} (size={size})")


def apply_object_semantics(stage, rooms):
    try:
        from isaacsim.core.utils.semantics import add_update_semantics
    except Exception:
        try:
            from omni.isaac.core.utils.semantics import add_update_semantics
        except Exception as e:
            print(f"[seg] semantic-label util unavailable ({e}); relying on "
                  f"instance-id segmentation only.")
            return 0

    labels = {}
    for r in rooms:
        for o in r.get("objects", []):
            sid = o.get("source_id")
            if sid is None:
                continue
            labels[str(sid)] = str(_object_name(o))
    if not labels:
        return 0

    from pxr import Usd
    root = stage.GetPrimAtPath("/World")
    if not root.IsValid():
        return 0

    count = 0
    for prim in Usd.PrimRange(root):
        name = prim.GetName()
        path = prim.GetPath().pathString
        for sid, lab in labels.items():
            if sid and (sid in name or sid in path):
                try:
                    add_update_semantics(prim, lab)
                    count += 1
                except Exception:
                    pass
                break
    return count


def attach_marker(stage, robot_prim_path,
                  height=MARKER_HEIGHT, radius=MARKER_RADIUS,
                  z_offset=MARKER_Z_OFFSET, color=MARKER_COLOR_RGB):
    from pxr import UsdGeom, Gf, Vt

    marker_path = f"{robot_prim_path}/Marker"
    cylinder = UsdGeom.Cylinder.Define(stage, marker_path)
    cylinder.CreateHeightAttr(height)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateAxisAttr("Z")

    xform = UsdGeom.Xformable(cylinder)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z_offset + height / 2.0))

    cylinder.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))
    UsdGeom.Imageable(cylinder).MakeVisible()
    print(f"[robot] marker attached at {marker_path}")
    return marker_path


def find_link(stage, root_path, link_name):
    from pxr import Usd
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return None
    for prim in Usd.PrimRange(root):
        if prim.GetName() == link_name:
            return prim.GetPath().pathString
    return None


def attach_camera_to_link(stage, link_path, name=CAMERA_NAME,
                          translate=CAMERA_LOCAL_XYZ,
                          focal_length=CAMERA_FOCAL_LENGTH,
                          clipping=CAMERA_CLIPPING,
                          horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
                          resolution=CAMERA_RESOLUTION,
                          orient_quat=CAMERA_ORIENT_WXYZ):
    from pxr import UsdGeom, Gf

    cam_path = f"{link_path}/{name}"
    cam = UsdGeom.Camera.Define(stage, cam_path)

    xform = UsdGeom.Xformable(cam)
    xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    xform.AddOrientOp().Set(Gf.Quatf(*orient_quat))

    cam.CreateFocalLengthAttr(focal_length)
    cam.CreateClippingRangeAttr(Gf.Vec2f(*clipping))

    w_px, h_px = resolution
    cam.CreateHorizontalApertureAttr(float(horizontal_aperture))
    if w_px:
        cam.CreateVerticalApertureAttr(
            float(horizontal_aperture) * float(h_px) / float(w_px))

    hfov = 2.0 * math.degrees(
        math.atan((horizontal_aperture / 2.0) / focal_length))
    print(f"[camera] camera prim created at {cam_path} "
          f"(HFOV ~{hfov:.1f} deg, heuristic +/-{FOV_HALF_ANGLE_DEG:.1f} deg)")
    return cam_path


def save_frame(rgba, out_dir, idx):
    os.makedirs(out_dir, exist_ok=True)
    rgb = rgba[:, :, :3]
    try:
        from PIL import Image
        path = os.path.join(out_dir, f"frame_{idx:05d}.png")
        Image.fromarray(rgb.astype(np.uint8)).save(path)
    except Exception:
        path = os.path.join(out_dir, f"frame_{idx:05d}.npy")
        np.save(path, rgb)
    print(f"[camera] saved snapshot -> {path}")
    return path


def _save_png(rgba, path):
    rgb = np.asarray(rgba)[:, :, :3].astype(np.uint8)
    try:
        from PIL import Image
        Image.fromarray(rgb).save(path)
        return path
    except Exception:
        alt = os.path.splitext(path)[0] + ".npy"
        np.save(alt, rgb)
        return alt


def save_recording(rgba, out_dir, idx, meta):
    os.makedirs(out_dir, exist_ok=True)
    rgb = rgba[:, :, :3].astype(np.uint8)
    img_name = f"frame_{idx:05d}.png"
    img_path = os.path.join(out_dir, img_name)
    try:
        from PIL import Image
        Image.fromarray(rgb).save(img_path)
    except Exception:
        img_name = f"frame_{idx:05d}.npy"
        img_path = os.path.join(out_dir, img_name)
        np.save(img_path, rgb)
    meta = dict(meta)
    meta["image"] = img_name
    json_path = os.path.join(out_dir, f"frame_{idx:05d}.json")
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    return img_path, json_path


_SEG_PALETTE = np.random.default_rng(0).integers(
    40, 256, size=(256, 3), dtype=np.uint8)
_SEG_PALETTE[0] = 0


def _colorize_ids(arr):
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[..., 0]
    out = _SEG_PALETTE[(arr.astype(np.int64) % 256)]
    out[arr == 0] = 0
    return out


def _seg_entry(frame, key):
    v = frame.get(key) if isinstance(frame, dict) else None
    if v is None:
        return None
    if isinstance(v, dict):
        data = v.get("data")
        info = v.get("info") if isinstance(v.get("info"), dict) else {}
        return data, info.get("idToLabels")
    return v, None


def save_segmentation(seg_frame, out_dir, idx):
    os.makedirs(out_dir, exist_ok=True)
    saved = {}
    for key, short in (("instance_id_segmentation", "instseg"),
                       ("semantic_segmentation", "semseg"),
                       ("instance_segmentation", "inststseg")):
        entry = _seg_entry(seg_frame, key)
        if entry is None:
            continue
        data, id_to_labels = entry
        if data is None:
            continue

        png_name = f"frame_{idx:05d}_{short}.png"
        try:
            from PIL import Image
            Image.fromarray(_colorize_ids(data)).save(
                os.path.join(out_dir, png_name))
        except Exception:
            png_name = None
        npy_name = f"frame_{idx:05d}_{short}.npy"
        try:
            np.save(os.path.join(out_dir, npy_name), np.asarray(data))
        except Exception:
            npy_name = None

        legend_path = os.path.join(out_dir, f"{short}_legend.json")
        if id_to_labels and not os.path.exists(legend_path):
            try:
                with open(legend_path, "w") as f:
                    json.dump(id_to_labels, f, indent=2)
            except Exception:
                pass

        arr = np.asarray(data)
        present, counts = np.unique(arr, return_counts=True)
        visible = {}
        pixels = {}
        for p, c in zip(present, counts):
            pid = int(p)
            pixels[str(pid)] = int(c)
            label = None
            if id_to_labels:
                label = id_to_labels.get(str(pid), id_to_labels.get(pid))
            if label is not None:
                visible[str(pid)] = label

        saved[key] = {
            "image": png_name,
            "raw": npy_name,
            "legend": os.path.basename(legend_path) if id_to_labels else None,
            "num_instances_in_frame": len(visible),
            "instances_in_frame": visible,
            "pixel_counts": pixels,
        }
    return saved or None


class VelocityCommandKeyboard:

    def __init__(self):
        self.vx = 0.0
        self.vy = 0.0
        self.yaw_rate = 0.0
        self.snapshot_requested = False
        self._print_pose_callback = None

        import carb
        import omni.appwindow
        self._input = carb.input.acquire_input_interface()
        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(keyboard, self._on_key)

    def set_pose_printer(self, callback):
        self._print_pose_callback = callback

    @staticmethod
    def _clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def _on_key(self, event, *args, **kwargs):
        import carb
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return True
        key = event.input.name
        if key == "I":
            self.vx = self._clamp(self.vx + SPEED_STEP_LINEAR,
                                  -MAX_LINEAR, MAX_LINEAR)
            print(f"[robot] vx -> {self.vx:+.2f}")
        elif key == "K":
            self.vx = self._clamp(self.vx - SPEED_STEP_LINEAR,
                                  -MAX_LINEAR, MAX_LINEAR)
            print(f"[robot] vx -> {self.vx:+.2f}")
        elif key == "J":
            self.yaw_rate = self._clamp(self.yaw_rate + SPEED_STEP_ANGULAR,
                                        -MAX_ANGULAR, MAX_ANGULAR)
            print(f"[robot] yaw_rate -> {self.yaw_rate:+.2f}")
        elif key == "L":
            self.yaw_rate = self._clamp(self.yaw_rate - SPEED_STEP_ANGULAR,
                                        -MAX_ANGULAR, MAX_ANGULAR)
            print(f"[robot] yaw_rate -> {self.yaw_rate:+.2f}")
        elif key == "SPACE" or key == "BACKSPACE":
            self.vx = self.vy = self.yaw_rate = 0.0
            print("[robot] STOP")
        elif key == "ENTER":
            if self._print_pose_callback:
                self._print_pose_callback()
            print(f"[robot] cmd vx={self.vx:+.2f} vy={self.vy:+.2f} "
                  f"yaw_rate={self.yaw_rate:+.2f}")
        elif key == "P":
            self.snapshot_requested = True
        return True

    @property
    def command(self):
        return np.array([self.vx, self.vy, self.yaw_rate], dtype=np.float32)


def quat_to_yaw_degrees(quat_wxyz):
    w, x, y, z = quat_wxyz
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.degrees(np.arctan2(siny_cosp, cosy_cosp)))


def make_pose_printer(h1):
    def print_pose():
        try:
            pos, ori = h1.robot.get_world_pose()
        except Exception as e:
            print(f"[robot] pose read error: {e}")
            return
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
        yaw = quat_to_yaw_degrees(ori)
        print(f"[robot] pose x={x:+.3f} y={y:+.3f} z={z:+.3f} "
              f"yaw={yaw:+.1f} deg")
    return print_pose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("room_json_paths", type=str, nargs="+",
                        help="Layout JSONs to chain, in ANY order. The FIRST is "
                             "room 1 (robot spawns there); every next room is "
                             "attached via a search over the previous room's "
                             "doors and the current room's walls, picking the "
                             "first non-overlapping placement.")
    args = parser.parse_args()

    start_simulation_app()
    sim_app = isaacsim_utils.simulation_app

    combined_path, carve_specs, spawn_xyz, placed_rooms = build_combined_layout(
        args.room_json_paths,
        room1_door_index=CONNECT_ROOM1_DOOR_INDEX,
    )
    print(f"[scene] combined layout -> {combined_path}")
    track_ids = get_layout_scene_loaded(combined_path)

    import omni.usd
    stage = omni.usd.get_context().get_stage()
    remove_doors(stage)
    open_connecting_doorway(stage, carve_specs)
    add_dome_light(stage)
    add_invisible_ground_plane(stage, z_height=0.0)
    if ENABLE_SEGMENTATION_CAMERA and APPLY_OBJECT_SEMANTICS:
        n_lab = apply_object_semantics(stage, placed_rooms)
        print(f"[seg] applied semantic labels to {n_lab} object prim(s)")

    from isaacsim.core.api import World
    from isaacsim.robot.policy.examples.robots import H1FlatTerrainPolicy
    from isaacsim.storage.native import get_assets_root_path

    my_world = World(stage_units_in_meters=1.0,
                     physics_dt=PHYSICS_DT,
                     rendering_dt=RENDERING_DT)

    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        raise RuntimeError("Could not locate Isaac Sim assets.")

    h1_usd = assets_root_path + "/Isaac/Robots/Unitree/H1/h1.usd"
    print(f"[robot] loading H1 USD: {h1_usd}")

    h1 = H1FlatTerrainPolicy(
        prim_path="/World/H1",
        name="H1",
        usd_path=h1_usd,
        position=np.array(spawn_xyz),
    )

    attach_marker(stage, "/World/H1")

    pelvis_path = find_link(stage, "/World/H1", CAMERA_LINK) or "/World/H1"
    cam_path = attach_camera_to_link(stage, pelvis_path)

    from isaacsim.sensors.camera import Camera
    cam_sensor = Camera(prim_path=cam_path, resolution=CAMERA_RESOLUTION)

    seg_sensor = None
    if ENABLE_SEGMENTATION_CAMERA:
        seg_cam_path = attach_camera_to_link(stage, pelvis_path,
                                             name=SEG_CAMERA_NAME)
        seg_sensor = Camera(prim_path=seg_cam_path, resolution=CAMERA_RESOLUTION)
        print(f"[seg] segmentation camera attached at {seg_cam_path}")

    hand_cams = []
    if ENABLE_HAND_CAMERAS:
        for hc in HAND_CAMERAS:
            link_path = find_link(stage, "/World/H1", hc["link"])
            if link_path is None:
                print(f"[hand-cam] link '{hc['link']}' not found; skipping "
                      f"{hc['name']}")
                continue
            hcam_path = attach_camera_to_link(
                stage, link_path, name=hc["name"],
                translate=hc.get("translate", CAMERA_LOCAL_XYZ),
                orient_quat=hc.get("orient", CAMERA_ORIENT_WXYZ))
            hand_cams.append(
                (hc["name"], Camera(prim_path=hcam_path,
                                    resolution=CAMERA_RESOLUTION)))
            print(f"[hand-cam] attached {hc['name']} at {hcam_path}")

    if OPEN_POV_VIEWPORT:
        from omni.kit.viewport.utility import create_viewport_window
        from pxr import Sdf
        pov_window = create_viewport_window(
            name="H1 POV",
            width=CAMERA_RESOLUTION[0],
            height=CAMERA_RESOLUTION[1],
            position_x=60,
            position_y=60,
            camera_path=Sdf.Path(cam_path),
        )
        print(f"[camera] POV viewport window opened (camera = {cam_path})")

    cv2 = None
    if SHOW_OPENCV_WINDOW:
        try:
            import cv2
            cv2.namedWindow(OPENCV_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(OPENCV_WINDOW_NAME, *CAMERA_RESOLUTION)
            print("[camera] OpenCV window ready")
        except Exception as e:
            cv2 = None
            print(f"[camera] OpenCV unavailable ({e}); install into the Isaac "
                  f"Sim Python via `./python.sh -m pip install opencv-python`")

    seg_cv_ok = False
    if cv2 is not None and seg_sensor is not None and SHOW_SEG_OPENCV_WINDOW:
        try:
            cv2.namedWindow(SEG_OPENCV_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(SEG_OPENCV_WINDOW_NAME, *CAMERA_RESOLUTION)
            seg_cv_ok = True
            print(f"[seg] segmentation window ready ('{SEG_OPENCV_WINDOW_NAME}')")
        except Exception as e:
            seg_cv_ok = False
            print(f"[seg] could not open segmentation window ({e})")
    elif seg_sensor is not None and SHOW_SEG_OPENCV_WINDOW and cv2 is None:
        print("[seg] OpenCV unavailable; segmentation will still be recorded "
              "to disk, but no live window.")

    state = {"first_step": True, "reset_needed": False, "cam_ready": False,
             "seg_ready": False, "seg_first": False, "hand_ready": False}

    def on_physics_step(step_size):
        if state["first_step"]:
            h1.initialize()
            try:
                cam_sensor.initialize()
                state["cam_ready"] = True
                print("[camera] sensor initialized on first physics step")
            except Exception as e:
                print(f"[camera] sensor init deferred ({e})")
            if seg_sensor is not None:
                try:
                    seg_sensor.initialize()
                    enabled = []
                    if SEG_INSTANCE_ID:
                        seg_sensor.add_instance_id_segmentation_to_frame()
                        enabled.append("instance-id")
                    if SEG_SEMANTIC:
                        seg_sensor.add_semantic_segmentation_to_frame()
                        enabled.append("semantic")
                    state["seg_ready"] = True
                    print(f"[seg] segmentation annotators enabled "
                          f"({', '.join(enabled) or 'none'})")
                except Exception as e:
                    print(f"[seg] segmentation init failed ({e}); continuing "
                          f"with RGB only.")
            if hand_cams:
                ok = 0
                for _hname, _hsensor in hand_cams:
                    try:
                        _hsensor.initialize()
                        ok += 1
                    except Exception as e:
                        print(f"[hand-cam] init failed for {_hname} ({e})")
                state["hand_ready"] = ok > 0
                if ok:
                    print(f"[hand-cam] {ok} hand camera(s) initialized")
            state["first_step"] = False
            print("[robot] policy initialized on first physics step")
        elif state["reset_needed"]:
            my_world.reset(True)
            state["reset_needed"] = False
            state["first_step"] = True
        else:
            h1.forward(step_size, keyboard.command)

    keyboard = VelocityCommandKeyboard()
    print_pose = make_pose_printer(h1)
    keyboard.set_pose_printer(print_pose)

    my_world.reset()
    my_world.add_physics_callback("physics_step", callback_fn=on_physics_step)

    print(f"\n=== H1 Humanoid + onboard camera in {len(args.room_json_paths)} "
          f"joined SAGE rooms ===")
    print("Click the Isaac Sim viewport to give it focus, then:")
    print("  I / K        : forward / backward")
    print("  J / L        : turn left / right")
    print("  SPACE        : stop walking (stand still)")
    print("  ENTER        : print pose + command")
    print("  P            : save a camera snapshot")
    print()
    print(f"Pose auto-prints every {POSITION_REPORT_INTERVAL_S:.0f} s.")
    print(f"Camera snapshots -> ./{SNAPSHOT_DIR}/")
    print("Onboard camera: 'H1 POV' viewport (in-sim) + OpenCV window (external).")
    print("Main 'Viewport' stays free-look.")
    print("Press the timeline Play button (>) to start physics.")
    print("Look for the tall RED CYLINDER above the H1's head.\n")
    print("The rooms are joined in a chain: walk the H1 through each OPEN")
    print("DOORWAY in the shared walls to cross from one room to the next.\n")
    if RECORD_FRAMES:
        print(f"Recording every {RECORD_FRAME_SKIP}th POV frame to "
              f"./{RECORD_DIR}/ (PNG + FOV json, +/-{FOV_HALF_ANGLE_DEG:.0f} deg).")
        if ENABLE_SEGMENTATION_CAMERA:
            print(f"Ground-truth instance-id segmentation saved per frame "
                  f"from a co-located camera.")
        if ENABLE_HAND_CAMERAS:
            print(f"Hand-camera frames recorded too (no live windows).")
        print()
    print("WARNINGS:")
    print("- H1 may fall over. Press Stop then Play to reset.")
    print("- Don't walk into walls/objects -- policy isn't collision-aware.")
    print("- Max walking speed ~1 m/s. Be patient.\n")

    last_pose_print = time.time()
    snapshot_idx = 0
    reported_first_frame = False
    record_frame_counter = 0
    record_idx = 0
    try:
        while sim_app.is_running():
            my_world.step(render=True)
            if my_world.is_stopped():
                state["reset_needed"] = True

            if my_world.is_playing() and state["cam_ready"]:
                rgba = cam_sensor.get_rgba()
                valid = rgba is not None and rgba.ndim == 3 and rgba.size > 0
                if valid and not reported_first_frame:
                    print(f"[camera] first valid frame, shape={rgba.shape}")
                    reported_first_frame = True

                seg_frame = None
                if seg_sensor is not None and state["seg_ready"]:
                    try:
                        seg_frame = seg_sensor.get_current_frame()
                    except Exception:
                        seg_frame = None
                    if seg_frame is not None and not state.get("seg_first"):
                        state["seg_first"] = True
                        print("[seg] first segmentation frame received")

                if cv2 is not None and valid:
                    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
                    cv2.imshow(OPENCV_WINDOW_NAME, bgr)
                    cv2.waitKey(1)

                if seg_cv_ok and seg_frame is not None:
                    e = (_seg_entry(seg_frame, "instance_id_segmentation")
                         or _seg_entry(seg_frame, "semantic_segmentation")
                         or _seg_entry(seg_frame, "instance_segmentation"))
                    if e is not None and e[0] is not None:
                        try:
                            seg_bgr = cv2.cvtColor(_colorize_ids(e[0]),
                                                   cv2.COLOR_RGB2BGR)
                            cv2.imshow(SEG_OPENCV_WINDOW_NAME, seg_bgr)
                            cv2.waitKey(1)
                        except Exception:
                            pass

                if keyboard.snapshot_requested:
                    keyboard.snapshot_requested = False
                    if valid:
                        save_frame(rgba, SNAPSHOT_DIR, snapshot_idx)
                        snapshot_idx += 1
                    else:
                        print("[camera] frame not ready yet, try again")

                if RECORD_FRAMES and valid:
                    record_frame_counter += 1
                    if record_frame_counter % RECORD_FRAME_SKIP == 0:
                        try:
                            pos, ori = h1.robot.get_world_pose()
                            rx, ry, rz = float(pos[0]), float(pos[1]), float(pos[2])
                            yaw = quat_to_yaw_degrees(ori)
                            room = _room_containing(placed_rooms, rx, ry)
                            room_id = room.get("id") if room else None
                            fov = objects_in_fov(room, rx, ry, yaw)
                            meta = {
                                "frame": record_idx,
                                "sim_frame": record_frame_counter,
                                "robot_pose": {"x": round(rx, 3),
                                               "y": round(ry, 3),
                                               "z": round(rz, 3),
                                               "yaw_deg": round(yaw, 1)},
                                "room_id": room_id,
                                "fov_deg": [-FOV_HALF_ANGLE_DEG,
                                            FOV_HALF_ANGLE_DEG],
                                "num_objects_in_view": len(fov),
                                "objects_in_view": fov,
                            }
                            if seg_frame is not None:
                                try:
                                    seg_meta = save_segmentation(
                                        seg_frame, RECORD_DIR, record_idx)
                                    if seg_meta:
                                        meta["segmentation"] = seg_meta
                                except Exception as se:
                                    print(f"[seg] frame skipped ({se})")
                            if hand_cams and state["hand_ready"]:
                                hc_meta = {}
                                for hname, hsensor in hand_cams:
                                    try:
                                        hrgba = hsensor.get_rgba()
                                        if (hrgba is not None and hrgba.ndim == 3
                                                and hrgba.size > 0):
                                            fn = f"frame_{record_idx:05d}_{hname}.png"
                                            _save_png(hrgba,
                                                      os.path.join(RECORD_DIR, fn))
                                            hc_meta[hname] = fn
                                    except Exception:
                                        pass
                                if hc_meta:
                                    meta["hand_cameras"] = hc_meta
                            save_recording(rgba, RECORD_DIR, record_idx, meta)
                            if record_idx % 10 == 0:
                                nseg = len(meta.get("segmentation", {}) or {})
                                print(f"[record] frame {record_idx:05d}: "
                                      f"{len(fov)} obj in view, {nseg} seg "
                                      f"map(s) (room {room_id})")
                            record_idx += 1
                        except Exception as e:
                            print(f"[record] skipped a frame ({e})")

            now = time.time()
            if now - last_pose_print >= POSITION_REPORT_INTERVAL_S:
                if my_world.is_playing():
                    print_pose()
                last_pose_print = now
    except KeyboardInterrupt:
        print("\nExiting (Ctrl+C)...")
    finally:
        if cv2 is not None:
            cv2.destroyAllWindows()
        if RECORD_FRAMES and record_idx > 0:
            print(f"[record] saved {record_idx} frame(s) + FOV json to "
                  f"./{RECORD_DIR}/")
        sim_app.close()


if __name__ == "__main__":
    main()