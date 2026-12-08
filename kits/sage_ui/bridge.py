#!/usr/bin/env python

import argparse
import base64
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
_KITS = os.path.dirname(_HERE)
if _KITS not in sys.path:
    sys.path.insert(0, _KITS)
if _HERE not in sys.path:
    sys.path.append(_HERE)

import protocol as P
import vlm as VLM
from recorder import NullRecorder, Recorder
from server import ControlServer

MAX_MOVES_PER_OBJECT = 3
RETRY_SPOT_MARGIN = 0.6

CHASE_BACK = 3.6
CHASE_HEIGHT = 2.6
CHASE_PITCH = 26.0

TOPDOWN_RES = (800, 600)
TOPDOWN_HEIGHT = 3.8
TOPDOWN_FOCAL = 14.0
TOPDOWN_APERTURE = 20.955
TOPDOWN_APERTURE_V = TOPDOWN_APERTURE * TOPDOWN_RES[1] / TOPDOWN_RES[0]
TOPDOWN_PATH = "/World/SageTopDownCam"

STATE_HZ = 10.0
FRAME_HZ = 4.0
JPEG_QUALITY = 72

DRAWN_GRACE_SIM_SECONDS = 6.0
DRAWN_STUCK_SIM_SECONDS = 1.2

DRAWN_FALLS_BEFORE_CLEAR = 2

DRAWN_LOOKAHEAD_M = 1.2
DRAWN_LOOKAHEAD_SKIP = 0.4

DRAWN_CORRIDOR_TOL = 0.6
DRAWN_REPAIR_SPAN = 3.5


def _now():
    return time.time()


class Bridge:
    def __init__(self, args):
        self.args = args
        self.autonomy = args.autonomy
        self.view = getattr(args, "view", "top") or "top"

        os.environ.setdefault("SAGE_BASE_MODULE", args.base_module)
        print(f"[ui] scene builder: {os.environ['SAGE_BASE_MODULE']}")

        import importlib
        if getattr(args, "headless", False):
            self._boot_headless()
        self.NAV = importlib.import_module(args.nav_module)
        print(f"[ui] navigator: {self.NAV.__name__}")
        print(f"[ui] VLM: {self.NAV.LLM_MODEL}"
              + (f" @ {self.NAV.LLM_API_BASE}" if self.NAV.LLM_API_BASE else ""))

        self.rec = (Recorder(args.record, meta={
            "rooms": list(args.room_json_paths),
            "autonomy": self.autonomy,
            "model": self.NAV.LLM_MODEL,
        }) if args.record else NullRecorder())
        self.srv = ControlServer(host=args.host, port=args.port,
                                 recorder=self.rec).start()

        self.sim_app = self.world = self.stage = self.h1 = None
        self.cam = self.topcam = None
        self._top_translate = None
        self._top_rot_z = self._top_rot_x = None
        self._cam_yaw = None
        self._cam_warned = False
        self.chase_back = float(getattr(args, "chase_back", CHASE_BACK))
        self.chase_h = float(getattr(args, "chase_height", CHASE_HEIGHT))
        self.chase_pitch = float(getattr(args, "chase_pitch", CHASE_PITCH))
        self._jpeg = None
        self._frame_futs = {}
        self.top_h = float(getattr(args, "topdown_height", TOPDOWN_HEIGHT))
        self._loop_n = 0
        self._loop_t0 = time.time()
        self.placed_rooms = self.carve_specs = self.exit_door = None
        self.grid = self.commander = None

        self.mode = "WARMUP"
        self.goal_xy = None
        self.follower = None
        self.user_points = None
        self.path = []
        self.room_idx = 0
        self.chain = []
        self.sub_i = 0
        self.crossing = False
        self.cross_phase = None
        self.cleared_uids = set()
        self.tried_spots = {}
        self.clear_rounds = 0
        self.futile_rounds = 0
        self.last_pose = None
        self.last_filter = None
        self.max_clear_rounds = int(getattr(args, "max_clear_rounds", 6))

        self.pool = ThreadPoolExecutor(max_workers=1,
                                       thread_name_prefix="sage-vlm")
        self.frame_pool = ThreadPoolExecutor(max_workers=2,
                                             thread_name_prefix="sage-frame")
        self.vlm_future = None
        self.vlm_ctx = None
        self.clear_id = 0
        self.pending = None
        self.undo_stack = []
        self.stats = {"vlm_calls": 0, "moved": 0, "removed": 0,
                      "approved": 0, "rejected": 0, "undone": 0,
                      "goals": 0, "arrived": 0}

        self.t_start = _now()
        self.t_last_state = 0.0
        self.t_last_frame = 0.0
        self.t_last_replan = 0.0
        self.t_follow_start = _now()
        self.progress_xy = None
        self.progress_yaw = None
        self.t_progress_ref = _now()
        self.sim_t = 0.0
        self.sim_follow_start = 0.0
        self.sim_progress_ref = 0.0
        self.falls_since_clear = 0
        self.resume_after_warmup = None
        self.drawn_best_d = None
        self.t_reject = 0.0
        self.last_upright_xy = None
        self.t_fall_ref = None
        self.fall_recoveries = 0
        self.cam_ready = False
        self.topcam_ready = False

    def build(self):
        NAV = self.NAV
        (self.sim_app, self.world, self.stage, self.h1, self.cam,
         self.carve_specs, self.placed_rooms) = NAV.build_scene(
            list(self.args.room_json_paths))

        self.exit_door = NAV.find_exit_door(self.placed_rooms)
        self.grid = NAV.OccupancyGrid(self.placed_rooms, self.carve_specs,
                                      self.exit_door)
        self._open_connecting_doors()
        self.commander = NAV.Commander()
        self._add_topdown_camera()

        state = {"first": True}
        h1, cam = self.h1, self.cam

        def on_physics_step(step_size):
            if state["first"]:
                h1.initialize()
                try:
                    cam.initialize()
                    self.cam_ready = True
                except Exception as e:
                    print(f"[ui] POV camera init deferred ({e})")
                state["first"] = False
                print("[ui] policy initialized on first physics step")
                self._apply_spawn_override()
            else:
                h1.forward(step_size, self.commander.command)

        self.world.reset()
        self.world.add_physics_callback("sage_ui_step", on_physics_step)
        self.world.play()

        self.srv.publish(P.msg(P.HELLO, proto=P.PROTO_VERSION, source="live",
                               autonomy=self.autonomy,
                               scenario=[os.path.basename(p) for p in
                                         self.args.room_json_paths]))
        self.publish_scene()
        print(f"\n[ui] ====== open {self.srv.url} ======\n")

    def _apply_spawn_override(self):
        raw = getattr(self.args, "spawn", None)
        if not raw:
            return
        try:
            sx, sy = [float(v) for v in str(raw).replace(" ", "").split(",")]
        except Exception:
            print(f"[ui] --spawn {raw!r} is not 'X,Y'; keeping the layout's "
                  f"spawn point")
            return
        g = self.grid
        if g is not None:
            try:
                c, r = g.w2c(sx, sy)
                if not (0 <= r < g.ny and 0 <= c < g.nx):
                    print(f"[ui] --spawn ({sx}, {sy}) is outside the scene; "
                          f"keeping the layout's spawn point")
                    return
                if g.occ[r, c]:
                    print(f"[ui] warning: --spawn ({sx:.2f}, {sy:.2f}) is on "
                          f"an occupied cell; placing there anyway")
            except Exception:
                pass
        try:
            import numpy as np
            z = getattr(self.NAV, "FALL_RECOVER_Z", 1.05)
            self.h1.robot.set_world_pose(
                position=np.array([sx, sy, z], dtype=float),
                orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
            for setter in ("set_linear_velocity", "set_angular_velocity"):
                try:
                    getattr(self.h1.robot, setter)(np.zeros(3))
                except Exception:
                    pass
            room = self._room_index_at(sx, sy)
            where = f"room {room + 1}" if room is not None else "no room"
            print(f"[robot] --spawn override: placed at "
                  f"x={sx:.2f} y={sy:.2f} z={z:.2f} ({where})")
            self.last_upright_xy = (sx, sy)
        except Exception as e:
            print(f"[ui] --spawn failed ({e}); keeping the layout's spawn")

    def _add_topdown_camera(self):
        try:
            from pxr import Gf, UsdGeom
            cam = UsdGeom.Camera.Define(self.stage, TOPDOWN_PATH)
            cam.CreateFocalLengthAttr(float(TOPDOWN_FOCAL))
            cam.CreateHorizontalApertureAttr(float(TOPDOWN_APERTURE))
            cam.CreateVerticalApertureAttr(float(TOPDOWN_APERTURE_V))
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
            from isaacsim.sensors.camera import Camera
            self.topcam = Camera(prim_path=TOPDOWN_PATH,
                                 resolution=tuple(TOPDOWN_RES))

            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            self._top_translate = xf.AddTranslateOp()
            self._top_rot_z = xf.AddRotateZOp()
            self._top_rot_x = xf.AddRotateXOp()
            self._top_rot_z.Set(0.0)
            self._top_rot_x.Set(0.0)
            cx, cy, _ = self._scene_center_and_span()
            self._top_translate.Set(Gf.Vec3d(float(cx), float(cy),
                                             float(self.top_h)))
            order = [o.GetOpName() for o in xf.GetOrderedXformOps()]
            print(f"[ui] third-person camera at {TOPDOWN_PATH}; ops={order}")
        except Exception as e:
            self.topcam = None
            self._top_translate = None
            self._top_rot_z = self._top_rot_x = None
            print(f"[ui] top-down camera unavailable ({e}); POV only.")


    @staticmethod
    def _boot_headless():
        try:
            import isaacsim_utils as IU
            from isaacsim import SimulationApp
            IU.simulation_app = SimulationApp({"headless": True})
            IU.start_simulation_app = lambda *a, **k: None
            print("[ui] Isaac Sim started headless (no desktop viewport)")
        except Exception as e:
            print(f"[ui] headless boot failed ({e}); falling back to windowed")


    def _removal_preview(self, room, obj):
        NAV = self.NAV
        try:
            root = NAV._root_support(room, obj) or obj
            targets = [root] + NAV._supported_descendants(room, root)
        except Exception:
            return None
        names = []
        for t in targets:
            names.append(t.get("type") or t.get("name")
                         or t.get("source_id") or "object")
        try:
            root_uid = NAV._obj_uid(root)
            obj_uid = NAV._obj_uid(obj)
        except Exception:
            root_uid = obj_uid = None
        return {
            "count": len(targets),
            "names": names[:8],
            "root": names[0] if names else None,
            "promoted": bool(root_uid and obj_uid and root_uid != obj_uid),
        }

    def _reach_metric(self):
        g, sg = self.grid, self._subgoal()
        if g is None or self.last_pose is None:
            return None
        target = sg["xy"] if sg is not None else self.goal_xy
        if target is None:
            return None
        try:
            import numpy as np
            occ = g.occ
            sc, sr = g.w2c(self.last_pose[0], self.last_pose[1])
            if not (0 <= sr < g.ny and 0 <= sc < g.nx) or occ[sr, sc]:
                return None
            tx, ty = target
            seen = np.zeros_like(occ, dtype=bool)
            seen[sr, sc] = True
            stack = [(sc, sr)]
            best = float("inf")
            while stack:
                c, r = stack.pop()
                x, y = g.c2w(c, r)
                d = math.hypot(x - tx, y - ty)
                if d < best:
                    best = d
                for dc in (-1, 0, 1):
                    for dr in (-1, 0, 1):
                        cc, rr = c + dc, r + dr
                        if 0 <= rr < g.ny and 0 <= cc < g.nx \
                                and not seen[rr, cc] and not occ[rr, cc]:
                            seen[rr, cc] = True
                            stack.append((cc, rr))
            return best
        except Exception:
            return None

    def _reset_clearing(self):
        self.falls_since_clear = 0
        self.cleared_uids = set()
        self.tried_spots = {}
        self.clear_rounds = 0
        self.futile_rounds = 0

    def _open_connecting_doors(self):
        NAV = self.NAV
        self.doors = []
        if self.grid is None or not self.placed_rooms:
            return
        if not getattr(self.args, "tunnel_doors", False):
            return
        for k in range(len(self.placed_rooms) - 1):
            try:
                cd = NAV.find_connecting_door(self.placed_rooms[k],
                                              self.placed_rooms[k + 1])
            except Exception as e:
                print(f"[ui] connecting door {k}->{k + 1} lookup failed: {e}")
                continue
            if not cd:
                print(f"[ui] no connecting door between rooms {k} and {k + 1}")
                continue
            self.doors.append(cd)
            self._tunnel_door(cd)

    def _tunnel_door(self, cd, max_depth=3.5):
        g = self.grid
        cx, cy = cd["center"]
        nx, ny = cd["out_normal"]
        ux, uy = -ny, nx
        half = max(g.res, cd.get("width", 0.9) / 2.0 - 0.02)
        opened = 0
        for sign in (+1.0, -1.0):
            d = 0.0
            while d <= max_depth:
                px, py = cx + nx * sign * d, cy + ny * sign * d
                a = -half
                while a <= half:
                    c, r = g.w2c(px + ux * a, py + uy * a)
                    if 0 <= r < g.ny and 0 <= c < g.nx and g.occ[r, c]:
                        g.occ[r, c] = False
                        opened += 1
                    a += g.res
                if d > 0.3 and self._slab_is_free(px + nx * sign * g.res * 3,
                                                  py + ny * sign * g.res * 3,
                                                  ux, uy, half):
                    break
                d += g.res
        print(f"[ui] doorway at ({cx:.1f}, {cy:.1f}) opened: {opened} cell(s)")

    def _slab_is_free(self, px, py, ux, uy, half):
        g = self.grid
        a = -half
        while a <= half:
            c, r = g.w2c(px + ux * a, py + uy * a)
            if not (0 <= r < g.ny and 0 <= c < g.nx) or g.occ[r, c]:
                return False
            a += g.res
        return True

    def _scene_center_and_span(self):
        cx, cy, span, _, _ = self._scene_extent()
        return cx, cy, span

    def _scene_extent(self):
        g = self.grid
        if g is None:
            return 0.0, 0.0, 20.0, 20.0, 20.0
        w = g.nx * g.res
        h = g.ny * g.res
        return g.minx + w / 2.0, g.miny + h / 2.0, max(w, h), w, h

    def _overview_height(self):
        _, _, _, w, h = self._scene_extent()
        hfov = 2.0 * math.atan(TOPDOWN_APERTURE / (2.0 * TOPDOWN_FOCAL))
        vfov = 2.0 * math.atan(TOPDOWN_APERTURE_V / (2.0 * TOPDOWN_FOCAL))
        need_w = (w * 0.55) / max(math.tan(hfov / 2), 1e-3)
        need_h = (h * 0.55) / max(math.tan(vfov / 2), 1e-3)
        return max(self.top_h, need_w, need_h)

    def publish_scene(self):
        NAV, g = self.NAV, self.grid
        rooms, objects = [], []
        for i, r in enumerate(self.placed_rooms):
            try:
                hull = [[float(p[0]), float(p[1])] for p in NAV._room_hull(r)]
            except Exception:
                hull = []
            rooms.append({"idx": i, "hull": hull,
                          "name": r.get("name") or f"room {i + 1}"})
            for o in NAV._floor_objects(r):
                try:
                    uid = NAV._obj_uid(o)
                except Exception:
                    uid = o.get("id")
                objects.append({
                    "uid": uid,
                    "id": o.get("id") or uid,
                    "name": (o.get("type") or o.get("name")
                             or o.get("category") or o.get("source_id")
                             or "object"),
                    "desc": (o.get("description") or "")[:160],
                    "w": float((o.get("dimensions") or {}).get("width", 0.0)),
                    "l": float((o.get("dimensions") or {}).get("length", 0.0)),
                    "yaw": math.radians(
                        float((o.get("rotation") or {}).get("z", 0.0))),
                    "room": i,
                    "x": float(o["position"]["x"]),
                    "y": float(o["position"]["y"]),
                    "r": float(NAV._obj_radius(o)),
                })

        grid_blob = None
        try:
            import numpy as np
            packed = np.packbits(g.occ.astype(np.uint8), axis=None)
            grid_blob = base64.b64encode(packed.tobytes()).decode("ascii")
        except Exception:
            pass

        self.srv.publish(P.msg(
            P.SCENE,
            bounds={"minx": float(g.minx), "miny": float(g.miny),
                    "maxx": float(g.minx + g.nx * g.res),
                    "maxy": float(g.miny + g.ny * g.res)},
            rooms=rooms, objects=objects,
            grid={"nx": int(g.nx), "ny": int(g.ny), "res": float(g.res),
                  "minx": float(g.minx), "miny": float(g.miny),
                  "occ": grid_blob},
            exit_door={"x": float(self.exit_door["center"][0]),
                       "y": float(self.exit_door["center"][1])}
            if self.exit_door and self.exit_door.get("center") else None,
        ))

    def publish_state(self, pose):
        x, y, yaw = pose
        self.srv.publish(P.msg(
            P.STATE,
            pose={"x": round(x, 3), "y": round(y, 3), "yaw": round(yaw, 4)},
            mode=self.mode, autonomy=self.autonomy, view=self.view,
            goal=({"x": self.goal_xy[0], "y": self.goal_xy[1]}
                  if self.goal_xy else None),
            path=[[round(p[0], 2), round(p[1], 2)] for p in (self.path or [])],
            user_path=bool(self.user_points),
            elapsed=round(_now() - self.t_start, 1),
            undo_depth=len(self.undo_stack),
            stats=dict(self.stats),
        ))

    def _encode(self, rgba):
        if self._jpeg is not False:
            try:
                if self._jpeg is None:
                    from PIL import Image
                    self._jpeg = Image
                import io
                arr = rgba[:, :, :3] if rgba.ndim == 3 else rgba
                buf = io.BytesIO()
                self._jpeg.fromarray(arr.astype("uint8")).save(
                    buf, format="JPEG", quality=JPEG_QUALITY, optimize=False)
                return base64.b64encode(buf.getvalue()).decode("ascii"), "jpeg"
            except Exception as e:
                print(f"[ui] JPEG encode unavailable ({e}); falling back to PNG")
                self._jpeg = False
        return self.NAV._rgba_to_png_b64(rgba), "png"

    def _ship(self, rgba, kind, **extra):
        fut = self._frame_futs.get(kind)
        if fut is not None and not fut.done():
            return
        try:
            arr = rgba.copy()
        except Exception:
            return

        def work():
            try:
                data, mime = self._encode(arr)
                self.srv.publish(P.msg(kind, png=data, mime=mime, **extra))
            except Exception:
                pass

        try:
            self._frame_futs[kind] = self.frame_pool.submit(work)
        except Exception:
            work()

    def publish_frames(self):
        NAV = self.NAV
        if self.cam_ready and self.cam is not None:
            try:
                rgba = self.cam.get_rgba()
                if self._lit(rgba):
                    self._ship(rgba, P.POV)
            except Exception:
                pass
        if self.topcam is not None:
            if not self.topcam_ready:
                try:
                    self.topcam.initialize()
                    self.topcam_ready = True
                except Exception:
                    return
            try:
                rgba = self.topcam.get_rgba()
                if self._lit(rgba):
                    self._ship(rgba, P.TOPDOWN, view=self.view)
            except Exception:
                pass

    @staticmethod
    def _lit(rgba):
        try:
            import numpy as np
            a = np.asarray(rgba)
            return (a is not None and a.ndim == 3 and a.size > 0
                    and int(a[:, :, :3].max()) > 0)
        except Exception:
            return False

    def event(self, kind, **fields):
        self.srv.publish(P.msg(P.EVENT, kind=kind, **fields))

    def handle_commands(self, pose):
        for cmd in self.srv.drain():
            try:
                self._handle(cmd, pose)
            except Exception as e:
                print(f"[ui] command {cmd.get('type')} failed: {e}")
                self.event("note", text=f"command failed: {e}")

    def _handle(self, cmd, pose):
        t = cmd.get("type")
        if t == P.PING:
            return
        if t == P.SET_VIEW:
            v = cmd.get("view")
            self.view = v if v in ("overview", "top", "follow") else "top"
            return
        if t == P.SET_AUTONOMY:
            lvl = cmd.get("level")
            if lvl in P.AUTONOMY_LEVELS:
                self.autonomy = lvl
                self.event("note", text=f"autonomy -> {lvl}")
            return
        if t == P.STOP:
            self.commander.stop()
            self.goal_xy = None
            self.user_points = None
            self.follower = None
            self.path = []
            self.pending = None
            self._clear_chain()
            self.mode = "IDLE"
            self.event("note", text="stopped")
            return
        if t == P.SET_GOAL:
            gx, gy = float(cmd["x"]), float(cmd["y"])
            self.goal_xy = (gx, gy)
            self.user_points = None
            self._clear_chain()
            self.stats["goals"] += 1
            self.pending = None
            self._reset_progress(pose)
            self.mode = "PLAN"
            self.event("goal", x=gx, y=gy, source="click")
            return
        if t == P.SET_PATH:
            pts = [(float(p["x"]), float(p["y"]))
                   for p in (cmd.get("points") or [])]
            pts = self._thin(pts)
            if len(pts) < 2:
                self.event("note", text="path too short")
                return
            self.user_points = pts
            self.goal_xy = pts[-1]
            self._clear_chain()
            self.path = list(pts)
            self.follower = self.NAV.PathFollower(list(pts))
            self.stats["goals"] += 1
            self.pending = None
            self._reset_progress(pose)
            self.t_follow_start = _now()
            self.sim_follow_start = self.sim_t
            self.drawn_best_d = None
            self.mode = "FOLLOW"
            self.event("goal", x=pts[-1][0], y=pts[-1][1], source="draw",
                       n=len(pts))
            return
        if t == P.APPROVE:
            self._apply_pending(cmd.get("ids"), cmd.get("remove_ids"))
            return
        if t == P.REJECT:
            if self.pending is not None:
                self.stats["rejected"] += 1
                self.event("rejected", clear_id=self.pending["clear_id"],
                           n=len(self.pending["items"]))
                self.pending = None
                self.t_reject = _now()
                self.mode = "PLAN"
            return
        if t == P.UNDO:
            self._undo()
            return

    @staticmethod
    def _thin(pts, min_step=0.25):
        out = []
        for p in pts:
            if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= min_step:
                out.append(p)
        if pts and (not out or out[-1] != pts[-1]):
            out.append(pts[-1])
        return out

    def _reset_progress(self, pose):
        self.progress_xy = (pose[0], pose[1])
        self.progress_yaw = pose[2]
        self.t_progress_ref = _now()
        self.sim_progress_ref = self.sim_t


    def _room_index_at(self, x, y):
        NAV = self.NAV
        for i, r in enumerate(self.placed_rooms):
            try:
                if NAV._point_in_hull(NAV._room_hull(r), x, y):
                    return i
            except Exception:
                continue
        best, bd = 0, float("inf")
        for i, r in enumerate(self.placed_rooms):
            try:
                hull = NAV._room_hull(r)
                cx = sum(p[0] for p in hull) / len(hull)
                cy = sum(p[1] for p in hull) / len(hull)
            except Exception:
                continue
            d = math.hypot(cx - x, cy - y)
            if d < bd:
                best, bd = i, d
        return best

    def _build_chain(self, pose, goal_xy):
        NAV = self.NAV
        r0 = self._room_index_at(pose[0], pose[1])
        rg = self._room_index_at(goal_xy[0], goal_xy[1])
        chain = []
        step = 1 if rg >= r0 else -1
        k = r0
        while k != rg:
            nxt = k + step
            try:
                cd = NAV.find_connecting_door(self.placed_rooms[k],
                                              self.placed_rooms[nxt])
            except Exception as e:
                print(f"[nav] connecting door {k}->{nxt} lookup failed: {e}")
                cd = None
            if cd is None:
                print(f"[nav] no connecting door from room {k + 1} to "
                      f"room {nxt + 1}; chain stops here")
                break
            chain.append({"xy": cd["subgoal"], "center": cd["center"],
                          "out_normal": cd["out_normal"],
                          "room_idx": k, "kind": "doorway",
                          "desc": f"door from room {k + 1} into room {nxt + 1}"})
            k = nxt
        chain.append({"xy": (float(goal_xy[0]), float(goal_xy[1])),
                      "center": None, "out_normal": None,
                      "room_idx": k, "kind": "goal",
                      "desc": f"destination in room {k + 1}"})
        self.chain = chain
        self.sub_i = 0
        self.crossing = False
        self.cross_phase = None
        print(f"[nav] chain: " + " -> ".join(c["desc"] for c in chain))
        return chain

    def _clear_chain(self):
        self.chain = []
        self.sub_i = 0
        self.crossing = False
        self.cross_phase = None
        self._reset_clearing()

    def _subgoal(self):
        if not self.chain:
            return None
        return self.chain[min(self.sub_i, len(self.chain) - 1)]

    def _plan_leg(self, pose, sg):
        NAV = self.NAV
        g = self.grid
        room = self.placed_rooms[sg["room_idx"]]
        goal_xy = sg["xy"]
        include = [(pose[0], pose[1]), goal_xy]
        staging = None
        cen, nrm = sg.get("center"), sg.get("out_normal")
        if cen is not None and nrm is not None:
            staging = (cen[0] - nrm[0] * NAV.DOOR_APPROACH,
                       cen[1] - nrm[1] * NAV.DOOR_APPROACH)
            include += [cen, staging]
        try:
            mask = g.region_mask(NAV._room_hull(room), include_points=include)
        except Exception as e:
            print(f"[nav] region_mask failed ({e}); planning unmasked")
            mask = None

        if staging is not None:
            dist_cen = math.hypot(cen[0] - pose[0], cen[1] - pose[1])
            if dist_cen <= NAV.DOOR_APPROACH + NAV.DOOR_LATCH_MARGIN:
                path = g.astar((pose[0], pose[1]), goal_xy, allowed_mask=mask)
                if not self.crossing:
                    self.cross_phase = "CENTER"
                self.crossing = True
            else:
                path = g.astar((pose[0], pose[1]), staging, allowed_mask=mask)
                if path is not None:
                    path = list(path) + [cen, goal_xy]
                else:
                    path = g.astar((pose[0], pose[1]), goal_xy,
                                   allowed_mask=mask)
                self.crossing = False
                self.cross_phase = None
        else:
            path = g.astar((pose[0], pose[1]), goal_xy, allowed_mask=mask)
            self.crossing = False
            self.cross_phase = None
        return path

    def _current_room(self, pose):
        NAV = self.NAV
        try:
            r = NAV._fallback_room_containing(self.placed_rooms, pose[0], pose[1])
            if r is not None:
                return r
        except Exception:
            pass
        return self.placed_rooms[min(self.room_idx, len(self.placed_rooms) - 1)]

    def _start_vlm(self, pose):
        NAV = self.NAV
        if not self.cam_ready or self.cam is None:
            return False
        try:
            rgba = self.cam.get_rgba()
        except Exception:
            return False
        if not self._lit(rgba):
            return False
        sg = self._subgoal()
        if sg is not None:
            room = self.placed_rooms[sg["room_idx"]]
            goal = tuple(sg["xy"])
            desc = ("the doorway the robot must pass through"
                    if sg["kind"] == "doorway"
                    else "the destination the robot must reach")
        else:
            room = self._current_room(pose)
            goal = self.goal_xy or (pose[0], pose[1])
            desc = "the destination the robot must reach"
        self.vlm_ctx = {"room": room, "pose": pose, "goal": goal,
                        "corridor": ((pose[0], pose[1]), goal)}
        self.stats["vlm_calls"] += 1
        print(f"[ui] path blocked; querying VLM "
              f"(call #{self.stats['vlm_calls']}, sim keeps rendering)")
        self.event("vlm_started", call=self.stats["vlm_calls"])
        self.vlm_future = self.pool.submit(
            VLM.call_vlm_with_reasons, NAV, rgba, room,
            (pose[0], pose[1], math.degrees(pose[2])), goal, desc)
        return True

    def _collect_proposal(self):
        NAV = self.NAV
        items_raw, err = self.vlm_future.result()
        self.vlm_future = None
        ctx = self.vlm_ctx or {}
        room = ctx.get("room")
        corridor = ctx.get("corridor")
        if err:
            print(f"[ui] VLM: {err}")
        if not items_raw and room is not None:
            items_raw = VLM.geometric_fallback(
                NAV, room, (ctx["pose"][0], ctx["pose"][1]), ctx["goal"])

        items = []
        taken = []
        n_raw = len(items_raw)
        n_already = 0
        n_lost = 0
        for ent in items_raw:
            oid = ent["id"]
            try:
                obj = NAV._obj_by_id(room, oid, near_seg=corridor)
            except Exception:
                obj = None
            if obj is None:
                n_lost += 1
                continue
            try:
                uid = NAV._obj_uid(obj)
            except Exception:
                uid = obj.get("id") or oid
            tried = self.tried_spots.get(uid, [])
            if len(tried) >= MAX_MOVES_PER_OBJECT:
                n_already += 1
                continue
            cur = (float(obj["position"]["x"]), float(obj["position"]["y"]))
            rad = NAV._obj_radius(obj)
            try:
                spot = NAV.find_open_spot(
                    room, exclude_ids={oid, uid}, keep_clear_seg=corridor,
                    obj_radius=rad, current_xy=cur)
            except Exception:
                spot = None
            if spot is not None and VLM.dist(spot, cur) < 0.20:
                spot = None
            if spot is not None:
                for prev in tried:
                    if VLM.dist(spot, prev) < RETRY_SPOT_MARGIN:
                        spot = None
                        break
            if spot is not None:
                for (tx, ty, trad) in taken:
                    if math.hypot(spot[0] - tx, spot[1] - ty) < (rad + trad):
                        spot = None
                        break
            if spot is not None:
                taken.append((spot[0], spot[1], rad))
            items.append({
                "id": oid, "uid": uid,
                "name": (obj.get("type") or obj.get("name")
                         or obj.get("source_id") or "object"),
                "reason": ent.get("reason", ""),
                "from": [round(cur[0], 3), round(cur[1], 3)],
                "to": ([round(spot[0], 3), round(spot[1], 3)]
                       if spot is not None else None),
                "movable": spot is not None,
                "removal": (self._removal_preview(room, obj)
                            if spot is None and self.args.allow_remove
                            else None),
            })

        print(f"[clear] model named {n_raw}; {n_already} already moved, "
              f"{n_lost} unresolved, {len(items)} new")
        self.last_filter = {"named": n_raw, "already": n_already,
                            "unresolved": n_lost, "new": len(items)}
        if not items and n_raw:
            self.event("note",
                       text=(f"model named {n_raw} object(s) but "
                             + (f"{n_already} had already been moved"
                                if n_already else
                                f"{n_lost} could not be found here")))
        self.clear_id += 1
        self.pending = {"clear_id": self.clear_id, "items": items,
                        "room": room, "corridor": corridor}
        return items

    def _apply_pending(self, only_ids=None, remove_ids=None):
        if self.pending is None:
            return
        NAV = self.NAV
        room = self.pending["room"]
        corridor = self.pending["corridor"]
        want = set(only_ids) if only_ids else None
        want_rm = set(remove_ids or ())
        moved_any = False
        self.stats["approved"] += 1

        for item in self.pending["items"]:
            oid = item["id"]
            if want is not None and oid not in want and oid not in want_rm:
                continue
            try:
                obj = NAV._obj_by_id(room, oid, near_seg=corridor)
            except Exception:
                obj = None
            if obj is None:
                continue
            cur = (float(obj["position"]["x"]), float(obj["position"]["y"]))

            if oid in want_rm:
                if not self.args.allow_remove:
                    self.event("note", text=f"removal disabled: {item['uid']}")
                    continue
                try:
                    n = NAV.remove_object_with_supported(self.stage, room, obj)
                except Exception as e:
                    self.event("note", text=f"remove failed: {e}")
                    continue
                if n > 0:
                    self.stats["removed"] += n
                    moved_any = True
                    self.cleared_uids.add(item["uid"])
                    self.event("removed", uid=item["uid"], n=int(n))
                continue

            if not item.get("movable") or not item.get("to"):
                continue
            spot = (item["to"][0], item["to"][1])
            try:
                ok = NAV.relocate_object(self.stage, room, obj, spot)
            except Exception as e:
                self.event("note", text=f"move failed: {e}")
                continue
            if ok:
                moved_any = True
                self.stats["moved"] += 1
                self.undo_stack.append({"room": room, "id": oid,
                                        "uid": item["uid"], "xy": cur})
                self.tried_spots.setdefault(item["uid"], []).append(cur)
                self.tried_spots[item["uid"]].append(tuple(item["to"]))
                self.event("moved", uid=item["uid"], name=item["name"],
                           **{"from": item["from"], "to": item["to"]})

        self.pending = None
        if moved_any:
            before = self._reach_metric()
            self._rebuild_grid()
            after = self._reach_metric()
            self.clear_rounds += 1
            if after is not None and before is not None and after >= before - 0.05:
                self.futile_rounds += 1
                self.event("note",
                           text=f"that made no difference "
                                f"({self.futile_rounds} in a row)")
            else:
                self.futile_rounds = 0
            if self.futile_rounds >= 2:
                self.event("blocked", reason="moving things is not helping")
                self.mode = "BLOCKED"
                return
            if self.clear_rounds >= self.max_clear_rounds:
                self.event("blocked",
                           reason=f"gave up after {self.clear_rounds} attempts")
                self.mode = "BLOCKED"
                return
            self.mode = "PLAN"
        else:
            self.event("note", text="nothing could be moved")
            self.mode = "BLOCKED"

    def _undo(self):
        if not self.undo_stack:
            self.event("note", text="nothing to undo")
            return
        NAV = self.NAV
        last = self.undo_stack.pop()
        try:
            obj = NAV._obj_by_id(last["room"], last["id"])
        except Exception:
            obj = None
        if obj is None:
            self.event("note", text=f"cannot undo {last['uid']}")
            return
        try:
            ok = NAV.relocate_object(self.stage, last["room"], obj,
                                     (last["xy"][0], last["xy"][1]))
        except Exception as e:
            self.event("note", text=f"undo failed: {e}")
            return
        if ok:
            self.stats["undone"] += 1
            self.event("undone", uid=last["uid"], to=list(last["xy"]))
            self._rebuild_grid()
            if self.mode in ("FOLLOW", "PLAN"):
                self.mode = "PLAN"

    def _rebuild_grid(self):
        NAV = self.NAV
        self.grid = NAV.OccupancyGrid(self.placed_rooms, self.carve_specs,
                                      self.exit_door)
        self._open_connecting_doors()
        self.progress_xy = None
        self.publish_scene()

    def _check_fall(self, pose, now):
        NAV = self.NAV
        if not getattr(NAV, "ENABLE_FALL_RECOVERY", True):
            return False
        if self.mode in ("WARMUP", "IDLE", "ARRIVED"):
            return False
        try:
            z = float(self.h1.robot.get_world_pose()[0][2])
        except Exception:
            return False
        fall_z = getattr(NAV, "FALL_Z", 0.6)
        if z >= fall_z:
            self.last_upright_xy = (pose[0], pose[1])
            self.t_fall_ref = None
            return False
        if self.t_fall_ref is None:
            self.t_fall_ref = now
            return False
        if now - self.t_fall_ref < getattr(NAV, "FALL_HOLD_S", 1.0):
            return False

        max_rec = getattr(NAV, "MAX_FALL_RECOVERIES", 6)
        if self.fall_recoveries >= max_rec:
            self.commander.stop()
            self.mode = "BLOCKED"
            self.event("note", text="too many falls; stopped")
            return True
        self.fall_recoveries += 1
        spot = self.last_upright_xy or (pose[0], pose[1])
        self.commander.stop()
        try:
            import numpy as np
            self.h1.robot.set_world_pose(
                position=np.array([spot[0], spot[1],
                                   getattr(NAV, "FALL_RECOVER_Z", 1.05)],
                                  dtype=float),
                orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
            for setter in ("set_linear_velocity", "set_angular_velocity"):
                try:
                    getattr(self.h1.robot, setter)(np.zeros(3))
                except Exception:
                    pass
        except Exception as e:
            print(f"[ui] fall recovery failed ({e})")
        self.event("fall", n=self.fall_recoveries, x=spot[0], y=spot[1])
        self.t_fall_ref = None
        self.t_start = now
        self.progress_xy = None
        if self.mode in ("CLEAR", "AWAIT"):
            self.resume_after_warmup = self.mode
        elif self.user_points:
            self.falls_since_clear += 1
            if self.falls_since_clear >= DRAWN_FALLS_BEFORE_CLEAR:
                self.falls_since_clear = 0
                self.resume_after_warmup = "CLEAR"
                print(f"[nav] drawn route knocked the robot over "
                      f"{DRAWN_FALLS_BEFORE_CLEAR}x near "
                      f"({spot[0]:.2f}, {spot[1]:.2f}) -> CLEAR")
                self.event("blocked", reason="knocked over by something "
                                             "in the way")
        self.mode = "WARMUP"
        return True

    def step_logic(self, pose, now):
        NAV = self.NAV
        x, y, yaw = pose
        self.last_pose = pose

        if self.mode == "WARMUP":
            self.commander.stop()
            if now - self.t_start >= getattr(NAV, "WARMUP_SECONDS", 2.0):
                if self.resume_after_warmup:
                    self.mode = self.resume_after_warmup
                    self.resume_after_warmup = None
                elif self.goal_xy is None:
                    self.mode = "IDLE"
                else:
                    self.mode = "PLAN"
            return

        if self.mode in ("IDLE", "ARRIVED", "BLOCKED", "AWAIT"):
            self.commander.stop()
            return

        if self.mode == "PLAN":
            if self.goal_xy is None:
                self.mode = "IDLE"
                return
            if self.user_points:
                rest = self._remaining_user_points(pose)
                if len(rest) >= 2:
                    self.path = rest
                    self.follower = NAV.PathFollower(list(rest))
                    self.mode = "FOLLOW"
                    self.t_follow_start = now
                    self.sim_follow_start = self.sim_t
                    self.drawn_best_d = None
                    self.t_last_replan = now
                    return
                self.user_points = None
            if not self.chain:
                self._build_chain(pose, self.goal_xy)
            sg = self._subgoal()
            try:
                path = self._plan_leg(pose, sg)
            except Exception as e:
                print(f"[ui] plan failed: {e}")
                path = None
            if path is None:
                if now - self.t_reject < 3.0:
                    self.mode = "BLOCKED"
                    self.event("blocked", reason="no path after rejection")
                    return
                print(f"[nav] no navigable path to {sg['desc']} within "
                      f"room {sg['room_idx'] + 1} -> CLEAR")
                self.event("blocked", reason=f"no path to {sg['desc']}")
                self.mode = "CLEAR"
                return
            self.path = list(path)
            self.follower = NAV.PathFollower(list(path))
            self.mode = "FOLLOW"
            self.t_follow_start = now
            self.sim_follow_start = self.sim_t
            self.t_last_replan = now
            if self.progress_xy is None:
                self._reset_progress(pose)
            return

        if self.mode == "FOLLOW":
            if self.follower is None:
                self.mode = "PLAN"
                return
            if self.user_points and not self.crossing:
                hit = self._drawn_blocked_ahead(pose)
                if hit is not None:
                    if self._repair_drawn(pose, hit):
                        return
                    self.commander.stop()
                    print(f"[nav] drawn route runs into something at "
                          f"({hit[0]:.2f}, {hit[1]:.2f}) -> CLEAR")
                    self.event("blocked", reason="obstacle on the drawn route")
                    self.mode = "CLEAR"
                    return
            sg = self._subgoal()
            cen = sg.get("center") if sg else None
            nrm = sg.get("out_normal") if sg else None

            if (cen is not None and not self.user_points
                    and math.hypot(cen[0] - x, cen[1] - y)
                    <= NAV.DOOR_APPROACH + NAV.DOOR_LATCH_MARGIN):
                if not self.crossing:
                    self.cross_phase = "CENTER"
                self.crossing = True

            if self.crossing and cen is not None and nrm is not None:
                vx, vy, yaw_rate, reached, phase = NAV.door_cross_square(
                    x, y, yaw, cen, nrm, sg["xy"], self.cross_phase or "CENTER")
                if phase != self.cross_phase:
                    print(f"[cross] {sg['desc']}: {self.cross_phase} -> {phase}")
                    self.cross_phase = phase
            else:
                vx, vy, yaw_rate, reached = self.follower.command(x, y, yaw)
            self.commander.set(vx, vy, yaw_rate)

            if reached:
                if sg is not None and sg["kind"] == "doorway":
                    print(f"[nav] passed through {sg['desc']}")
                    self.event("note", text=f"passed {sg['desc']}")
                    self.sub_i += 1
                    self.crossing = False
                    self.cross_phase = None
                    self._reset_clearing()
                    self.progress_xy = self.progress_yaw = None
                    self.mode = "PLAN"
                    return
                self.commander.stop()
                self.mode = "ARRIVED"
                self.stats["arrived"] += 1
                self.user_points = None
                self.event("arrived", x=round(x, 2), y=round(y, 2))
                return

            if (not self.user_points and not self.crossing
                    and now - self.t_last_replan >=
                    getattr(NAV, "REPLAN_SECONDS", 3.0)):
                self.mode = "PLAN"
                return

            moved = (self.progress_xy is None or
                     math.hypot(x - self.progress_xy[0], y - self.progress_xy[1])
                     > getattr(NAV, "STUCK_MOVE_EPS", 0.12))
            turned = (self.progress_yaw is None or
                      abs(NAV._wrap(yaw - self.progress_yaw))
                      > getattr(NAV, "STUCK_TURN_EPS", 0.25))
            if moved or turned:
                self.progress_xy = (pose[0], pose[1])
                self.progress_yaw = pose[2]
                if not self.user_points:
                    self.t_progress_ref = _now()
                    self.sim_progress_ref = self.sim_t
                    return

            if self.user_points:
                rest = self._drawn_remaining(pose)
                eps = getattr(NAV, "STUCK_MOVE_EPS", 0.08)
                if rest is not None and (self.drawn_best_d is None
                                         or rest < self.drawn_best_d - eps):
                    self.drawn_best_d = rest
                    self.sim_progress_ref = self.sim_t
                if vx <= 0.05:
                    self.sim_progress_ref = self.sim_t
                grace = (not self.crossing
                         and self.sim_t - self.sim_follow_start
                         >= DRAWN_GRACE_SIM_SECONDS)
                starved = (self.sim_t - self.sim_progress_ref
                           >= DRAWN_STUCK_SIM_SECONDS)
            else:
                grace = (not self.crossing
                         and now - self.t_follow_start >= getattr(
                             NAV, "FOLLOW_GRACE_SECONDS", 4.0))
                starved = (now - self.t_progress_ref >= getattr(
                    NAV, "STUCK_SECONDS", 4.0))
            commanded = (vx > 0.05 if self.user_points
                         else (vx > 0.05 or abs(yaw_rate) > 0.05))
            if grace and commanded and starved:
                if self.user_points:
                    print(f"[nav] drawn route jammed at ({x:.2f}, {y:.2f}) "
                          f"after {self.sim_t - self.sim_progress_ref:.1f} s "
                          f"of simulated walking -> CLEAR")
                else:
                    print(f"[nav] no progress at ({x:.2f}, {y:.2f}) -> CLEAR")
                self.event("blocked", reason="no progress")
                self.crossing = False
                self.mode = "CLEAR"
            return

        if self.mode == "CLEAR":
            self.commander.stop()
            if self.vlm_future is None:
                if not self._start_vlm(pose):
                    return
                return
            if not self.vlm_future.done():
                return
            items = self._collect_proposal()
            if not items and self.user_points:
                if self._drawn_blocked_ahead(pose) is None:
                    print("[nav] nothing to clear and the line ahead is "
                          "free -- resuming the drawn route")
                    self.event("note", text="false alarm; resuming")
                    self.drawn_best_d = None
                    self.sim_follow_start = self.sim_t
                    self._reset_progress(pose)
                    self.mode = "PLAN"
                    return
            if not items:
                f = getattr(self, "last_filter", None) or {}
                self.event("blocked", reason=(
                    "nothing new to move (model repeated "
                    f"{f['already']} already-moved object(s))"
                    if f.get("already") else "nothing identified to move"))
                self.mode = "BLOCKED"
                return
            movable = [i for i in items if i["movable"]]
            self.event("vlm_done", n=len(items), movable=len(movable))
            if self.autonomy == P.AUTO:
                rm = ([i["id"] for i in items if not i["movable"]]
                      if self.args.allow_remove else None)
                self._apply_pending(remove_ids=rm)
            else:
                self.srv.publish(P.msg(
                    P.PROPOSAL, clear_id=self.pending["clear_id"],
                    items=[{k: v for k, v in it.items()
                            if k in ("id", "uid", "name", "reason", "from",
                                     "to", "movable", "removal")}
                           for it in items],
                    manual=(self.autonomy == P.MANUAL),
                    allow_remove=bool(self.args.allow_remove)))
                self.mode = "AWAIT"
            return

    def _drawn_corridor_mask(self, samples, tol):
        import numpy as np
        g = self.grid
        mask = np.zeros((g.ny, g.nx), dtype=bool)
        rad = max(1, int(math.ceil(tol / float(g.res))))
        for x, y in samples:
            c0, r0 = g.w2c(x, y)
            for dr in range(-rad, rad + 1):
                r = r0 + dr
                if not (0 <= r < g.ny):
                    continue
                for dc in range(-rad, rad + 1):
                    if dc * dc + dr * dr > rad * rad:
                        continue
                    c = c0 + dc
                    if 0 <= c < g.nx:
                        mask[r, c] = True
        return mask

    def _repair_drawn(self, pose, hit):
        NAV = self.NAV
        g = self.grid
        pts = list(self.user_points or [])
        if g is None or not pts:
            return False
        best, bd = 0, float("inf")
        for i, q in enumerate(pts):
            d = math.hypot(q[0] - pose[0], q[1] - pose[1])
            if d < bd:
                best, bd = i, d
        rest = pts[best:]
        d_hit = math.hypot(hit[0] - pose[0], hit[1] - pose[1])
        target_i, acc, prev = None, 0.0, (pose[0], pose[1])
        for i, q in enumerate(rest):
            acc += math.hypot(q[0] - prev[0], q[1] - prev[1])
            prev = q
            if acc > DRAWN_REPAIR_SPAN:
                break
            if math.hypot(q[0] - pose[0], q[1] - pose[1]) <= d_hit:
                continue
            c, r = g.w2c(q[0], q[1])
            if 0 <= r < g.ny and 0 <= c < g.nx and not g.occ[r, c]:
                target_i = i
                break
        if target_i is None:
            return False
        samples = [(pose[0], pose[1])] + list(rest[:target_i + 1])
        mask = self._drawn_corridor_mask(samples, DRAWN_CORRIDOR_TOL)
        try:
            leg = g.astar((pose[0], pose[1]), rest[target_i],
                          allowed_mask=mask)
        except Exception as e:
            print(f"[nav] route repair failed: {e}")
            return False
        if not leg or len(leg) < 2:
            return False
        self.user_points = list(leg) + list(rest[target_i + 1:])
        self.path = list(self.user_points)
        self.follower = NAV.PathFollower(list(self.user_points))
        self.drawn_best_d = None
        self.sim_follow_start = self.sim_t
        self._reset_progress(pose)
        print(f"[nav] nudged the drawn route round ({hit[0]:.2f}, {hit[1]:.2f})"
              f" within {DRAWN_CORRIDOR_TOL:.2f} m of the line")
        self.event("note", text="route nudged around an obstacle")
        return True

    def _drawn_blocked_ahead(self, pose):
        g = self.grid
        pts = self.user_points or []
        if g is None or not pts:
            return None
        best, bd = 0, float("inf")
        for i, q in enumerate(pts):
            d = math.hypot(q[0] - pose[0], q[1] - pose[1])
            if d < bd:
                best, bd = i, d
        line = [(pose[0], pose[1])] + list(pts[best:])
        step = 0.5 * float(getattr(g, "res", 0.1) or 0.1)
        walked = 0.0
        for a, b in zip(line, line[1:]):
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg <= 1e-9:
                continue
            n = max(1, int(seg / step))
            for k in range(1, n + 1):
                t = k / n
                at = walked + seg * t
                if at < DRAWN_LOOKAHEAD_SKIP:
                    continue
                if at > DRAWN_LOOKAHEAD_M:
                    return None
                x = a[0] + (b[0] - a[0]) * t
                y = a[1] + (b[1] - a[1]) * t
                try:
                    c, r = g.w2c(x, y)
                except Exception:
                    return None
                if not (0 <= r < g.ny and 0 <= c < g.nx):
                    return None
                if g.occ[r, c]:
                    return (x, y)
            walked += seg
        return None

    def _drawn_remaining(self, pose):
        pts = self.user_points or []
        if not pts:
            return None
        best, bd = 0, float("inf")
        for i, q in enumerate(pts):
            d = math.hypot(q[0] - pose[0], q[1] - pose[1])
            if d < bd:
                best, bd = i, d
        rest = bd
        for a, b in zip(pts[best:], pts[best + 1:]):
            rest += math.hypot(b[0] - a[0], b[1] - a[1])
        return rest

    def _remaining_user_points(self, pose):
        pts = self.user_points or []
        if not pts:
            return []
        best, bd = 0, float("inf")
        for i, p in enumerate(pts):
            d = math.hypot(p[0] - pose[0], p[1] - pose[1])
            if d < bd:
                best, bd = i, d
        return pts[best:] if best < len(pts) - 1 else pts[-2:]

    def _move_topdown(self, pose):
        if self._top_translate is None:
            return
        try:
            from pxr import Gf
            if self.view == "overview":
                cx, cy, _ = self._scene_center_and_span()
                self._set_cam(cx, cy, self._overview_height(), 0.0, 0.0)
            elif self.view == "top":
                self._set_cam(pose[0], pose[1], self.top_h, 0.0, 0.0)
            else:
                yaw = pose[2]
                if self._cam_yaw is None:
                    self._cam_yaw = yaw
                else:
                    d = self.NAV._wrap(yaw - self._cam_yaw)
                    self._cam_yaw = self.NAV._wrap(self._cam_yaw + 0.15 * d)
                cy_ = self._cam_yaw
                x = pose[0] - math.cos(cy_) * self.chase_back
                y = pose[1] - math.sin(cy_) * self.chase_back
                self._set_cam(x, y, self.chase_h,
                              math.degrees(cy_) - 90.0, 90.0 - self.chase_pitch)
        except Exception as e:
            if not self._cam_warned:
                self._cam_warned = True
                print(f"[ui] third-person camera move failed: {e!r}")

    def _set_cam(self, x, y, z, rot_z_deg, rot_x_deg):
        from pxr import Gf
        self._top_translate.Set(Gf.Vec3d(float(x), float(y), float(z)))
        if self._top_rot_z is not None:
            self._top_rot_z.Set(float(rot_z_deg))
        if self._top_rot_x is not None:
            self._top_rot_x.Set(float(rot_x_deg))

    def run(self):
        NAV = self.NAV
        try:
            while self.sim_app.is_running():
                self.world.step(render=True)
                if not (self.world.is_playing() and self.cam_ready):
                    continue
                try:
                    pos, ori = self.h1.robot.get_world_pose()
                    pose = (float(pos[0]), float(pos[1]),
                            math.radians(NAV.B.quat_to_yaw_degrees(ori)))
                except Exception:
                    continue
                now = _now()

                self.handle_commands(pose)
                if self._check_fall(pose, now):
                    continue
                self.step_logic(pose, now)
                self._move_topdown(pose)

                if now - self.t_last_state >= 1.0 / STATE_HZ:
                    self.t_last_state = now
                    self.publish_state(pose)
                if now - self.t_last_frame >= 1.0 / FRAME_HZ:
                    self.t_last_frame = now
                    self.publish_frames()

                self._loop_n += 1
                self.sim_t += getattr(NAV, "RENDERING_DT", 8 / 200)
                if self._loop_n % 50 == 0:
                    dt = time.time() - self._loop_t0
                    if dt > 0:
                        hz = 50.0 / dt
                        print(f"[ui] sim {hz:4.1f} loops/s "
                              f"({hz * 8 / 200.0:.2f}x real time)")
                    self._loop_t0 = time.time()
        except KeyboardInterrupt:
            print("\n[ui] interrupted")
        finally:
            self.shutdown()

    def shutdown(self):
        try:
            self.srv.publish(P.msg(P.BYE, reason="bridge shutting down"))
        except Exception:
            pass
        print(f"[ui] stats: {self.stats}")
        for fn in (lambda: self.pool.shutdown(wait=False),
                   lambda: self.frame_pool.shutdown(wait=False),
                   self.rec.close, self.srv.stop):
            try:
                fn()
            except Exception:
                pass
        try:
            self.sim_app.close()
        except Exception:
            pass
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os._exit(0)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("room_json_paths", nargs="+",
                    help="Layout JSONs to chain (first = spawn room).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--autonomy", default=P.PROPOSED, choices=P.AUTONOMY_LEVELS,
                    help="starting autonomy level (the study's IV)")
    ap.add_argument("--record", default=None,
                    help="write a JSONL session recording here (for replay.py)")
    ap.add_argument("--headless", action="store_true",
                    help="run Isaac Sim without its desktop window -- the "
                         "interface is in the browser, and the unwatched "
                         "viewport costs a full render pass per frame")
    ap.add_argument("--spawn", default=None, metavar="X,Y",
                    help="put the robot here at startup instead of the "
                         "layout's own spawn point, e.g. --spawn 4.3,16.0 "
                         "to begin a trial already inside the last room")
    ap.add_argument("--drawn-tolerance", type=float, default=None,
                    help="how far off a hand-drawn line the robot may stray "
                         "to get round an obstacle before asking the VLM "
                         "(0 makes the route strictly literal)")
    ap.add_argument("--drawn-lookahead", type=float, default=None,
                    help="metres of a hand-drawn route to test for obstacles "
                         "ahead of the robot (0 disables, so the robot only "
                         "stops when it physically jams)")
    ap.add_argument("--max-clear-rounds", type=int, default=6,
                    help="how many clearing attempts per leg before giving "
                         "up; run_nav has no cap and relies on its 1200s "
                         "timeout instead (default %(default)s)")
    ap.add_argument("--tunnel-doors", action="store_true",
                    help="force connecting doorways open in the grid; only "
                         "needed if you plan across rooms instead of using "
                         "the door-to-door legs run_nav uses")
    ap.add_argument("--view", choices=("top", "follow", "overview"),
                    default="top",
                    help="third-person framing at startup: top-down (default), "
                         "follow = chase camera behind the robot, or overview")
    ap.add_argument("--chase-back", type=float, default=CHASE_BACK,
                    help="metres the chase camera sits behind the robot")
    ap.add_argument("--chase-height", type=float, default=CHASE_HEIGHT,
                    help="metres the chase camera sits above the floor")
    ap.add_argument("--chase-pitch", type=float, default=CHASE_PITCH,
                    help="degrees the chase camera looks below the horizon")
    ap.add_argument("--topdown-height", type=float, default=TOPDOWN_HEIGHT,
                    help="metres above the floor when following the robot "
                         "(lower = closer in; default %(default)s)")
    ap.add_argument("--allow-remove", action="store_true",
                    help="permit removing an object that has nowhere to go")
    ap.add_argument("--base-module", default="scene_7_7",
                    help="SAGE_BASE_MODULE scene builder")
    ap.add_argument("--nav-module", default="navigation_7_7_withobjectremoval",
                    help="navigator module to import as a library")
    return ap.parse_args(argv)


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass
    args = parse_args()
    if args.drawn_tolerance is not None:
        global DRAWN_CORRIDOR_TOL
        DRAWN_CORRIDOR_TOL = max(0.0, float(args.drawn_tolerance))
        print(f"[ui] drawn-route tolerance: {DRAWN_CORRIDOR_TOL:.2f} m")
    if args.drawn_lookahead is not None:
        global DRAWN_LOOKAHEAD_M
        DRAWN_LOOKAHEAD_M = max(0.0, float(args.drawn_lookahead))
        print(f"[ui] drawn-route lookahead: {DRAWN_LOOKAHEAD_M:.2f} m"
              if DRAWN_LOOKAHEAD_M > 0 else
              "[ui] drawn-route lookahead disabled (jam detection only)")
    bridge = Bridge(args)
    bridge.build()
    bridge.run()


if __name__ == "__main__":
    main()
