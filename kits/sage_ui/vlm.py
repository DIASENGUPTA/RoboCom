
import json
import math


def _extract_json(text):
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1] if "\n" in s else s
        s = s.removeprefix("json").strip()
        if s.endswith("```"):
            s = s[: s.rfind("```")]
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = s.find(opener), s.rfind(closer)
        if 0 <= i < j:
            try:
                return json.loads(s[i:j + 1])
            except Exception:
                continue
    return None


def _normalize(parsed):
    if parsed is None:
        return []
    if isinstance(parsed, dict):
        items = parsed.get("blocking_objects")
        if items is None:
            for key in ("objects", "blockers", "items", "result"):
                if key in parsed:
                    items = parsed[key]
                    break
        if items is None:
            items = [parsed] if ("id" in parsed or "source_id" in parsed) else []
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    out, seen = [], set()
    for e in items:
        if isinstance(e, str):
            oid, reason = e, ""
        elif isinstance(e, dict):
            oid = e.get("id") or e.get("source_id") or e.get("object_id")
            reason = e.get("reason") or e.get("why") or ""
        else:
            continue
        if not oid or oid in seen:
            continue
        seen.add(oid)
        out.append({"id": str(oid), "reason": str(reason)[:400]})
    return out


def call_vlm_with_reasons(NAV, rgba, room, robot_pose, goal_xy, goal_desc,
                          max_tokens=2048, timeout=None):
    system = (
        "You are a robot navigation planner. You receive a first-person camera "
        "image from a humanoid robot and a JSON description of the room it is "
        "in, including floor object positions and a target location it must "
        "reach (target_door). Identify which floor object(s) physically block a "
        "straight, walkable path from the robot to that target and must be "
        "moved aside. Respond with ONLY a JSON object, no prose, no markdown "
        'fences, of the form: {"blocking_objects": [{"id": "<id>", "reason": '
        '"<one short sentence>"}]}. Use the EXACT "id" string from the JSON for '
        "each object. List objects nearest the robot first. Keep each reason "
        "under 15 words. If nothing truly blocks the path, return an empty list."
    )
    try:
        payload = NAV._room_payload(room, robot_pose, goal_xy, goal_desc)
        user_text = (
            "Room JSON:\n" + json.dumps(payload) +
            "\n\nThe attached image is the robot's forward-facing POV. Which "
            "floor object(s) must be relocated to open a walkable path to the "
            "target so the robot can continue?"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + NAV._rgba_to_png_b64(rgba)}},
            ]},
        ]
        litellm = NAV._get_litellm()
        kwargs = dict(
            model=NAV.LLM_MODEL,
            temperature=NAV.LLM_TEMPERATURE,
            max_tokens=max_tokens,
            timeout=timeout if timeout is not None else NAV.LLM_TIMEOUT,
            messages=messages,
        )
        if NAV.LLM_API_KEY:
            kwargs["api_key"] = NAV.LLM_API_KEY
        if NAV.LLM_API_BASE:
            kwargs["api_base"] = NAV.LLM_API_BASE
        resp = litellm.completion(**kwargs)
        content = resp["choices"][0]["message"]["content"]
        items = _normalize(_extract_json(content))
        return items, None
    except Exception as e:
        err = f"{type(e).__name__}: {e}"

    try:
        ids = NAV.call_vlm(rgba, room, robot_pose, goal_xy, goal_desc) or []
        return [{"id": str(i), "reason": ""} for i in ids], err
    except Exception as e2:
        return [], f"{err} | fallback failed: {type(e2).__name__}: {e2}"


def geometric_fallback(NAV, room, robot_xy, goal_xy, max_pick=2):
    try:
        ids = NAV.blocking_from_geometry(room, robot_xy, goal_xy,
                                         max_pick=max_pick) or []
    except Exception:
        return []
    return [{"id": str(i), "reason": "geometric fallback: lies on the "
                                     "straight line to the target"} for i in ids]


def corridor_of(robot_xy, goal_xy):
    return (tuple(robot_xy), tuple(goal_xy))


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
