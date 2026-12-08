
PROTO_VERSION = 1

HELLO = "hello"
SCENE = "scene"
STATE = "state"
POV = "pov"
TOPDOWN = "topdown"
PROPOSAL = "proposal"
EVENT = "event"
BYE = "bye"

SERVER_TYPES = {HELLO, SCENE, STATE, POV, TOPDOWN, PROPOSAL, EVENT, BYE}

SET_GOAL = "set_goal"
SET_PATH = "set_path"
STOP = "stop"
SET_AUTONOMY = "set_autonomy"
APPROVE = "approve"
REJECT = "reject"
UNDO = "undo"
SET_VIEW = "set_view"
PING = "ping"

CLIENT_TYPES = {SET_GOAL, SET_PATH, STOP, SET_AUTONOMY, APPROVE, REJECT,
                UNDO, SET_VIEW, PING}

AUTO = "auto"
PROPOSED = "proposed"
MANUAL = "manual"
AUTONOMY_LEVELS = (AUTO, PROPOSED, MANUAL)

MODES = ("WARMUP", "IDLE", "PLAN", "FOLLOW", "CLEAR", "AWAIT", "ARRIVED",
         "BLOCKED", "DONE")


def msg(type_, **fields):
    if type_ not in SERVER_TYPES:
        raise ValueError(f"unknown server message type: {type_}")
    out = {"type": type_}
    out.update(fields)
    return out


def is_client_cmd(obj):
    return isinstance(obj, dict) and obj.get("type") in CLIENT_TYPES
