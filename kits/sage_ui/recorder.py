
import json
import os
import threading
import time


class Recorder:
    def __init__(self, path, meta=None):
        self.path = path
        self._lock = threading.Lock()
        self._fh = None
        self._t0 = time.time()
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        self._fh = open(path, "w", encoding="utf-8")
        header = {"type": "_meta", "wall": 0.0,
                  "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "meta": meta or {}}
        self._write(header)

    def _write(self, obj):
        self._fh.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self._fh.flush()

    def record(self, obj):
        if self._fh is None:
            return
        rec = dict(obj)
        rec["wall"] = round(time.time() - self._t0, 4)
        with self._lock:
            try:
                self._write(rec)
            except Exception:
                pass

    def close(self):
        with self._lock:
            if self._fh is not None:
                try:
                    self._write({"type": "_end", "wall":
                                 round(time.time() - self._t0, 4)})
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None


class NullRecorder:
    def record(self, obj):
        pass

    def close(self):
        pass
