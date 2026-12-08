
import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

_STICKY = ("hello", "scene", "state", "pov", "topdown", "proposal")


class ControlServer:
    def __init__(self, host="127.0.0.1", port=8777, recorder=None,
                 client_queue_size=256):
        self.host = host
        self.port = port
        self.commands = queue.Queue()
        self.recorder = recorder
        self._clients = []
        self._clients_lock = threading.Lock()
        self._sticky = {}
        self._sticky_lock = threading.Lock()
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._qsize = client_queue_size
        self._httpd = None
        self._thread = None

    def publish(self, obj):
        with self._seq_lock:
            self._seq += 1
            obj = dict(obj)
            obj["seq"] = self._seq
            obj.setdefault("t", round(time.time(), 3))

        if obj.get("type") in _STICKY:
            with self._sticky_lock:
                self._sticky[obj["type"]] = obj

        if self.recorder is not None:
            self.recorder.record(obj)

        payload = json.dumps(obj, separators=(",", ":"))
        with self._clients_lock:
            dead = []
            for q in self._clients:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    try:
                        while True:
                            q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        q.put_nowait(payload)
                    except queue.Full:
                        dead.append(q)
            for q in dead:
                try:
                    self._clients.remove(q)
                except ValueError:
                    pass

    def clear_sticky(self, *types):
        with self._sticky_lock:
            for t in (types or list(self._sticky)):
                self._sticky.pop(t, None)

    def _add_client(self):
        q = queue.Queue(maxsize=self._qsize)
        with self._sticky_lock:
            backlog = [json.dumps(self._sticky[t], separators=(",", ":"))
                       for t in _STICKY if t in self._sticky]
        for p in backlog:
            try:
                q.put_nowait(p)
            except queue.Full:
                break
        with self._clients_lock:
            self._clients.append(q)
        return q

    def _drop_client(self, q):
        with self._clients_lock:
            try:
                self._clients.remove(q)
            except ValueError:
                pass

    @property
    def client_count(self):
        with self._clients_lock:
            return len(self._clients)

    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "SAGE-UI"

            def log_message(self, fmt, *args):
                pass

            def _send(self, code, body=b"", ctype="text/plain; charset=utf-8",
                      extra=None):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _static(self, rel):
                rel = rel.lstrip("/") or "index.html"
                full = os.path.normpath(os.path.join(STATIC_DIR, rel))
                if not full.startswith(STATIC_DIR) or not os.path.isfile(full):
                    self._send(404, b"not found")
                    return
                ext = os.path.splitext(full)[1].lower()
                with open(full, "rb") as fh:
                    body = fh.read()
                self._send(200, body, _CONTENT_TYPES.get(ext,
                                                         "application/octet-stream"))

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._static("index.html")
                elif path == "/health":
                    self._send(200, json.dumps({
                        "ok": True, "clients": server.client_count,
                    }).encode(), "application/json")
                elif path == "/events":
                    self._events()
                else:
                    self._static(path)

            def do_POST(self):
                if self.path.split("?", 1)[0] != "/cmd":
                    self._send(404, b"not found")
                    return
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    raw = self.rfile.read(n) if n else b"{}"
                    cmd = json.loads(raw.decode("utf-8") or "{}")
                except Exception as e:
                    self._send(400, json.dumps({"ok": False,
                                                "error": str(e)}).encode(),
                               "application/json")
                    return
                if not isinstance(cmd, dict) or "type" not in cmd:
                    self._send(400, b'{"ok":false,"error":"no type"}',
                               "application/json")
                    return
                server.commands.put(cmd)
                self._send(200, b'{"ok":true}', "application/json")

            def _events(self):
                q = server._add_client()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    while True:
                        try:
                            payload = q.get(timeout=10.0)
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        self.wfile.write(b"data: ")
                        self.wfile.write(payload.encode("utf-8"))
                        self.wfile.write(b"\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    server._drop_client(q)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        name="sage-ui-http", daemon=True)
        self._thread.start()
        return self

    @property
    def url(self):
        return f"http://{self.host}:{self.port}/"

    def stop(self):
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None

    def drain(self, limit=64):
        out = []
        for _ in range(limit):
            try:
                out.append(self.commands.get_nowait())
            except queue.Empty:
                break
        return out
