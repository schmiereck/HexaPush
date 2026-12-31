"""CommandLink: lets someone outside (test session, later an LLM) look at a run and send the next commands once the robot stands:
after FAILED or when all commands are done.

    GET  /status    {"state": "running|waiting", ...}: what the robot itself believes, never the overhead camera;
                    no answer at all = the run has ended. "act" = action sent to the robot in "step", "gyro" = turned
                    angle in deg (left positive) at the picture of that step, so BEFORE "act"; null without a gyro pose
    POST /command   {"commands": ["<...>", ...]}  only while waiting (else 409); 400 + text for a bad sentence
                    exception: {"commands": ["<STOP _ _ _>"]} works while the robot is running; it stands, then waits
                    nothing else: a pose or can positions from outside are refused (400)
    POST /ask       {"question": "<... ?>"} -> {"answer": ["<...>", ...]}  at any time, from the last status: nothing moves, the
                    commands stay as they are. IS = on the own map, SEEN = in the picture now, <FAILED not_found ..> = knows of none
    POST /end       stop waiting, the run ends as it would without the link

Local machine only. The sender always counts as `llm` (wiki/20 §5 rule 1), it cannot choose its origin.
The HTTP thread only passes messages on; everything that touches the CommandStack happens in the thread calling wait().
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from robot.language.describe import answer
from robot.language.grammar import GrammarError, parse
from robot.language.world import world_from_status

ORIGIN = "llm"
ANSWER_SEC = 10.0


def plain(x):
    """JSON without NaN and numpy types."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, float):
        return round(x, 4) if math.isfinite(x) else None
    return x


def _is_stop(text: str) -> bool:
    try:
        return parse(text).get("action") == "STOP"
    except GrammarError:
        return False


class CommandLink:
    def __init__(self, port: int, wait_sec: float = 300.0):
        self.wait_sec = float(wait_sec)
        self._status: dict = {"state": "running"}
        self._waiting = False
        self.ended = False                  # /end came in: nobody wants the run to go on
        self._stop = threading.Event()
        self._deadline = 0.0
        self._box: queue.Queue = queue.Queue()
        link = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, body: dict) -> None:
                data = json.dumps(plain(body)).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(*((200, link.status()) if self.path == "/status" else (404, {"error": "GET /status"})))

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/end":
                    return self._send(*link._ask(None))
                if self.path == "/ask":
                    return self._send(*link.ask(raw))
                if self.path != "/command":
                    return self._send(404, {"error": "POST /command, /ask or /end"})
                try:
                    body = json.loads(raw.decode("utf-8"))
                    cmds = body["commands"]
                    if set(body) != {"commands"}:
                        return self._send(400, {"error": "only commands: the robot takes no pose and no cans from outside"})
                    if not isinstance(cmds, list) or not cmds or not all(isinstance(c, str) for c in cmds):
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    return self._send(400, {"error": 'body must be {"commands": ["<...>", ...]}'})
                self._send(*link._ask(cmds))

            def log_message(self, *_):
                pass

        self._srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self._srv.daemon_threads = True
        self.port = self._srv.server_address[1]
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def publish(self, **status) -> None:
        self._status = status

    def status(self) -> dict:
        s = dict(self._status, state="waiting" if self._waiting else self._status.get("state", "running"))
        if self._waiting:
            s["wait_left_s"] = max(0.0, self._deadline - time.monotonic())
        return s

    def ask(self, raw: bytes) -> tuple[int, dict]:
        """HTTP thread. Reads only what was published, never the stack."""
        s = self._status
        try:
            q = json.loads(raw.decode("utf-8"))["question"]
            if not isinstance(q, str):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return 400, {"error": 'body must be {"question": "<... ?>"}'}
        if "cans" not in s:
            return 409, {"error": "no picture yet"}
        try:
            return 200, {"answer": answer(q, world_from_status(s))}
        except ValueError as e:                             # GrammarError, MeaningError
            return 400, {"error": f"{type(e).__name__}: {e}"}

    def _ask(self, cmds: list[str] | None) -> tuple[int, dict]:
        """HTTP thread: hand the message over and wait for the answer of the thread in wait()."""
        if not self._waiting:
            if cmds is not None and len(cmds) == 1 and _is_stop(cmds[0]):
                self._stop.set()
                return 200, {"ok": True, "state": "stopping"}
            return 409, {"error": "not waiting for a command", "state": self.status()["state"]}
        reply: queue.Queue = queue.Queue()
        self._box.put((cmds, reply))
        try:
            return reply.get(timeout=ANSWER_SEC)
        except queue.Empty:
            return 409, {"error": "the run went on or ended before the message was read"}

    def stop_asked(self) -> bool:
        """True once after a STOP came in."""
        was, _ = self._stop.is_set(), self._stop.clear()
        return was

    def wait(self, accept, idle=None, sec: float | None = None) -> bool:
        """Block until accept(commands) took a sequence (True) or /end or the time limit came (False).

        accept raises ValueError for a bad sentence: the sender gets the text and may try again.
        idle() runs about 20 times a second (window, stop key). sec: other time limit for this one time."""
        self._refuse_late()
        self._stop.clear()
        self._deadline = time.monotonic() + (self.wait_sec if sec is None else float(sec))
        self._waiting = True
        try:
            while time.monotonic() < self._deadline:
                if idle is not None:
                    idle()
                try:
                    cmds, reply = self._box.get(timeout=0.05)
                except queue.Empty:
                    continue
                if cmds is None:
                    self.ended = True
                    reply.put((200, {"ok": True, "state": "ended"}))
                    return False
                try:
                    accept(cmds)
                except ValueError as e:
                    reply.put((400, {"error": f"{type(e).__name__}: {e}"}))
                    continue
                reply.put((200, {"ok": True, "state": "running"}))
                return True
            return False
        finally:
            self._waiting = False
            self._refuse_late()

    def _refuse_late(self) -> None:
        """A message nobody read in time must not start the robot later."""
        while not self._box.empty():
            self._box.get()[1].put((409, {"error": "not waiting for a command"}))

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


__all__ = ["CommandLink", "ORIGIN"]
