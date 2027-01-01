"""The side of the LLM: the robot as it can be reached over CommandLink (GET /status, POST /command), in the simulator or live.
Knows nothing but the link. It sends commands only: there is no way here to pass on a pose or can positions of the overhead camera."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from bench.llm_dry import RobotGone
from robot.language.describe import answer, statement
from robot.language.geometry import MeaningError, can_thing
from robot.language.grammar import render
from robot.language.resolver import Refusal, resolve
from robot.language.world import CAN_COLORS, WorldState
from robot.planner.command_link import ORIGIN, STOPPED

GONE = ("the run has ended", "somebody stopped the robot", "the robot does not come to a stand", "the robot does not start")


class LinkRobot:
    def __init__(self, url: str, timeout: float = 600.0):
        self.url, self.timeout, self.seen, self.start = url, timeout, 0, 0
        self.last = self._wait()
        self.seen, self.start, self.fresh = len(self.last["log"]), self.last["index"], True

    def _http(self, path: str, body: dict | None = None) -> tuple[int, dict]:
        q = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(q, timeout=30) as f:
                return f.status, json.load(f)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def _wait(self) -> dict:
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            _, s = self._http("/status")
            if s.get("state") == "waiting":
                return s
            time.sleep(0.05)
        raise TimeoutError("the robot does not come to a stand")

    def status(self) -> dict:
        """The part of /status an LLM needs, in the form of DryRobot. RUNNING and what the robot repaired by itself is left out."""
        s = self.last
        new = [t for _, t in s["log"][self.seen:]]
        reports = [t for t in new if t.startswith(("<DONE ", "<SEEN "))] + ([t for t in new if t.startswith("<FAILED ")][-1:] if s["failed"] else [])
        cans = []
        if s["pose"] is not None and s["failed"] != "pose_unknown":
            w = WorldState(tuple(s["pose"]), {CAN_COLORS.index(c): tuple(xy) for c, xy in s["cans"].items()}, {},
                           None if s["held"] is None else CAN_COLORS.index(s["held"]))
            cans = [render(statement(can_thing(k, xy), w)) for k, xy in sorted(w.cans.items())]
        return dict(reports=reports, failed=None if self.fresh else s["failed"], held=s["held"], cans=cans,
                    done=max(0, s["index"] - self.start))        # below 0: a can was lost and the robot went back to a GRAB of the commands before

    def command(self, texts: list[str]) -> None:
        """Raises MeaningError with the text of the robot for a bad sentence. Comes back when the robot stands again."""
        code, answer = self._http("/command", {"commands": texts})
        if code == 400:
            raise MeaningError(answer.get("error", "bad sentence"))
        if answer.get("error") == STOPPED:
            raise RobotGone(GONE[1])
        if code != 200:
            raise RuntimeError(f"/command: {code} {answer}")
        self.seen, self.start, self.fresh = len(self.last["log"]), self.last["index"], False
        time.sleep(0.1)                     # the link answers just before it stops saying "waiting"
        self.last = self._wait()

    def next_order(self) -> None:
        """What was reported so far belongs to the order before."""
        if self.last is not None:
            self.seen, self.start, self.fresh = len(self.last["log"]), self.last["index"], True

    def ask(self, question: str) -> list[str]:
        """Answered from what the robot knows now, nothing moves. Raises MeaningError for what is no question."""
        code, a = self._http("/ask", {"question": question})
        if code == 400:
            raise MeaningError(a.get("error", "bad question"))
        return a["answer"] if code == 200 else answer(question, WorldState((0.0, 0.0, 0.0), {}))

    def end(self) -> None:
        self._http("/end", {})


def check(texts: list[str]) -> None:
    """What the robot checks when commands come over the link (CommandStack.follow_up), for the first ones, which it is started with."""
    w = WorldState((0.0, 0.0, 0.0), {})
    for text, nxt in zip(texts, [*texts[1:], None]):
        try:
            o = resolve(text, w, ORIGIN, nxt, True)
            w.carried = {"GRAB": o.can, "RELEASE": None}.get(o.action, w.carried)
        except Refusal:                     # not possible now: the robot reports that itself when its turn comes
            pass


class LiveRobot(LinkRobot):
    """A run that does not exist yet: live_fsm drives off with its first commands, so the LLM has to think before the start.
    launch(commands) starts it and returns something with poll() (None = still running), like subprocess.Popen."""

    def __init__(self, url: str, launch, timeout: float = 900.0, boot: float = 240.0):
        self.url, self.launch, self.timeout, self.boot = url, launch, timeout, boot
        self.seen, self.start, self.fresh, self.last, self.run, self.episode = 0, 0, True, None, None, None

    def over(self) -> bool:
        """It was started and has ended."""
        return self.run is not None and self.run.poll() is not None

    def status(self) -> dict:
        return dict(reports=[], failed=None, held=None, cans=[], done=0) if self.last is None else super().status()

    def ask(self, question: str) -> list[str]:
        if self.run is not None:
            try:
                return super().ask(question)
            except OSError:                             # over since the last order
                raise RobotGone(GONE[0]) from None
        return answer(question, WorldState((0.0, 0.0, 0.0), {}))        # not started: it knows of no can, SEARCH has to look

    def command(self, texts: list[str]) -> None:
        if self.run is not None:
            try:
                return super().command(texts)
            except OSError:                             # nobody gave an order for too long, the run is over
                raise RobotGone(GONE[0]) from None
        check(texts)
        self.run, self.fresh = self.launch(texts), False
        self.last = self._wait()

    def _wait(self) -> dict:
        t0, met = time.monotonic(), self.last is not None
        while time.monotonic() - t0 < (self.timeout if met else self.boot):
            if self.run.poll() is not None:
                raise RobotGone(GONE[0])
            try:
                _, s = self._http("/status")
            except OSError:                 # still loading its nets, or just ending
                time.sleep(0.2)
                continue
            if not met:
                met, t0 = True, time.monotonic()
            self.episode = s.get("episode") or self.episode
            if s.get("state") == "waiting":
                if s.get("stopped"):
                    raise RobotGone(GONE[1])
                return s
            time.sleep(0.1)
        raise RobotGone(GONE[2] if met else GONE[3])

    def end(self) -> None:
        if self.run is not None and self.run.poll() is None:
            try:
                super().end()
            except OSError:
                pass
