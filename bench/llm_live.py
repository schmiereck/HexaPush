"""A real LLM steers a live run (ProveNet wiki/20 13.37): the order in plain words, the LLM thinks, then live_fsm starts with its commands.

    python -m bench.llm_live --model qwen3:4b-instruct --out talk.jsonl "Bring the red can to goal A." -- python robot/live_fsm.py --profile robot_v5 ...

Several orders in one call are one session ("Find the red can." "Bring it to goal A."). Everything after -- is the live_fsm call as usual, without --command; the commands and --command-port are added. If the order cannot be
done, the robot never starts. At every stand the LLM gets what the robot itself reports, never the overhead camera. The model runs on
this computer (Ollama), nothing leaves it. STOP by somebody else ends the talk, the LLM does not start the robot again.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from itertools import chain

from bench.llm_dry import Session, ollama, unload
from bench.llm_link import GONE, LiveRobot


def drive(orders, ask, launch, port: int, note=lambda **k: None) -> list[dict]:
    """One session: orders (a text or several, one after the other) to the same run; the robot keeps what it knows, the LLM gets one line
    about each order before. Ends with the last order or with the run. note(**what) writes everything down as it happens."""
    def asked(talk) -> str:
        note(robot=talk[-1]["content"])
        t = time.perf_counter()
        said = ask(talk)
        note(llm=said, seconds=round(time.perf_counter() - t, 1))
        return said

    def start(commands):
        note(start=commands)
        return launch([x for c in commands for x in ("--command", c)] + ["--command-port", str(port)])
    robot, results = LiveRobot(f"http://127.0.0.1:{port}", start), []
    session = Session(robot, asked, lambda text: note(tell=text))
    try:
        for order in [orders] if isinstance(orders, str) else orders:
            note(order=order)
            if robot.over():                                # while nobody gave an order: the LLM need not think about this one
                results.append(dict(end=GONE[0], say=f"I have not started this order: {GONE[0]}.", sent=[], found=[], turns=0, started=True, episode=robot.episode))
                note(result=results[-1])
                break
            r = session.order(order)
            results.append(dict(end=r["end"], say=r["say"], sent=r["sent"], found=r["found"], turns=r["turns"], started=robot.run is not None,
                                episode=robot.episode))
            note(result=results[-1])
            if robot.over() or r["end"] in GONE:
                break
    finally:
        robot.end()
    if robot.run is not None and hasattr(robot.run, "wait"):
        robot.run.wait()                                # it still writes its episode
    return results


WAIT_SEC = 900                  # a human gives the next order; the 300 s of live_fsm were too short (wiki/20 13.57)


def live_call(call: list[str], error) -> list[str]:
    """The call of live_fsm as it was typed, with the time to wait for an order. error(text) is called if it brings commands of its own."""
    named = [x.split("=")[0] for x in call if x.startswith("--command")]
    if any(x != "--command-wait" for x in named):
        error("the commands come from the LLM: leave --command, --commands and --command-port out")
    return call if named else [*call, "--command-wait", str(WAIT_SEC)]


def typed():
    """Orders from the keyboard, until an empty line."""
    while text := input("Order (empty = end): ").strip():
        yield text


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit("the live_fsm call is missing: ... \"order\" -- python robot/live_fsm.py --profile robot_v5 ...")
    own, call = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("orders", nargs="+", help="one after the other in the same run; - = go on with orders from the keyboard")
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--port", type=int, default=5570)
    ap.add_argument("--out", required=True, help="the whole talk, one JSON per line, added to the file")
    a = ap.parse_args(own)
    call = live_call(call, ap.error)
    with open(a.out, "a", encoding="utf-8") as f:
        def note(**what) -> None:
            print(json.dumps(dict(t=round(time.time(), 1), **what), ensure_ascii=False), file=f, flush=True)
            print("[llm_live]", *(f"{k}: {v}" for k, v in what.items()), flush=True)
        note(orders=a.orders, model=a.model, call=call)
        try:
            drive(chain(*(typed() if o == "-" else [o] for o in a.orders)), ollama(a.model, a.url), lambda extra: subprocess.Popen(call + extra), a.port, note)
        finally:
            unload(a.model, a.url)


if __name__ == "__main__":
    main()
