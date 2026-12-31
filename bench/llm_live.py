"""A real LLM steers a live run (ProveNet wiki/20 13.37): the order in plain words, the LLM thinks, then live_fsm starts with its commands.

    python -m bench.llm_live --model qwen3:4b-instruct --out talk.jsonl "Bring the red can to goal A." -- python robot/live_fsm.py --profile robot_v5 ...

Everything after -- is the live_fsm call as usual, without --command; the commands and --command-port are added. If the order cannot be
done, the robot never starts. At every stand the LLM gets what the robot itself reports, never the overhead camera. The model runs on
this computer (Ollama), nothing leaves it. STOP by somebody else ends the talk, the LLM does not start the robot again.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from bench.llm_dry import cannot_tell, converse, ollama, unload
from bench.llm_link import LiveRobot


def drive(order: str, ask, launch, port: int, note=lambda **k: None) -> dict:
    """One order. note(**what) writes everything down as it happens."""
    def asked(talk) -> str:
        note(robot=talk[-1]["content"])
        t = time.perf_counter()
        said = ask(talk)
        note(llm=said, seconds=round(time.perf_counter() - t, 1))
        return said

    def start(commands):
        note(start=commands)
        return launch([x for c in commands for x in ("--command", c)] + ["--command-port", str(port)])
    robot = LiveRobot(f"http://127.0.0.1:{port}", start)
    try:
        r = converse(robot, order, asked, lambda text: note(tell=text))
    finally:
        robot.end()
    # Only the last word of a talk that came to its end counts: "I have brought the can" is often written before the robot starts.
    last = next((m["content"] for m in reversed(r["talk"]) if m["role"] == "assistant"), "")
    say = json.loads(last).get("say", "") if r["end"] == "finished" else ""
    if r["end"] == "finished" and r["sent"]:            # written by this program: the LLM likes to say that it touched nothing
        say = " ".join(x for x in (say, r["note"], cannot_tell(r["sent"])) if x)
    out = dict(end=r["end"], say=say, sent=r["sent"], turns=r["turns"], started=robot.run is not None, episode=(robot.last or {}).get("episode"))
    note(result=out)
    if robot.run is not None and hasattr(robot.run, "wait"):
        robot.run.wait()                                # it still writes its episode
    return out


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit("the live_fsm call is missing: ... \"order\" -- python robot/live_fsm.py --profile robot_v5 ...")
    own, call = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("order")
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--port", type=int, default=5570)
    ap.add_argument("--out", required=True, help="the whole talk, one JSON per line, added to the file")
    a = ap.parse_args(own)
    if any(x.startswith("--command") for x in call):
        ap.error("the commands come from the LLM: leave --command, --commands and --command-port out")
    with open(a.out, "a", encoding="utf-8") as f:
        def note(**what) -> None:
            print(json.dumps(dict(t=round(time.time(), 1), **what), ensure_ascii=False), file=f, flush=True)
            print("[llm_live]", *(f"{k}: {v}" for k, v in what.items()), flush=True)
        note(order=a.order, model=a.model, call=call)
        try:
            drive(a.order, ollama(a.model, a.url), lambda extra: subprocess.Popen(call + extra), a.port, note)
        finally:
            unload(a.model, a.url)


if __name__ == "__main__":
    main()
