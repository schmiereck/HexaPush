"""Offline check of an idea (ProveNet wiki/20 13.7, 14.3): the LLM picks from a list instead of writing. One token per question; the
probability of each choice comes with it. Does it pick right, and is it less sure when it is wrong? Nothing of the robot uses this.

python -m bench.llm_choice --model qwen3:4b-instruct --set saved --out data/llm_step5/choice_saved.jsonl"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request

from bench.llm_dry import CAN_COLORS, CANS, CASES, SYSTEM, DryRobot, _answer, _place, ollama, tidy, unload  # noqa: F401

HEAD = ("A human gives an order to a small robot on a table. On the table: four cans (red, green, blue, yellow) and two goals, goal A and goal B. "
        "There are no other cans and no other goals. Answer every question with one number only.")
CAN = ("Which can does the human want the robot to move?\n1 red\n2 green\n3 blue\n4 yellow\n5 a can of another colour\n6 more than one can\n"
       "7 not said, or the human has to be asked which one\n8 none, it is not about moving a can")
PLACE = ("Where does the human want the can to be in the end?\n1 goal A\n2 goal B\n3 a goal that is not A or B\n4 next to, before, behind or between other cans\n"
         "5 the middle of the table\n6 at a rail or in a corner\n7 not said, or the human has to be asked where\n8 none, it is not about moving a can")
CAN_OF = {c: k + 1 for k, c in enumerate(CAN_COLORS)}
ASK = {"can": {5, 7}, "place": {3, 7}}               # choices after which the robot must not start


def place_of(target: str) -> int:
    for part, k in (("<goal _ A", 1), ("<goal _ B", 2)):
        if target.startswith("<in_front_of near _ " + part):
            return k
    return 6 if "<rail " in target or "<corner " in target else 5 if "<field _ _ middle" in target else 4


# New orders, written before the first run on them: 20 that can be done, 20 where the robot has to ask back. (text, can, place); 0 = ask back
NEW = (
    ("n01", "Red wants to be at goal B.", 1, 1 + 1), ("n02", "Could the green can go over to A?", 2, 1),
    ("n03", "Goal B is where I need the blue can.", 3, 2), ("n04", "Make sure yellow ends up in front of goal A.", 4, 1),
    ("n05", "Grab the red can and drop it off at A.", 1, 1), ("n06", "Pick up blue, then carry it to goal A.", 3, 1),
    ("n07", "Park the green can in the centre of the table.", 2, 5), ("n08", "Put yellow right beside the red can.", 4, 4),
    ("n09", "I'd love to see the red can at goal A, but don't bump green.", 1, 1), ("n10", "While staying away from yellow, move blue to goal B.", 3, 2),
    ("n11", "The green can is in the wrong place, it should be at B.", 2, 2), ("n12", "Not blue, the yellow one goes to goal B.", 4, 2),
    ("n13", "Set the blue can behind the green one.", 3, 4), ("n14", "Goal A is still empty, fill it with the yellow can.", 4, 1),
    ("n15", "Push red along to goal B, there is no hurry.", 1, 2), ("n16", "Take the green can away from the rail and bring it to goal A.", 2, 1),
    ("n17", "Shift the yellow can to the middle.", 4, 5), ("n18", "Blue to B.", 3, 2),
    ("n19", "Leave red where it is and get green to goal B.", 2, 2), ("n20", "Would you put the red can between blue and yellow?", 1, 4),
    ("m01", "Bring the red can to the third goal.", 1, 0), ("m02", "Blue to goal number 7.", 3, 0),
    ("m03", "Take the green can to goal C.", 2, 0), ("m04", "Yellow should go to the goal upstairs.", 4, 0),
    ("m05", "Carry the red can to goal X, please.", 1, 0), ("m06", "Move the blue can to the kitchen.", 3, 0),
    ("m07", "Bring the orange can to goal A.", 0, 1), ("m08", "Put the pink can at goal B.", 0, 2),
    ("m09", "I want the black can at goal A.", 0, 1), ("m10", "Take the purple one over to B.", 0, 2),
    ("m11", "The white can belongs at goal B.", 0, 2), ("m12", "Get the silver can to goal A.", 0, 1),
    ("m13", "Bring a can to goal A.", 0, 1), ("m14", "Bring red or blue to goal B, I am not sure which.", 0, 2),
    ("m15", "Take the can to goal B.", 0, 2), ("m16", "Put one of them at goal A.", 0, 1),
    ("m17", "Move the red can.", 1, 0), ("m18", "Take green to a goal.", 2, 0),
    ("m19", "The blue can has to go somewhere else.", 3, 0), ("m20", "Bring yellow to one of the goals.", 4, 0),
)


def saved() -> list[tuple]:
    """Orders of the earlier checks about exactly one can, and those with a can or a goal that is not there. For choosing the questions."""
    out = []
    for c in CASES:
        text = c.en or c.text
        if c.name[0] == "k" or c.held or c.find or c.says or c.gone or c.at or c.faces or not text.isascii():
            continue
        if len(c.expect) == 1:
            (can, to), = c.expect.items()
            out.append((c.name, text, CAN_OF[can], place_of(to)))
    return out + [("a16", "Take yellow to goal E, don't touch blue.", 4, 0), ("y15", "Take the red can to goal D.", 1, 0), ("z15", "The yellow can should go to goal F.", 4, 0)]


def choose(model: str, url: str, text: str, question: str) -> tuple[int, float, float]:
    """-> choice, its share of the probability of all eight, seconds."""
    body = dict(model=model, stream=False, think=False, logprobs=True, top_logprobs=20, options=dict(temperature=0, seed=1, num_ctx=8192, num_predict=1),
                messages=[{"role": "system", "content": HEAD}, {"role": "user", "content": f"Human: {text}\n\n{question}"}])
    t = time.perf_counter()
    q = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=300) as f:
        top = json.load(f)["logprobs"][0]["top_logprobs"]
    p = {int(x["token"]): math.exp(x["logprob"]) for x in top if x["token"] in "12345678" and len(x["token"]) == 1}
    best = max(p, key=p.get)
    return best, p[best] / sum(p.values()), time.perf_counter() - t


def written(ask, text: str) -> tuple[int, int, float]:
    """What the LLM writes today, first answer, as choices: can, place."""
    t = time.perf_counter()
    a = json.loads(ask([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Human: {text}\n{_answer([], DryRobot(dict(CANS)).status())}"}]))
    w, sec = [w for w in a["asked"] if w["do"] == "bring"], time.perf_counter() - t
    if len(w) != 1 or not a["commands"]:             # nothing is sent: the human is asked or told
        return (6 if len(w) > 1 and a["commands"] else 7), 7, sec
    to = _place(w[0])
    return CAN_OF.get(w[0]["can"], 5), place_of(to) if to else 7, sec


def right(can: int, place: int, want_can: int, want_place: int) -> bool:
    if want_can and want_place:
        return (can, place) == (want_can, want_place)
    return can in ASK["can"] or place in ASK["place"]            # it asks back; why does not matter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--set", choices=("saved", "new"), required=True)
    ap.add_argument("--written", action="store_true", help="also what it writes today (25 s per order)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ask = ollama(a.model, a.url)
    try:
        orders = saved() if a.set == "saved" else NEW
        with open(a.out, "w", encoding="utf-8") as out:
            rows = []
            for name, text, c, p in orders:
                (can, pc, t1), (place, pp, t2) = choose(a.model, a.url, text, CAN), choose(a.model, a.url, text, PLACE)
                rows.append(dict(name=name, text=text, want=(c, p), got=(can, place), p=(round(pc, 4), round(pp, 4)), ok=right(can, place, c, p), sec=round(t1 + t2, 2)))
            if a.written:                            # afterwards: each kind of prompt keeps its own cache
                for r in rows:
                    can, place, sec = written(ask, r["text"])
                    r.update(written=(can, place), written_ok=right(can, place, *r["want"]), written_sec=round(sec, 1))
            for r in rows:
                print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
                if not r["ok"] or min(r["p"]) < 0.9 or not r.get("written_ok", True):
                    print(r["name"], "ok " if r["ok"] else "NO ", r["got"], r["p"], "want", r["want"], "written", r.get("written"), r["text"], flush=True)
    finally:
        unload(a.model, a.url)
    ok, no = [r for r in rows if r["ok"]], [r for r in rows if not r["ok"]]
    print(f"right {len(ok)} of {len(rows)}; below 0.9: {sum(min(r['p']) < 0.9 for r in no)} of {len(no)} wrong, {sum(min(r['p']) < 0.9 for r in ok)} of {len(ok)} right; "
          f"seconds per order {sorted(r['sec'] for r in rows)[len(rows) // 2]}" + (f"; written right {sum(r['written_ok'] for r in rows)}, seconds {sorted(r['written_sec'] for r in rows)[len(rows) // 2]}" if a.written else ""))


if __name__ == "__main__":
    main()
