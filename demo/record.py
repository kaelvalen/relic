"""Run the scenario on the real model and write recording.js for the page.

.venv/bin/python -m demo.record --network FILE [--model NAME] [--ledger FILE] [--scenario FILE]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

from demo.session import Session, open_ledger

HERE = Path(__file__).parent


def record_fact(session: Session, item: dict) -> dict:
    """Ask, write, ask, remove, ask; fails unless removal brings everything back."""
    queries = [q["text"] for q in item["questions"]]
    before = [session.ask(q) for q in queries]
    write = session.write(item)
    if write["action"] == "reject":
        raise SystemExit(f"{item['subject']}: the write was rejected, {write}")
    after = [session.ask(q) for q in queries]
    remove = session.remove()
    removed = [session.ask(q) for q in queries]
    if removed != before:
        raise SystemExit(f"{item['subject']}: removal did not restore the answers")
    return {
        **item,
        "replies": {
            "before": before,
            "write": write,
            "after": after,
            "remove": remove,
            "removed": removed,
        },
    }


def to_js(data: dict) -> str:
    # a global, not JSON: browsers block fetch() on file:// pages
    return f"window.RELIC = {json.dumps(data, ensure_ascii=False, indent=1)};\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--ledger", help="start from a saved ledger instead of an empty one")
    p.add_argument("--scenario", type=Path, default=HERE / "scenario.json")
    p.add_argument("--out", type=Path, default=HERE / "recording.js")
    p.add_argument("--network", required=True, help="the trained network's file")
    a = p.parse_args()
    scenario = json.loads(a.scenario.read_text())
    session = Session(open_ledger(a.model, a.network, a.ledger))
    data = {
        "live": False,
        "model": a.model,
        "recorded": datetime.date.today().isoformat(),
        "facts": [record_fact(session, item) for item in scenario],
    }
    tmp = a.out.with_suffix(".tmp")
    tmp.write_text(to_js(data))
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {len(scenario)} facts, all restored after removal")


if __name__ == "__main__":
    main()
