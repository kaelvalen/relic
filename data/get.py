"""Fetch what the runs read into data/raw, and check every fixed thing against pins.json.

    .venv/bin/python data/get.py

Only what is missing is fetched, and a file that is not the pinned one stops the script. The
network and the encoders are not published yet, so those are checked where they exist.
"""

import hashlib
import json
import shutil
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi

HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> int:
    pins, bad = json.loads((HERE / "pins.json").read_text()), 0
    for name, pin in pins["raw"].items():
        path = HERE / "raw" / name
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            part = path.with_suffix(".part")
            print("fetching", name, flush=True)
            # uv's Python has no certificates of its own
            tls = ssl.create_default_context(cafile=certifi.where())
            with (
                urllib.request.urlopen(pin["url"], context=tls) as r,
                part.open("wb") as f,
            ):
                shutil.copyfileobj(r, f)
            if digest(part) != pin["sha256"]:
                raise SystemExit(f"{pin['url']} no longer gives the pinned {name}")
            part.replace(path)
    wanted = {HERE / "raw" / n: p["sha256"] for n, p in pins["raw"].items()}
    wanted |= {HERE / n: s for n, s in pins["sets"].items()}
    wanted |= {HERE.parent / n: s for n, s in pins["weights"].items()}
    for path, sha in wanted.items():
        if not path.exists():
            state = "not here"
            bad += path.is_relative_to(HERE)
        else:
            same = digest(path) == sha
            state, bad = "ok" if same else "DIFFERS", bad + (not same)
        print(f"{state:9} {path.relative_to(HERE.parent)}")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main()))
