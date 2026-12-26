"""Create a clean W06 source tree with the four pinned dependencies."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEADER = "https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp"
HEADER_SHA = "9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def checkout(path, url, revision):
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q")
    git(path, "config", "core.autocrlf", "false")
    git(path, "fetch", "-q", "--no-tags", "--depth=1", str(url), revision)
    git(path, "checkout", "-q", "--detach", revision)
    if git(path, "rev-parse", "HEAD") != revision:
        raise RuntimeError(f"Unexpected revision at {path}")


def prepare(work):
    src = work / "src"
    src.mkdir(parents=True, exist_ok=False)
    pins = json.loads((HERE / "pins.json").read_text())
    pins["DeepEP"] = git(ROOT, "rev-parse", "HEAD")
    checkout(src, ROOT, pins["DeepEP"])
    for line in (HERE / "w06.sha").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"W06 source mismatch: {name}")
    lock = json.loads((src / "dependencies.lock.json").read_text())
    if lock["shmem"]["revision"] != pins["shmem"] or lock["megamoe"]["catlass_revision"] != pins["catlass"]:
        raise RuntimeError("W06 dependency lock mismatch")
    for name in ("catlass", "shmem", "deep_jit", "fmt"):
        path = f"third-party/{name}"
        if git(src, "rev-parse", "HEAD:" + path) != pins[name]:
            raise RuntimeError(f"Unexpected gitlink for {name}")
        url = git(src, "config", "-f", ".gitmodules", "--get", f"submodule.{path}.url")
        print("Fetching", name, pins[name], flush=True)
        checkout(src / path, url, pins[name])
    with urlopen(HEADER, timeout=60) as response:
        header = response.read()
    if hashlib.sha256(header).hexdigest() != HEADER_SHA:
        raise RuntimeError("Unexpected nlohmann/json v3.11.3 header")
    dest = src / "third-party/shmem/3rdparty/json/single_include/nlohmann/json.hpp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(header)
    if git(src, "status", "--porcelain"):
        raise RuntimeError("Unexpected local modifications after checkout")
    (work / "refs.json").write_text(json.dumps(pins, indent=2) + "\n")
    print("W06 sources verified", pins["DeepEP"], flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve())
