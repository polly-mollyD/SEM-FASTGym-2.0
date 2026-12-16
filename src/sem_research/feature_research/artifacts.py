from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import sys
import uuid

from sem_research.features.base import REVISION


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checksum(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def output_dir(parent, mode):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = Path(parent) / f"{mode}_{stamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def environment():
    src = Path(__file__).resolve().parents[1]
    return {"python": sys.version, "os": platform.platform(), "device": "CPU",
            "packages": {d.name: d.version for d in distributions()},
            "upstream_pin": REVISION,
            "source": {p.relative_to(src).as_posix(): checksum(p) for p in sorted(src.rglob("*.py"))}}
