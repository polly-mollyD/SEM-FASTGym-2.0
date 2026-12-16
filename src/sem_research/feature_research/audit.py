"""Check the v1.0 labels, PNG headers and official split without using test pixels for selection."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
from itertools import product
from pathlib import Path
import struct
import subprocess
import zipfile

import numpy as np

from sem_research.features.base import REVISION
from .artifacts import checksum, environment, output_dir, write_json
from .dataset import folds_from, manifest, sample


def verify_volume(root, vid, row):
    folder = root / vid
    with (folder / "dataset_labels.csv").open(newline="", encoding="utf-8-sig") as f:
        labels = list(csv.DictReader(f))
    size = int(row["grid_size"])
    axis = range(-(size // 2), size // 2 + 1)
    expected = list(product(axis, repeat=3))
    steps = tuple(int(row[k]) for k in ("step_dz_dac", "step_dsx_dac", "step_dsy_dac"))
    positions, absolute_origins, files = [], set(), set()
    for r in labels:
        index = tuple(int(r[k]) for k in ("iz", "ix", "iy"))
        offset = tuple(int(r[k]) for k in ("dZ", "dSx", "dSy"))
        absolute = tuple(float(r[k]) for k in ("abs_Z", "abs_Sx", "abs_Sy"))
        if offset != tuple(a * b for a, b in zip(index, steps)):
            raise ValueError(f"{vid}: DAC scaling mismatch at {index}")
        absolute_origins.add(tuple(a - b for a, b in zip(absolute, offset)))
        positions.append(index)
        files.add(r["filename"])
        with (folder / r["filename"]).open("rb") as f:
            header = f.read(26)
        if (header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
                or struct.unpack(">IIBB", header[16:]) != (388, 388, 8, 0)):
            raise ValueError(f"{vid}: unexpected PNG header for {r['filename']}")
    if (sorted(positions) != expected or len(files) != len(expected)
            or len(files) != int(row["n_images"]) or files != {p.name for p in folder.glob("*.png")}
            or len(absolute_origins) != 1):
        raise ValueError(f"{vid}: inconsistent labels, grid, image set or DAC origin")
    return expected


def run(root, upstream, output):
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected {REVISION}, found {revision}")
    rows = manifest(root)
    if set(rows) != {f"vol_{n:02}" for n in range(1, 41)}:
        raise ValueError("Unexpected volumes")
    folds_path = upstream / "configs" / "folds_cv5.json"
    folds = folds_from(folds_path)
    offsets = {vid: verify_volume(root, vid, row) for vid, row in rows.items()}
    report = {"revision": revision, "images": sum(map(len, offsets.values())),
              "grid_sizes": dict(Counter(r["grid_size"] for r in rows.values())),
              "manifest_sha256": checksum(root / "volumes.csv"), "folds_sha256": checksum(folds_path),
              "fields": {k: sorted({r[k] for r in rows.values()}) for k in next(iter(rows.values()))
                         if k != "volume_id"}}
    archive = root / "SEM-FASTGym_v1.0.zip"
    if archive.is_file():
        with archive.open("rb") as f:
            report["archive_md5"] = file_digest(f, "md5").hexdigest()
        report["archive_sha256"] = checksum(archive)
        with zipfile.ZipFile(archive) as z:
            report["zip_entries"] = len(z.infolist())
            report["zip_top_level"] = sorted({n.split("/")[0] for n in z.namelist()})
    starts = []
    for fold in folds:
        for seed in range(3):
            rng = np.random.default_rng(seed)
            for vid in fold["val"]:
                for start in sample(offsets[vid], 32, rng):
                    for budget in (5, 10, 25, 50):
                        starts.append(dict(fold=fold["fold"], seed=seed, volume=vid,
                                           start=start, budget=budget, margin=2))
    out = output_dir(output, "audit")
    write_json(out / "official_starts.json", starts)
    report["starts_sha256"] = checksum(out / "official_starts.json")
    report["n_starts"] = len(starts)
    write_json(out / "audit.json", report)
    write_json(out / "environment.json", environment())
    print(out, report, sep="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--upstream", type=Path, default=Path("external/SEM-FASTGym"))
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    args = cli.parse_args()
    run(args.data, args.upstream, args.output)
