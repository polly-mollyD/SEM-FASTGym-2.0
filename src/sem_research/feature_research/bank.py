"""Reproducible offline feature bank, one restartable shard per volume."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from sem_research.features import FeatureConfig, FeatureExtractor
from sem_research.features.extractor import source_hash
from .artifacts import checksum, environment, output_dir, write_json
from .dataset import manifest

INDEX = ("iz", "ix", "iy")
DAC = ("dZ", "dSx", "dSy")
STEP = ("step_dz_dac", "step_dsx_dac", "step_dsy_dac")


def ordered_labels(folder, meta):
    size = int(meta["grid_size"])
    with (folder / "dataset_labels.csv").open(newline="", encoding="utf-8-sig") as f:
        labels = list(csv.DictReader(f))

    def point(r):
        return tuple(int(r[c]) for c in INDEX)

    labels.sort(key=point)
    grid = range(-(size // 2), size // 2 + 1)
    if (size % 2 == 0 or len(labels) != size ** 3 or len(labels) != int(meta["n_images"])
            or [point(r) for r in labels] != list(product(grid, repeat=3))
            or len({r["filename"] for r in labels}) != len(labels)):
        raise ValueError(f"{folder.name}: incomplete grid or duplicate images")
    for r in labels:
        if any(int(r[a]) * int(meta[s]) != int(r[b]) for a, s, b in zip(INDEX, STEP, DAC)):
            raise ValueError(f"{folder.name}: inconsistent DAC increment")
        if Path(r["filename"]).name != r["filename"]:
            raise ValueError("Expected a local filename")
    return labels


def extract_volume(root, meta, schema, out, fingerprint):
    cv2.setNumThreads(1)
    t0 = perf_counter()
    vid = meta["volume_id"]
    folder = root / vid
    labels = ordered_labels(folder, meta)
    ext = FeatureExtractor.from_schema(schema)
    shape = (int(meta["image_height"]), int(meta["image_width"]))
    values, valid, counts, hashes = [], [], [], []
    load_s = extract_s = 0.0
    for label in labels:
        start = perf_counter()
        raw = (folder / label["filename"]).read_bytes()
        hashes.append(sha256(raw).hexdigest())
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != shape or image.dtype != np.uint8:
            raise ValueError(f"Image decode failed for {vid}/{label['filename']}")
        load_s += perf_counter() - start
        start = perf_counter()
        record = ext.extract(image)
        extract_s += perf_counter() - start
        values.append(record.values)
        valid.append(record.valid)
        counts.append(record.frequency_counts)
    # No hidden coordinates or labels in the measurement matrices.
    final = out / (vid + ".npz")
    temp = out / (vid + ".part.npz")
    np.savez(temp, values=np.stack(values), valid=np.stack(valid), counts=np.asarray(counts, np.int32),
             schema=ext.digest, source=fingerprint)
    temp.replace(final)
    info = dict(volume=vid, n=len(labels), sha256=checksum(final), image_sha256=hashes,
                labels_sha256=checksum(folder / "dataset_labels.csv"),
                load_s=load_s, extract_s=extract_s, worker_s=perf_counter() - t0)
    write_json(out / (vid + ".json"), info)
    return vid, len(labels)


def load_shard(folder, vid, header):
    info = json.loads((folder / f"{vid}.json").read_text(encoding="utf-8"))
    path = folder / f"{vid}.npz"
    if info["volume"] != vid or checksum(path) != info["sha256"]:
        raise ValueError(f"{vid}: shard checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema"]) != header["schema"] or str(data["source"]) != header["source"]:
            raise ValueError(f"{vid}: incompatible bank")
        values, valid, counts = data["values"], data["valid"], data["counts"]
    if (values.shape != (info["n"], header["dimension"]) or valid.shape != values.shape
            or counts.shape[0] != info["n"] or len(info["image_sha256"]) != info["n"]
            or values.dtype != np.float32 or valid.dtype != bool or not np.isfinite(values).all()
            or np.any(values[~valid] != 0)):
        raise ValueError(f"{vid}: invalid measurements")
    return values, valid, counts, info


def build(args):
    start = perf_counter()
    ext = FeatureExtractor(FeatureConfig.load(args.features))
    rows = manifest(args.data)
    if len(rows) != 40 or sum(int(m["n_images"]) for m in rows.values()) != 25346:
        raise ValueError("Expected extracted SEM-FASTGym v1.0")
    folder = args.resume or output_dir(args.output, "bank")
    print(folder, flush=True)
    spec = dict(schema=ext.digest, source=source_hash(), dimension=len(ext.feature_names()),
                manifest_sha256=checksum(args.data / "volumes.csv"), volumes=rows,
                ordering="ascending centered (Z,X,Y), Y changes fastest", workers=args.workers)
    if args.resume:
        if (folder / "complete.json").exists():
            raise ValueError("Bank is already complete")
        prior = json.loads((folder / "bank.json").read_text(encoding="utf-8"))
        if spec != prior:
            raise ValueError("Changed inputs or configuration")
    else:
        write_json(folder / "bank.json", spec)
        write_json(folder / "environment.json", environment())
        (folder / "schema.json").write_text(ext.schema.serialize(), encoding="utf-8")
    n = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        # Process the largest volumes first to keep the workload balanced.
        for vid, meta in sorted(rows.items(), key=lambda item: -int(item[1]["n_images"])):
            if (folder / f"{vid}.json").exists():
                info = load_shard(folder, vid, spec)[3]
                if info["labels_sha256"] != checksum(args.data / vid / "dataset_labels.csv"):
                    raise ValueError(f"{vid}: label drift")
                n += info["n"]
            else:
                futures.append(pool.submit(extract_volume, args.data, meta, ext.schema.serialize(),
                                           folder, spec["source"]))
        for future in as_completed(futures):
            vid, count = future.result()
            n += count
            print(f"{vid} saved    {n}/25346    {perf_counter()-start:.1f} s", flush=True)
    infos = [load_shard(folder, vid, spec)[3] for vid in sorted(rows)]
    if n != 25346:
        raise ValueError("Unexpected frame count")
    write_json(folder / "complete.json", dict(
        frames=n, attempted=n, skipped=0, latest_invocation_s=perf_counter()-start,
        worker_extract_s=sum(i["extract_s"] for i in infos),
        worker_load_s=sum(i["load_s"] for i in infos),
        files={i["volume"]: i["sha256"] for i in infos},
        ordered_png_hashes_sha256=sha256("".join(h for i in infos for h in i["image_sha256"]).encode()).hexdigest()))
    print("Bank complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--features", type=Path, default=Path("configs/features.yaml"))
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    cli.add_argument("--resume", type=Path)
    build(cli.parse_args())
