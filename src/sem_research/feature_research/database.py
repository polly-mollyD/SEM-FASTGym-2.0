"""Export numeric features to SQLite and CSV with a separate offline coordinate index."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np

from sem_research.features import FeatureExtractor
from sem_research.features.extractor import source_hash
from .artifacts import checksum, environment, output_dir, write_json
from .bank import DAC, INDEX, STEP, load_shard, ordered_labels

ARCHIVE_SHA256 = "2d639973944f99e5e3b1583fceb8c7b4bda495ad13b53484b8b1b4d4bcc23886"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def open_bank(folder, root):
    header = read_json(folder / "bank.json")
    complete = read_json(folder / "complete.json")
    ext = FeatureExtractor.from_schema((folder / "schema.json").read_text(encoding="utf-8"))
    if (header["schema"] != ext.digest or header["source"] != source_hash()
            or header["dimension"] != len(ext.feature_names())
            or header["manifest_sha256"] != checksum(root / "volumes.csv")
            or set(complete["files"]) != set(header["volumes"])):
        raise ValueError("Source, schema, volume or dataset drift")
    return header, complete, ext


def volume(folder, root, vid, header, complete):
    meta = header["volumes"][vid]
    x, valid, counts, info = load_shard(folder, vid, header)
    if (info["sha256"] != complete["files"][vid]
            or info["labels_sha256"] != checksum(root / vid / "dataset_labels.csv")):
        raise ValueError(f"{vid}: manifest mismatch")
    labels = ordered_labels(root / vid, meta)
    if len(labels) != len(x):
        raise ValueError(f"{vid}: wrong number of rows")
    return x, valid, counts, labels, info


def create_tables(db, ext):
    specs = ext.schema.scalars
    db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE schema_info (ordinal INTEGER PRIMARY KEY, name TEXT UNIQUE,
            group_id TEXT, unit TEXT, transform TEXT);
        CREATE TABLE volumes (volume TEXT PRIMARY KEY, side INTEGER, step_z INTEGER,
            step_x INTEGER, step_y INTEGER, magnification_x INTEGER);
        CREATE TABLE frame_index (frame_id INTEGER PRIMARY KEY, volume TEXT REFERENCES volumes,
            iz INTEGER, ix INTEGER, iy INTEGER, dz INTEGER, dsx INTEGER, dsy INTEGER,
            filename TEXT, png_sha256 TEXT, UNIQUE(volume,iz,ix,iy), UNIQUE(volume,filename));
    """)
    db.executemany("INSERT INTO schema_info VALUES (?,?,?,?,?)",
                   [(i, s.name, s.group, s.unit, s.transform) for i, s in enumerate(specs)])
    if not all(name.isidentifier() for name in ext.feature_names()):
        raise ValueError("Invalid column name")
    for table, field in (("features", "REAL"), ("validity", "INTEGER NOT NULL")):
        cols = ", ".join(f'"{name}" {field}' for name in ext.feature_names())
        db.execute(f"CREATE TABLE {table} (frame_id INTEGER PRIMARY KEY REFERENCES frame_index, {cols})")


def export(folder, root, output):
    t = perf_counter()
    header, complete, ext = open_bank(folder, root)
    archive = root / "SEM-FASTGym_v1.0.zip"
    if archive.exists() and checksum(archive) != ARCHIVE_SHA256:
        raise ValueError("Dataset ZIP differs from audited archive")
    dest = output_dir(output, "database")
    print(dest, flush=True)
    names = ext.feature_names()
    insert = "(" + ",".join(["?"] * (len(names) + 1)) + ")"
    count = invalid = 0
    digest = sha256()
    db = sqlite3.connect(dest / "features.sqlite")
    with db, (dest / "features.csv").open("w", encoding="utf-8", newline="") as f, (
            dest / "frame_index.csv").open("w", encoding="utf-8", newline="") as ix:
        create_tables(db, ext)
        features, index = csv.writer(f), csv.writer(ix)
        features.writerow(["frame_id", *names])
        index.writerow(["frame_id", "volume", *INDEX, *DAC, "filename", "png_sha256"])
        for vid, meta in sorted(header["volumes"].items()):
            x, valid, _, labels, info = volume(folder, root, vid, header, complete)
            db.execute("INSERT INTO volumes VALUES (?,?,?,?,?,?)",
                       (vid, int(meta["grid_size"]), *(int(meta[s]) for s in STEP),
                        int(meta["magnification_x"]) if meta["magnification_x"] else None))
            indexes, features_block, masks = [], [], []
            for label, h, v, ok in zip(labels, info["image_sha256"], x, valid, strict=True):
                count += 1
                digest.update(h.encode())
                indexes.append([count, vid, *(int(label[s]) for s in INDEX + DAC), label["filename"], h])
                features_block.append([count] + [float(a) if k else None for a, k in zip(v, ok)])
                masks.append([count] + ok.astype(int).tolist())
            invalid += int((~valid).sum())
            db.executemany("INSERT INTO frame_index VALUES (?,?,?,?,?,?,?,?,?,?)", indexes)
            db.executemany("INSERT INTO features VALUES " + insert, features_block)
            db.executemany("INSERT INTO validity VALUES " + insert, masks)
            features.writerows(features_block)
            index.writerows(indexes)
    if count != complete["frames"] or digest.hexdigest() != complete["ordered_png_hashes_sha256"]:
        raise ValueError("Inconsistent row count or content hashes")
    if db.execute("PRAGMA integrity_check").fetchone() != ("ok",) or db.execute(
            "PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("SQLite integrity check failed")
    db.close()
    write_json(dest / "environment.json", environment())
    (dest / "schema.json").write_text(ext.schema.serialize(), encoding="utf-8")
    summary = dict(bank=folder.name, run_id=dest.name, n_images=count, n_features=len(names),
                   n_cells=count * len(names), invalid=invalid, schema=ext.digest,
                   source=header["source"], archive_sha256=ARCHIVE_SHA256 if archive.exists() else None,
                   ordered_png_hashes_sha256=digest.hexdigest(), elapsed_s=perf_counter() - t,
                   checksums={p.name: checksum(p) for p in dest.iterdir() if p.is_file()})
    write_json(dest / "run.json", summary)
    print(f"SQLite and CSV ready, {count} images, {len(names)} columns, {invalid} masked.")
    return dest


def verify(dest, folder, root):
    """Compare every value, mask and coordinate after a read-only reload."""
    header, complete, ext = open_bank(folder, root)
    report = read_json(dest / "run.json")
    for name, digest in report["checksums"].items():
        if checksum(dest / name) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    db = sqlite3.connect((dest / "features.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    count = 0
    with (dest / "features.csv").open(encoding="utf-8", newline="") as f, (
            dest / "frame_index.csv").open(encoding="utf-8", newline="") as ix:
        features, index = csv.reader(f), csv.reader(ix)
        if next(features) != ["frame_id", *ext.feature_names()]:
            raise ValueError("Feature column order mismatch")
        next(index)
        tables = [db.execute(f"SELECT * FROM {name} ORDER BY frame_id")
                  for name in ("frame_index", "features", "validity")]
        for vid in sorted(header["volumes"]):
            x, valid, _, labels, info = volume(folder, root, vid, header, complete)
            for i, r in enumerate(labels):
                count += 1
                ids, vals, mask = [next(cursor) for cursor in tables]
                csv_vals, csv_idx = next(features), next(index)
                expected = (count, vid, *(int(r[k]) for k in INDEX + DAC), r["filename"],
                            info["image_sha256"][i])
                if (ids != expected or csv_idx != list(map(str, expected))
                        or not (vals[0] == mask[0] == int(csv_vals[0]) == count)
                        or mask[1:] != tuple(valid[i].astype(int).tolist())
                        or vals[1:] != tuple(float(v) if ok else None for v, ok in zip(x[i], valid[i]))
                        or vals[1:] != tuple(float(v) if v else None for v in csv_vals[1:])):
                    raise ValueError(f"Reload mismatch at frame {count}")
        if any(next(it, None) is not None for it in [features, index, *tables]) or count != report["n_images"]:
            raise ValueError("Unexpected table length")
    db.close()
    print(f"Verified {count} rows across SQLite, both CSVs and source shards.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--bank", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    cli.add_argument("--verify", type=Path)
    args = cli.parse_args()
    result = args.verify or export(args.bank, args.data, args.output)
    verify(result, args.bank, args.data)
