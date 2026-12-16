"""Check published maps, sensitivity summaries and local Q contrasts with independent paths."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
from PIL import Image


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def directional(image):
    # Independent implementation with OpenCV derivatives on PIL-decoded pixels.
    intensity = image.astype(float) / 255
    gx = cv2.Sobel(intensity, cv2.CV_64F, 1, 0, scale=1/8, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Sobel(intensity, cv2.CV_64F, 0, 1, scale=1/8, borderType=cv2.BORDER_REFLECT)
    denom = np.mean(gx**2 + gy**2) + 1e-12
    return np.array([np.mean(gx**2 - gy**2), 2*np.mean(gx*gy)]) / denom


def verify(db_dir, run, root, folds):
    desc = json.loads((run / "run.json").read_text())
    reference = json.loads(folds.read_text())["folds"][0]
    assert desc["train"] == reference["train"] and set(desc["train"]).isdisjoint(reference["val"])
    db = sqlite3.connect((db_dir / "features.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    names = [s[0] for s in db.execute("SELECT name FROM schema_info ORDER BY ordinal")]
    axes = "ZXY"
    maps = {(r["volume"], r["feature"], r["plane"], int(r["fixed_step"])): r
            for r in table(run / "planes.csv")}
    local = {(r["volume"], r["feature"]): r for r in table(run / "interactions.csv")}
    records = {(r["volume"], r["feature"], r["axis"]): r for r in table(run / "by_volume.csv")}
    checked = n_maps = n_images = 0
    step, direct, joint = [], [], []
    for vid in desc["train"]:
        rows = list(db.execute("""SELECT f.*, i.iz, i.ix, i.iy, i.filename, i.png_sha256
            FROM features f JOIN frame_index i USING(frame_id)
            WHERE i.volume=? ORDER BY iz,ix,iy""", (vid,)))
        n = round(len(rows)**(1/3))
        h = n // 2
        cube = np.array([r[1:-5] for r in rows], dtype=float).reshape(n,n,n,-1)
        n_images += n**3
        assert np.isfinite(cube).all()
        lookup = {tuple(r[-5:-2]): r for r in rows}
        for k, feature in enumerate(("qx","qy")):
            r = local[vid, feature]
            axis = "XY"[k]
            for z, tag in [(-1, "neg"), (1, "pos")]:
                q = []
                for sign in (-1, 1):
                    p = (z, sign, 0) if k == 0 else (z, 0, sign)
                    row = lookup[p]
                    path = root / vid / row[-2]
                    assert sha256(path.read_bytes()).hexdigest() == row[-1]
                    with Image.open(path) as im:
                        measurement = directional(np.asarray(im))[k]
                    q.append(measurement)
                    np.testing.assert_allclose(measurement, row[1 + names.index(feature)],
                                               rtol=1e-6, atol=1e-8)
                    checked += 1
                contrast = q[1]-q[0]
                np.testing.assert_allclose(contrast, float(r[f"{axis}_contrast_Z{tag}"]), atol=1e-7)
                assert np.sign(contrast) == (z if k == 0 else -z)
        span = np.diff(np.percentile(cube, [5,95], axis=(0,1,2)), axis=0)[0]
        var = cube.var(axis=(0,1,2))
        one, effect, pair = [], [], []
        for i in range(3):
            lines = np.moveaxis(cube, i, 0).reshape(n, -1, len(names))
            med = np.median(np.abs(lines[1:]-lines[:-1]), axis=(0,1))*100/span
            # Law of total variance provides a second way to compute main effects.
            share = 100*(1-lines.var(axis=1).mean(axis=0)/var)
            for k, name in enumerate(names):
                r = records[vid, name, axes[i]]
                assert np.isclose(med[k], float(r["step_pct_span"]))
                assert np.isclose(share[k], float(r["main_pct"]), atol=1e-8)
            one.append(med)
            effect.append(share)
        for i,j in [(0,1),(0,2),(1,2)]:
            fixed = 3-i-j
            joint_share = 100*(1-cube.var(axis=fixed).mean(axis=(0,1))/var)-effect[i]-effect[j]
            pair.append(joint_share)
            for offset in range(-h, h+1):
                section = np.take(cube, h+offset, axis=fixed)
                maxima = section.max(axis=(0,1))
                minima = section.min(axis=(0,1))
                for k, name in enumerate(names):
                    row = maps[vid, name, axes[i]+axes[j], offset]
                    assert float(row["maximum"]) == maxima[k] and float(row["minimum"]) == minima[k]
                    points = json.loads(row["peak_positions"])
                    assert len(points) == np.sum(section[:,:,k] == maxima[k])
                    assert all(section[x+h, y+h, k] == maxima[k] for x,y in points)
                    n_maps += 1
        step.append(one)
        direct.append(effect)
        joint.append(pair)
    db.close()
    assert n_images == desc["training_images"]
    assert n_maps == len(maps) == desc["plane_count"]
    summary = table(run / "sensitivity.csv")
    for data, labels, suffix in [(step,axes,"step_pct_span"), (direct,axes,"main_pct"),
                                 (joint,["ZX","ZY","XY"],"pct")]:
        values = np.median(data, axis=0)
        for i, label in enumerate(labels):
            saved = np.array([float(r[f"{label}_{suffix}"]) for r in summary])
            np.testing.assert_allclose(values[i], saved, atol=1e-8)
    print(f"Verified {n_images} training rows, {n_maps} slices and {checked} original PNGs.")
    print("All 66 main, two-axis and step summaries verified independently.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--folds", type=Path, default=Path("external/SEM-FASTGym/configs/folds_cv5.json"))
    args = cli.parse_args()
    verify(args.db, args.run, args.data, args.folds)
