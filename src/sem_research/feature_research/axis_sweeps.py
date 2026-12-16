"""Offline one-axis sections through the expert reference on development volumes."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from sem_research.features import FeatureConfig, FeatureExtractor
from .artifacts import checksum, environment, output_dir, write_json
from .dataset import manifest, split

import yaml


AXES = "ZXY"
NAMES = ("Focus", "Stigmator X", "Stigmator Y")
STEP_FIELDS = ("step_dz_dac", "step_dsx_dac", "step_dsy_dac")
COLORS = ("#006C77", "#3548A3", "#9B4A11")
INK = "#162E3E"
SLATE = "#475F70"


def sections(half):
    return {axis: [tuple(t if j == i else 0 for j in range(3)) for t in range(-half, half + 1)]
            for i, axis in enumerate(AXES)}


def read_frames(root, vid, ext):
    row = manifest(root)[vid]
    half = int(row["grid_size"]) // 2
    steps = tuple(int(row[k]) for k in STEP_FIELDS)
    scans = sections(half)
    folder = root / vid
    labels = folder / "dataset_labels.csv"
    with labels.open(encoding="utf-8-sig", newline="") as f:
        by_pos = {tuple(int(r[c]) for c in ("iz", "ix", "iy")): r for r in csv.DictReader(f)}
    frames = {}
    timings = {"load_s": 0.0, "extract_s": 0.0}
    for path in scans.values():
        for point in path:
            if point in frames:
                continue
            start = perf_counter()
            label = by_pos[point]
            offsets = tuple(int(label[k]) for k in ("dZ", "dSx", "dSy"))
            if offsets != tuple(t * s for t, s in zip(point, steps)):
                raise ValueError(f"DAC spacing mismatch at {point}")
            source = folder / label["filename"]
            with Image.open(source) as image:
                if image.mode != "L" or image.size != (388, 388):
                    raise ValueError(f"Unexpected image format at {point}")
                pixels = np.array(image)
            timings["load_s"] += perf_counter() - start
            start = perf_counter()
            record = ext.extract(pixels)
            timings["extract_s"] += perf_counter() - start
            values = {s.name: float(v) if ok else None
                      for s, v, ok in zip(ext.schema.scalars, record.values, record.valid, strict=True)}
            frames[point] = dict(pixels=pixels, values=values, filename=source.name,
                                 sha256=checksum(source), offsets=offsets)
    return row, steps, scans, frames, timings


def series(scans, frames, key):
    return np.array([[frames[p]["values"][key] for p in path] for path in scans.values()],
                    dtype=float)


def figure(vid, steps, scans, frames, i, out):
    """Align the photos and all curves to the same horizontal position grid."""
    axis = AXES[i]
    path = scans[axis]
    n = len(path)
    x = np.arange(n) - n // 2
    left, right = 0.088, 0.976
    cell = (right - left) / n
    width, height = 16, 11.6
    fig = plt.figure(figsize=(width, height), facecolor="#FFFFFF")
    fig.text(0.032, 0.952, f"{axis}   /   {NAMES[i]}", color=INK, fontsize=22, weight="bold")
    fixed = "   ·   ".join(f"{a} = 0" for a in AXES if a != axis)
    fig.text(right, 0.956, f"SEM-FASTGym    /    {vid}    /    training volume",
             color=SLATE, fontsize=12, ha="right")
    fig.text(0.032, 0.915, f"{fixed}     |     One {axis} step = {steps[i]} DAC     |     "
             "0 = expert setting     |     Fixed grayscale range 0–255", color=SLATE, fontsize=12)
    photo = min(cell - 0.004, 0.165 * height / width)
    fig.text(left - 0.015, 0.856, "Step", color=SLATE, fontsize=11, ha="right")
    fig.text(left - 0.015, 0.657, "DAC Δ", color=SLATE, fontsize=11, ha="right")
    for j, p in enumerate(path):
        mid = left + (j + 0.5) * cell
        h = photo * width / height
        ax = fig.add_axes([mid - photo / 2, 0.765 - h / 2, photo, h])
        ax.imshow(frames[p]["pixels"], cmap="gray", vmin=0, vmax=255, interpolation="none")
        ax.set_axis_off()
        step = p[i]
        fig.text(mid, 0.856, f"{step:+}" if step else "0  ·  Expert", ha="center",
                 fontsize=12, weight="bold", color=INK if step else COLORS[0])
        fig.text(mid, 0.657, f"{step*steps[i]:+}" if step else "0", ha="center",
                 fontsize=11, color=SLATE)
    # Use common limits within each panel across the three axes.
    panels = [
        ("Sharpness relative to the expert frame", "Expert = 100%",
         [("steer_lmin_s2", "Weakest gradient"), ("gradient_energy", "Gradient energy"),
          ("polar_total", "Fourier magnitude")]),
        ("Laplacian variance relative to the expert frame", "Expert = 100%",
         [("laplacian_variance", "Laplacian variance")]),
        ("Directional gradient components", "Signed value", [("qx", "Qx"), ("qy", "Qy")]),
    ]
    for panel, (title, units, entries) in enumerate(panels):
        top = 0.585 - panel * 0.189
        fig.text(0.032, top + 0.027, title, fontsize=13, weight="bold", color=INK)
        ax = fig.add_axes([left, top - 0.124, right - left, 0.124])
        ax.set_xlim(-n / 2, n / 2)
        ax.set_xticks(x, [f"{v:+}" if v else "0" for v in x])
        ax.tick_params(axis="both", colors=SLATE, length=0, pad=5, labelsize=10)
        if panel < 2:
            ax.yaxis.set_major_formatter("{x:.0f}%")
        if panel < 2:
            ax.axhline(100, color="#8295A1", lw=1, ls="--")
        else:
            ax.axhline(0, color="#8295A1", lw=1, ls="--")
        ax.axvspan(-0.15, 0.15, color="#E6F3F0", zorder=-1)
        ax.grid(axis="both", color="#DFE6EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        lower, upper = [], []
        for j, (key, name) in enumerate(entries):
            a = series(scans, frames, key)
            if panel < 2:
                center = a[0, n // 2]
                if not np.isfinite(center) or center <= 0:
                    raise ValueError(f"Cannot normalize {key} with this center")
                a = 100 * a / center
            lower.append(np.nanmin(a))
            upper.append(np.nanmax(a))
            ax.plot(x, a[i], color=COLORS[j], marker=("o", "s", "^")[j],
                    ms=6, lw=2, label=name)
        lo, hi = min(lower), max(upper)
        pad = max(0.0001, (hi - lo) * 0.12)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        if len(entries) > 1:
            ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.065),
                      ncols=len(entries), fontsize=10, labelcolor=INK, borderaxespad=0)
        else:
            fig.text(right, top + 0.027, units, ha="right", fontsize=10, color=SLATE)
    fig.text(0.032, 0.023, "Zhang et al.  ·  SEM-FASTGym v1.0  ·  doi.org/10.5281/zenodo.25042491"
             "  ·  CC BY 4.0", fontsize=9, color=SLATE)
    fig.text(right, 0.023, "One recorded frame per point  ·  lines connect measurements",
             fontsize=9, ha="right", color=SLATE)
    fig.savefig(out / f"{axis}.png", dpi=205)
    plt.close(fig)


def run(args):
    cfg = yaml.safe_load(args.experiment.read_text(encoding="utf-8"))
    part = split(cfg, args.data, args.folds)
    if args.volume not in part["train"]:
        raise ValueError("Select an inner training volume")
    ext = FeatureExtractor(FeatureConfig.load(args.features))
    row, steps, scans, frames, timings = read_frames(args.data, args.volume, ext)
    out = output_dir(args.output, f"axes_{args.volume}")
    write_json(out / "environment.json", environment())
    write_json(out / "split.json", part)
    (out / "schema.json").write_text(ext.schema.serialize(), encoding="utf-8")
    fields = ["volume", "axis", "step", "dac", "iz", "ix", "iy", "filename", "sha256"]
    with (out / "measurements.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields + list(ext.feature_names()))
        writer.writeheader()
        for i, (axis, path) in enumerate(scans.items()):
            for p in path:
                frame = frames[p]
                writer.writerow(dict(volume=args.volume, axis=axis, step=p[i], dac=frame["offsets"][i],
                                     iz=p[0], ix=p[1], iy=p[2], filename=frame["filename"],
                                     sha256=frame["sha256"], **frame["values"]))
    for i in range(3):
        figure(args.volume, steps, scans, frames, i, out)
    write_json(out / "run.json", dict(
        id=out.name, experiment="one-axis sections at the expert setting", volume=row,
        n_unique=len(frames), n_displayed=sum(map(len, scans.values())), times=timings,
        invalid_unique=sum(v is None for f in frames.values() for v in f["values"].values()),
        dimension=len(ext.feature_names()), schema=ext.digest,
        labels_sha256=checksum(args.data / args.volume / "dataset_labels.csv"),
        measurements_sha256=checksum(out / "measurements.csv"),
        split_sha256=checksum(out / "split.json"), folds_sha256=checksum(args.folds),
        config=cfg, extraction="deterministic, no training or simulator, blank means invalid"))
    print(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--volume", default="vol_03")
    cli.add_argument("--features", type=Path, default=Path("configs/features.yaml"))
    cli.add_argument("--experiment", type=Path, default=Path("configs/experiments.yaml"))
    cli.add_argument("--folds", type=Path, default=Path("external/SEM-FASTGym/configs/folds_cv5.json"))
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    run(cli.parse_args())
