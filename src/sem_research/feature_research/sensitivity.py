"""Descriptive sensitivity over complete training grids. No fitted estimators."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .artifacts import checksum, environment, output_dir, write_json
from .bank import STEP
from .database import open_bank, volume
from .dataset import folds_from

AXES = "ZXY"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cube_shape(cube):
    if cube.ndim != 3 or len(set(cube.shape)) != 1 or len(cube) % 2 == 0 or len(cube) < 3:
        raise ValueError("Expected an odd centered cubic grid")
    return len(cube) // 2


def plane(cube, horizontal, vertical, offset=0):
    """Rows run from high to low vertical coordinates, columns left to right."""
    h = cube_shape(cube)
    a, b = AXES.index(horizontal), AXES.index(vertical)
    if a == b or abs(offset) > h:
        raise ValueError("Invalid plane or slice")
    return cube.transpose(b, a, 3 - a - b)[::-1, :, h + offset]


def measures(cube, axis):
    """One feature, one volume, one axis. Missing cells use NaN only offline."""
    h = cube_shape(cube)
    lines = np.moveaxis(np.asarray(cube, dtype=float), axis, 0)
    good = np.isfinite(lines)
    sample = lines[good]
    edges = np.diff(lines, axis=0)
    distances = np.abs(edges[np.isfinite(edges)])
    step = float(np.median(distances)) if len(distances) else None
    span = float(np.ptp(np.percentile(sample, [5, 95]))) if len(sample) else None
    complete = good.all()
    # With a balanced Cartesian grid, the projection onto each axis is orthogonal.
    # Decompose the axis profile into its even and odd parts under sign reversal.
    main = odd = even = total = None
    if complete and np.ptp(sample) > 0:
        variance = lines.var()
        mean_curve = lines.mean(axis=(1, 2))
        odd = float(100 * np.mean(((mean_curve - mean_curve[::-1]) / 2)**2) / variance)
        even = float(100 * ((mean_curve + mean_curve[::-1]) / 2).var() / variance)
        main = odd + even
        total = float(100 * lines.var(axis=0).mean() / variance)
    # Adjacent pair sensitivity remains available if one cell elsewhere is invalid.
    central = lines[:, h, h]
    center_ok = np.isfinite(central).all()
    near = central[h - 1:h + 2]
    near_ok = np.isfinite(near).all()
    valid_lines = good.all(axis=0)
    others = lines[:, valid_lines]
    n_lines = others.shape[1]
    peaks = int((others[h] == others.max(axis=0)).sum()) if n_lines else 0
    local_peaks = ((others[1:-1] > others[:-2]) & (others[1:-1] > others[2:]))
    local_peaks[h - 1] = False
    return dict(
        valid_cells=int(good.sum()), cells=lines.size, status=(
            "missing_cell" if not complete else "constant" if main is None else "ok"),
        pairs=len(distances), possible_pairs=edges.size,
        median_abs_step=step, p95_minus_p05=span,
        step_pct_span=100 * step / span if span and step is not None else None,
        main_pct=main, odd_pct=odd, even_pct=even, total_pct=total,
        center_unique_max=int((central == central[h]).sum() == 1 and central[h] == central.max())
        if center_ok else None,
        center_max_tie=int((central == central[h]).sum() > 1 and central[h] == central.max())
        if center_ok else None,
        center_unique_min=int((central == central[h]).sum() == 1 and central[h] == central.min())
        if center_ok else None,
        center_monotone_outward=int((np.diff(central[:h+1]) >= 0).all() and
                                     (np.diff(central[h:]) <= 0).all()) if center_ok else None,
        near_minus=float(near[0]) if near_ok else None, center=float(near[1]) if near_ok else None,
        near_plus=float(near[2]) if near_ok else None,
        near_difference_pct_span=100 * float(near[2] - near[0]) / span if span and near_ok else None,
        complete_lines=n_lines, lines_peak_at_zero_incl_ties=peaks,
        lines_with_offcenter_interior_peak=int(local_peaks.any(axis=0).sum()))


def stats(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    if not values:
        return None, None, None, 0
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return float(med), float(q1), float(q3), len(values)


def interactions(cube):
    """Finite-grid variance decomposition. The residual also contains measurement noise."""
    h = cube_shape(cube)
    cube = np.asarray(cube, dtype=float)
    full = bool(np.isfinite(cube).all())
    ok = full and np.ptp(cube) > 0
    fields = {k + "_pct": None for k in ("ZX", "ZY", "XY", "ZXY")}
    if ok:
        mean = cube.mean()
        var = cube.var()
        profiles = [cube.mean(axis=tuple(j for j in range(3) if j != i)) for i in range(3)]
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            pair = cube.mean(axis=3-i-j) - profiles[i][:, None] - profiles[j][None, :] + mean
            fields[AXES[i] + AXES[j] + "_pct"] = float(100 * np.mean(pair**2) / var)
        pair_share = sum(fields[key] for key in ("ZX_pct", "ZY_pct", "XY_pct"))
        remaining = 100 - sum(100 * p.var() / var for p in profiles) - pair_share
        if remaining < -1e-7:
            raise ArithmeticError("Variance shares exceed 100%")
        fields["ZXY_pct"] = max(0.0, float(remaining))
    center = cube[h, h, h]
    fields["unique_global_peak_at_expert"] = (
        int(center == cube.max() and (cube == center).sum() == 1) if full else None)
    # Local diagnostic, holding the third axis at zero. No sign calibration or inference.
    for axis, section in [("X", cube[:, :, h]), ("Y", cube[:, h, :])]:
        for z, tag in [(-1, "neg"), (1, "pos")]:
            delta = section[h + z, h + 1] - section[h + z, h - 1]
            fields[f"{axis}_contrast_Z{tag}"] = float(delta) if np.isfinite(delta) else None
        neg, pos = (fields[f"{axis}_contrast_Z{t}"] for t in ("neg", "pos"))
        fields[f"{axis}_reversal"] = int(neg * pos < 0) if None not in (neg, pos) else None
    return fields


def interaction_summary(data, spec):
    group = [r for r in data if r["feature"] == spec.name]
    out = {}
    for key in ["ZX_pct", "ZY_pct", "XY_pct", "ZXY_pct"]:
        med, q1, q3, n = stats(group, key)
        out.update({key: med, key+"_q1": q1, key+"_q3": q3, key+"_n": n})
    for key in ["unique_global_peak_at_expert", "X_reversal", "Y_reversal"]:
        out[key] = sum(r[key] for r in group if r[key] is not None)
        out[key+"_n"] = sum(r[key] is not None for r in group)
    return out


def summarize(rows, specs):
    summary = []
    for spec in specs:
        group = [r for r in rows if r["feature"] == spec.name]
        current = dict(group=spec.group, feature=spec.name, unit=spec.unit)
        for key in ["main_pct", "step_pct_span", "odd_pct", "even_pct", "total_pct",
                    "median_abs_step", "near_difference_pct_span"]:
            for axis in AXES:
                data = [r for r in group if r["axis"] == axis]
                med, q1, q3, n = stats(data, key)
                current[f"{axis}_{key}"] = med
                current[f"{axis}_{key}_q1"] = q1
                current[f"{axis}_{key}_q3"] = q3
                current[f"{axis}_{key}_n"] = n
        for axis in AXES:
            data = [r for r in group if r["axis"] == axis]
            current[f"{axis}_available_sweeps"] = sum(r["center_unique_max"] is not None for r in data)
            for key in ["pairs", "possible_pairs", "center_unique_max", "center_unique_min",
                        "center_max_tie", "center_monotone_outward", "complete_lines",
                        "lines_peak_at_zero_incl_ties", "lines_with_offcenter_interior_peak"]:
                current[f"{axis}_{key}"] = sum(r[key] for r in data if r[key] is not None)
        current["valid_cells"] = sum(r["valid_cells"] for r in group if r["axis"] == "Z")
        current["cells"] = sum(r["cells"] for r in group if r["axis"] == "Z")
        summary.append(current)
    return summary


def maps_row(vid, spec, cube, a, b, offset):
    values = plane(cube, a, b, offset)
    h = len(cube) // 2
    valid = np.isfinite(values)
    high = np.max(values[valid]) if valid.any() else None
    low = np.min(values[valid]) if valid.any() else None
    maxima = np.argwhere(valid & (values == high))
    return dict(volume=vid, feature=spec.name, plane=a + b, fixed_axis=next(
        axis for axis in AXES if axis not in (a, b)), fixed_step=offset,
        valid=int(valid.sum()), n=values.size, minimum=low, maximum=high,
        peak_count=len(maxima), peak_positions=json.dumps([[int(x-h), int(h-y)] for y, x in maxima]),
        expert_in_plane=offset == 0,
        expert_is_max=int(values[h, h] == high) if offset == 0 and valid[h, h] else None)


def run(args):
    start = perf_counter()
    header, complete, ext = open_bank(args.bank, args.data)
    fold = next(f for f in folds_from(args.folds) if f["fold"] == args.fold)
    dest = output_dir(args.output, f"sensitivity_fold{args.fold}")
    print(dest, flush=True)
    write_json(dest / "split.json", fold)
    write_json(dest / "environment.json", environment())
    (dest / "schema.json").write_text(ext.schema.serialize(), encoding="utf-8")
    rows, planes, joint, n_images = [], [], [], 0
    for vid in fold["train"]:
        meta = header["volumes"][vid]
        n = int(meta["grid_size"])
        values, valid, _, _, _ = volume(args.bank, args.data, vid, header, complete)
        n_images += len(values)
        cubes = np.where(valid, values.astype(float), np.nan).reshape(n, n, n, -1)
        for k, spec in enumerate(ext.schema.scalars):
            cube = cubes[..., k]
            joint.append(dict(volume=vid, group=spec.group, feature=spec.name, **interactions(cube)))
            for i, axis in enumerate(AXES):
                r = measures(cube, i)
                rows.append(dict(volume=vid, side=n, group=spec.group, feature=spec.name, axis=axis,
                                 dac_per_step=meta[STEP[i]], magnification_x=meta["magnification_x"], **r))
            for a, b in ("ZX", "ZY", "XY"):
                for step in range(-(n // 2), n // 2 + 1):
                    planes.append(maps_row(vid, spec, cube, a, b, step))
    summary = summarize(rows, ext.schema.scalars)
    for record, spec in zip(summary, ext.schema.scalars, strict=True):
        record.update(interaction_summary(joint, spec))
    write_csv(dest / "by_volume.csv", rows)
    write_csv(dest / "interactions.csv", joint)
    write_csv(dest / "sensitivity_details.csv", summary)
    keys = ["group", "feature"] + [f"{a}_{k}" for k in (
        "main_pct", "step_pct_span", "odd_pct", "center_unique_max", "main_pct_n") for a in AXES]
    keys.extend(["ZX_pct", "ZY_pct", "XY_pct", "ZXY_pct", "unique_global_peak_at_expert",
                 "X_reversal", "Y_reversal"])
    write_csv(dest / "sensitivity.csv", [{k: r[k] for k in keys} for r in summary])
    write_csv(dest / "planes.csv", planes)
    report = dict(id=dest.name, bank=args.bank.name, schema=ext.digest, train=fold["train"],
                  split_sha256=checksum(dest / "split.json"), folds_sha256=checksum(args.folds),
                  inputs_sha256=checksum(args.bank / "complete.json"),
                  training_images=n_images, volumes=len(fold["train"]), dimension=len(summary),
                  axis_records=len(rows), plane_count=len(planes),
                  valid_cells=sum(r["valid_cells"] for r in summary), n_cells=n_images * len(summary),
                  elapsed_s=perf_counter() - start, estimator="descriptive full training grid",
                  aggregation="median and interquartile range across volumes, equal weight",
                  checksums={p.name: checksum(p) for p in dest.glob("*.csv")})
    write_json(dest / "run.json", report)
    print(f"{n_images} training frames, {len(rows)} axis records, {len(planes)} planes", flush=True)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--bank", type=Path, required=True)
    cli.add_argument("--folds", type=Path, default=Path("external/SEM-FASTGym/configs/folds_cv5.json"))
    cli.add_argument("--fold", type=int, default=0, choices=range(5))
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    run(cli.parse_args())
