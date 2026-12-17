"""PNG reports of exact STOP rates from completed simulator evaluations."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter


def _heatmap(ax, rows, columns, rates, *, x_label, column_label=str, label_stride=1, edges=None):
    percentages = np.array([[100 * rates.get((row, col), math.nan) for col in columns] for row in rows])
    cmap = colormaps["YlGnBu"].with_extremes(bad="#edf0f2")
    positions = range(len(columns)) if edges is None else columns
    if edges is None:
        image = ax.imshow(percentages, cmap=cmap, vmin=0, vmax=100, aspect="auto", interpolation="nearest")
    else:
        boundaries = np.arange(len(rows) + 1) - 0.5
        image = ax.pcolormesh(edges, boundaries, percentages, cmap=cmap, vmin=0, vmax=100)
        ax.set_ylim(len(rows) - 0.5, -0.5)
    labels = range(0, len(columns), label_stride)
    ax.set_xticks([positions[i] for i in labels], [column_label(columns[i]) for i in labels],
                  rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(x_label)
    ax.tick_params(length=0, pad=6, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), value in np.ndenumerate(percentages):
        ax.text(positions[j], i, f"{value:.1f}" if np.isfinite(value) else "–",
                ha="center", va="center", fontsize=8,
                color="white" if value >= 62 else "#132a34")
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.025, pad=0.025)
    colorbar.set_label("Exact STOP (%)")
    colorbar.outline.set_visible(False)


def _save(figure, path):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as temp:
        image = Path(temp) / path.name
        figure.savefig(image, dpi=150, facecolor="white")
        image.replace(path)


def write_volume_report(output, summary, split, budget):
    names = list(summary)
    volumes = sorted({volume for row in summary.values() for volume in row["per_volume"]})
    rates = {(volume, name): data["exact_success"] for name, row in summary.items()
             for volume, data in row["per_volume"].items()}
    episodes = summary[names[0]]["n_episodes"]
    figure = Figure(figsize=(max(7.5, len(names) * 1.15 + 2), max(4, len(volumes) * 0.32 + 2)),
                    layout="constrained")
    ax = figure.subplots()
    split_label = "Validation" if split == "val" else split.title()
    ax.set_title(f"{split_label} success by volume  /  {episodes:,} starts per controller  /  {budget} frames",
                 loc="left", fontweight="bold", color="#17313e", pad=15)
    _heatmap(ax, volumes, names, rates, x_label="Controller")
    _save(figure, output)


def write_checkpoint_report(output, rows, volume_rates, budget, reference=None):
    measured = [row for row in rows.values() if row["status"] == "evaluated"]
    if not measured:
        figure = Figure(figsize=(7, 2.5), layout="constrained")
        ax = figure.subplots()
        ax.text(0.5, 0.5, "No evaluated checkpoints", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        _save(figure, output)
        return
    names = list(dict.fromkeys(row["controller"] for row in measured))
    val_names = [name for name in names if any(controller == name for _, controller in volume_rates)]
    first = min(row["timesteps"] for row in measured)
    last = max(row["timesteps"] for row in measured)
    steps = sorted({row["timesteps"] for row in rows.values() if first <= row["timesteps"] <= last})
    volumes = sorted({volume for rates in volume_rates.values() for volume in rates})
    table_height = max(2.4, len(volumes) * 0.27 + 1.1)
    figure = Figure(figsize=(max(10, len(steps) * 0.4 + 2), 4.0 + table_height * len(val_names)),
                    layout="constrained")
    axes = figure.subplots(len(val_names) + 1, 1, squeeze=False,
                          gridspec_kw={"height_ratios": [3.7] + [table_height] * len(val_names)})[:, 0]
    curve = axes[0]
    formatter = EngFormatter()
    for split, label, color in (("train", "Train", "#a2631b"), ("val", "Validation", "#087878")):
        for name in names:
            samples = [rows.get((step, split, name), {}).get("exact_success", math.nan) for step in steps]
            if not any(math.isfinite(value) for value in samples):
                continue
            reserve = name.endswith("_reserve")
            curve.plot(steps, np.array(samples) * 100, marker="x" if reserve else "o",
                       markersize=4, color=color, linestyle=":" if reserve else "--" if split == "train" else "-",
                       label=f"{label} + Reserve" if reserve else label)
            if split == "val":
                best = max((i for i, value in enumerate(samples) if math.isfinite(value)), key=samples.__getitem__)
                curve.scatter(steps[best], 100 * samples[best], s=95, facecolors="none",
                              edgecolors=color, linewidths=1.5, zorder=4)
    if reference is not None:
        name, rate = reference
        curve.axhline(100 * rate, color="#687980", linestyle=":",
                      label=f"{name} on validation ({rate:.1%})")
    counts = {row["split"]: row["n_episodes"] for row in measured}
    starts = "  ·  ".join(f"{label}: {counts[split]:,} starts"
                          for split, label in (("train", "Train"), ("val", "Validation")) if split in counts)
    figure.suptitle(f"{Path(output).parent.name}  /  Checkpoint performance  /  {budget} frames\n{starts}",
                    fontweight="bold", color="#17313e", ha="left", x=0.025)
    curve.set_ylabel("Exact STOP (%)")
    curve.set_ylim(0, 105)
    curve.grid(axis="y", alpha=0.25)
    curve.spines[["top", "right"]].set_visible(False)
    curve.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, frameon=False, fontsize=9)
    curve.xaxis.set_major_formatter(formatter)
    if first == last:
        padding = max(1, first * 0.02)
        edges = [first - padding, first + padding]
    else:
        midpoints = [(left + right) / 2 for left, right in zip(steps, steps[1:])]
        edges = [2 * first - midpoints[0], *midpoints, 2 * last - midpoints[-1]]
    curve.set_xlim(edges[0], edges[-1])
    tick_indices = np.linspace(0, len(steps) - 1, min(len(steps), 10), dtype=int)
    curve.set_xticks([steps[i] for i in tick_indices])
    curve.set_xlabel("Training timesteps")

    for ax, name in zip(axes[1:], val_names):
        rates = {(volume, step): value for step in steps
                 for volume, value in volume_rates.get((step, name), {}).items()}
        ax.set_title(f"Validation by volume  /  {name}", loc="left",
                     fontweight="bold", color="#17313e", pad=12)
        _heatmap(ax, volumes, steps, rates, x_label="Training timesteps", column_label=formatter,
                 label_stride=max(1, math.ceil(len(steps) / 30)), edges=edges)
    _save(figure, output)
