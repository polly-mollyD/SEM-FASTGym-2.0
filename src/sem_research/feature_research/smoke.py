"""Run a small reproducible single-frame vs +Z relative Ridge diagnostic."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import yaml

from sem_research.features import FeatureConfig, FeatureExtractor
from .artifacts import checksum, environment, output_dir, write_json
from .dataset import grid_for, sample, split
from .evaluation import matched_check
from .regression import design, estimator, metrics


def cache_check(ext, image):
    with TemporaryDirectory() as tmp:
        cached = FeatureExtractor(ext.schema.config, cache_dir=tmp)
        cold = cached.extract(image)
        t = perf_counter()
        for _ in range(10):
            hit = cached.extract(image)
        elapsed = (perf_counter() - t) / 10
        np.testing.assert_array_equal(hit.values, cold.values)
        np.testing.assert_array_equal(hit.valid, cold.valid)
        return elapsed


def collect(root, partition, config, ext):
    rng = np.random.default_rng(config["seed"])
    probe = tuple(config["probe"])
    starts, records, times = [], [], dict(load_s=0.0, extract_s=0.0, compare_s=0.0)
    digest = sha256()
    for role in ("train", "validation"):
        for vid in partition[role]:
            grid = grid_for(root, vid, config["seed"])
            for p in sample(grid.offsets(), config["starts_per_volume"], rng):
                q = tuple(a + b for a, b in zip(p, probe, strict=True))
                eligible = grid.inside(q)
                starts.append(dict(role=role, volume=vid, start=p, endpoint=q, eligible=eligible))
                if not eligible:
                    continue
                pair = []
                for point in (p, q):
                    t = perf_counter()
                    image = grid.image(point)
                    times["load_s"] += perf_counter() - t
                    digest.update(image.tobytes())
                    t = perf_counter()
                    pair.append(ext.extract(image))
                    times["extract_s"] += perf_counter() - t
                    if "hit_s" not in times:
                        times["hit_s"] = cache_check(ext, image)
                t = perf_counter()
                delta = ext.compare(pair[1], pair[0], applied_delta=probe)
                times["compare_s"] += perf_counter() - t
                records.append((len(starts) - 1, pair[0], pair[1], delta))
    if not records:
        raise ValueError("No eligible +Z pairs")
    times["uncached_frame_s"] = times["extract_s"] / (2 * len(records))
    return starts, records, times, digest.hexdigest()


def fit_models(path, starts, records, config):
    indices, first, second, relative = zip(*records)
    train = np.array([starts[i]["role"] == "train" for i in indices])
    validation = ~train
    if not train.any() or not validation.any():
        raise ValueError("Need train and validation examples")
    target = -np.array([starts[i]["start"] for i in indices])
    arrays = {"start_rows": indices, "initial_correction": target,
              "second": [design(x) for x in second],
              "counts": [[a.frequency_counts, b.frequency_counts] for a, b in zip(first, second)]}
    models, results = {}, {}
    for arm, x in {
        "train_mean": np.zeros((len(first), 1)),
        "single": np.stack([design(a) for a in first]),
        "pair": np.stack([design(a, d) for a, d in zip(first, relative, strict=True)]),
    }.items():
        model = estimator(config["alpha"])
        t = perf_counter()
        model.fit(x[train], target[train])
        fit_s = perf_counter() - t
        t = perf_counter()
        yhat = model.predict(x[validation])
        prediction_s = perf_counter() - t
        models[arm] = model
        report = metrics(target[validation], yhat)
        # A constant design with unpenalized intercept gives the training-mean reference.
        empty = arm == "train_mean"
        report.update(fit_s=fit_s, batch_prediction_s=prediction_s, n_train=int(train.sum()),
                      inputs=0 if empty else x.shape[1], frames=2 if arm == "pair" else 1,
                      validation_valid_fraction=None if empty else
                      float(x[validation, x.shape[1] // 2:].mean()))
        if empty:
            np.testing.assert_allclose(yhat, np.broadcast_to(target[train].mean(axis=0), yhat.shape))
        volumes = np.array([starts[i]["volume"] for i in indices])[validation]
        report["per_volume"] = {v: metrics(target[validation][volumes == v], yhat[volumes == v])
                                for v in sorted(set(volumes.tolist()))}
        results[arm] = report
        arrays[arm] = x
        arrays[arm + "_validation_prediction"] = yhat
        scaler, regression = model.steps[0][1], model.steps[1][1]
        for key, value in [("mean", scaler.mean_), ("scale", scaler.scale_),
                           ("coef", regression.coef_), ("intercept", regression.intercept_)]:
            arrays[f"{arm}_{key}"] = value
    np.savez_compressed(path / "offline.npz", **arrays)
    return models, results


def markdown(report, controllers):
    rows = [f"# {report['mode']} smoke check", "", f"Run `{report['id']}`.",
            "Development diagnostic only. No feature selection or transfer claim.", "",
            "## Offline correction at the initial frame", "",
            "All arms use identical starts with an available +Z endpoint. "
            "The control predicts the training mean without image input. "
            "The single model uses initial values and the pair model uses relative values. Both include masks. "
            "Errors are continuous lattice steps. Exact prediction uses nearest even rounding.", "",
            "| Arm | Train | Validation | Z MAE | X MAE | Y MAE | Mean L1 | Exact |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, r in report["offline"].items():
        mae = " | ".join(f"{r['axes'][a]['mae']:.4f}" for a in "ZXY")
        rows.append(f"| {arm} | {r['n_train']} | {r['n']} | {mae} | {r['mean_l1']:.4f} | "
                    f"{r['exact_n']}/{r['n']} |")
    rows.extend(["", f"Eligible pairs across splits: {report['eligible']}/{report['attempts']}. "
                 "Excluded starts are marked in `starts.json`. This filter is offline only.",
                 "", "The +Z endpoint requirement excludes starts on the positive Z face. "
                 "Changing both observation count and encoding prevents attribution to the probe alone.",
                 "", f"Uncached extraction averaged {1000*report['times']['uncached_frame_s']:.3f} ms "
                 f"per frame. Ten warm reads of the first frame averaged "
                 f"{1000*report['times']['hit_s']:.3f} ms per read."])
    if controllers:
        rows.extend(["", "## Simulator wiring check", "",
                     "Separate unfiltered starts. ONNX is the all-volume in-domain reference. "
                     "Ridge estimates one target and follows it with bounded joint moves. "
                     "Every controller explicitly stops at the last available frame unless already terminated.",
                     "", "| Budget | Policy | Exact STOP | Mean steps | Mean fresh frames |",
                     "|---:|---|---:|---:|---:|"])
        for budget, reports in controllers.items():
            for arm, r in reports.items():
                rows.append(f"| {budget} | {arm} | {r['success_n']}/{r['n_episodes']} | "
                            f"{r['mean_steps']:.3f} | {r['mean_frames']:.3f} |")
    return "\n".join(rows) + "\n"


def run(args):
    config = yaml.safe_load(args.experiment.read_text(encoding="utf-8"))
    if config["probe"] != [1, 0, 0]:
        raise ValueError("This smoke protocol uses a single +Z probe")
    ext = FeatureExtractor(FeatureConfig.load(args.features))
    folds = args.upstream / "configs" / "folds_cv5.json"
    partition = split(config, args.data, folds)
    if set(partition["train"]) & set(partition["validation"]):
        raise ValueError("Overlapping train and validation volumes")
    mode = "synthetic" if args.data is None else "real_development"
    out = output_dir(args.output, mode)
    write_json(out / "config.json", config)
    write_json(out / "split.json", partition)
    write_json(out / "environment.json", environment())
    (out / "schema.json").write_text(ext.schema.serialize(), encoding="utf-8")
    starts, records, times, pixels = collect(args.data, partition, config, ext)
    write_json(out / "starts.json", starts)
    models, offline = fit_models(out, starts, records, config)
    report = dict(id=out.name, mode=mode, argv=sys.argv, times=times, offline=offline,
                  attempts=len(starts), eligible=len(records), skipped=len(starts) - len(records),
                  estimator="StandardScaler + Ridge(cholesky)", anchor="initial", schema=ext.digest,
                  scalars=len(ext.feature_names()), ordered_pixels_sha256=pixels,
                  split_sha256=checksum(out / "split.json"), starts_sha256=checksum(out / "starts.json"))
    controllers = None
    if args.data is not None:
        report["manifest_sha256"] = checksum(args.data / "volumes.csv")
        report["folds_sha256"] = checksum(folds)
        archive = args.data / "SEM-FASTGym_v1.0.zip"
        report["archive_sha256"] = checksum(archive) if archive.exists() else None
        controllers = {}
        keys = []
        for budget in config["controller_budgets"]:
            reports = matched_check(args.data, args.upstream, partition["validation"],
                                    dict(config, controller_budget=budget), ext, models)
            controllers[budget] = reports
            keys.extend(dict(volume=r["volume_id"], start=r["start_offset"], seed=config["seed"],
                             budget=budget, margin=config["margin"])
                        for r in reports["single"]["episodes"])
        write_json(out / "controllers.json", controllers)
        write_json(out / "controller_starts.json", keys)
        report["controller_starts_sha256"] = checksum(out / "controller_starts.json")
    write_json(out / "metrics.json", report)
    summary = markdown(report, controllers)
    (out / "report.md").write_text(summary, encoding="utf-8")
    print(out, summary, sep="\n")
    return out


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, help="Omit for a labelled synthetic fixture")
    cli.add_argument("--upstream", type=Path, default=Path("external/SEM-FASTGym"))
    cli.add_argument("--features", type=Path, default=Path("configs/features.yaml"))
    cli.add_argument("--experiment", type=Path, default=Path("configs/experiments.yaml"))
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
