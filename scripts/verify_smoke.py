"""Independently recompute saved validation predictions and check matched episode accounting."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def read(folder, stem):
    return json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))


def verify(folder):
    report = read(folder, "metrics")
    config = read(folder, "config")
    starts = read(folder, "starts")
    for name in ("starts", "split"):
        digest = sha256((folder / f"{name}.json").read_bytes()).hexdigest()
        assert digest == report[name + "_sha256"]
    assert report["id"] == folder.name
    assert report["attempts"] == len(starts)
    assert report["eligible"] == sum(s["eligible"] for s in starts)
    with np.load(folder / "offline.npz", allow_pickle=False) as data:
        rows = [s for s in starts if s["eligible"]]
        valid = np.array([s["role"] == "validation" for s in rows])
        target = -np.array([s["start"] for s in rows])
        np.testing.assert_array_equal(target, data["initial_correction"])
        for arm, metrics in report["offline"].items():
            x = data[arm][valid]
            z = (x - data[arm + "_mean"]) / data[arm + "_scale"]
            pred = z @ data[arm + "_coef"].T + data[arm + "_intercept"]
            np.testing.assert_allclose(pred, data[arm + "_validation_prediction"])
            if arm == "train_mean":
                np.testing.assert_allclose(pred, np.broadcast_to(target[~valid].mean(0), pred.shape))
            assert metrics["n"] == len(pred)
            mae = np.abs(pred - target[valid]).mean(0)
            np.testing.assert_allclose(mae, [metrics["axes"][axis]["mae"] for axis in "ZXY"])
            assert np.isclose(mae.sum(), metrics["mean_l1"])
            assert metrics["exact_n"] == (np.rint(pred) == target[valid]).all(axis=1).sum()
    if report["mode"] == "real_development":
        manifest = read(folder, "controller_starts")
        controllers = read(folder, "controllers")
        assert set(map(int, controllers)) == set(config["controller_budgets"])
        reference = None
        for budget, arms in controllers.items():
            keys = [(s["volume"], tuple(s["start"])) for s in manifest if s["budget"] == int(budget)]
            assert len(keys) == len(set(keys)) > 0
            assert reference is None or keys == reference
            reference = keys
            for arm, result in arms.items():
                episodes = result["episodes"]
                assert keys == [(r["volume_id"], tuple(r["start_offset"])) for r in episodes]
                assert result["n_episodes"] == len(episodes)
                for r in episodes:
                    assert r["steps"] <= int(budget) == r["max_steps"]
                    assert r["frames"] == 1 + sum(step["fresh"] for step in r["trace"])
                    assert r["steps"] == r["frames"] + (r["outcome"] == "left_area")
                    stop = r["trace"][-1]["stop_reason"] in ("policy", "budget")
                    assert r["success"] == (stop and r["final_offset"] == [0, 0, 0])
                assert result["success_n"] == sum(r["success"] for r in episodes)
                assert result["mean_frames"] == np.mean([r["frames"] for r in episodes])
    print(folder.name, "OK")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    for folder in cli.parse_args().folders:
        verify(folder)
