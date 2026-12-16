"""Small deployment and Ridge wiring check, using the public simulator benchmark."""
import importlib.util
from time import perf_counter

import numpy as np

from .regression import command, design


class RidgeController:
    """One correction estimate anchored at reset, then bounded joint moves."""

    def __init__(self, extractor, model, probe=None):
        self.ext = extractor
        self.model = model
        self.probe = probe
        self.first = self.target = None

    def decide(self, image, position, delta):
        if self.target is None:
            current = self.ext.extract(image)
            if self.probe is not None and self.first is None:
                self.first = current
                return self.probe, design(current).tolist()
            pair = None
            if self.probe is not None:
                pair = self.ext.compare(current, self.first, applied_delta=delta)
            vector = design(current, pair)
            estimate = self.model.predict(vector[None])[0]
            self.target = command(estimate, (0, 0, 0))
            observed = vector.tolist()
        else:
            observed = None
        move = tuple(map(int, np.clip(self.target - position, -2, 2)))
        return (move if any(move) else None), observed


def onnx_factory(upstream):
    path = upstream / "scripts" / "afas_rl_v2.py"
    spec = importlib.util.spec_from_file_location("afas_rl_v2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actor = module.RLPolicy(upstream / "pretrained" / "plain47_64_64_32")

    class Deployment:
        def __init__(self):
            self.builder = module.ObservationBuilder(actor.meta)

        def decide(self, image, position, delta):
            obs = self.builder.build(actor.features(image), step_delta=delta)
            action = actor.act(obs)
            if action == actor.stop_action:
                return None, obs.tolist()
            axis, amount = actor.moves[action]
            return tuple(amount if a == axis else 0 for a in "ZXY"), obs.tolist()

    return Deployment


def episode(sim, policy):
    """The benchmark has already reset. A terminal failed acquisition has no observation."""
    trace = []
    position = tuple(sim.rel_pos)
    delta = (0, 0, 0)
    frames = 1
    while True:
        t = perf_counter()
        if sim.steps_remaining == 0:
            move, observation, reason = None, None, "budget"
        else:
            move, observation = policy.decide(sim.image, position, delta)
            reason = "policy" if move is None else None
        decision_s = perf_counter() - t
        row = dict(step=sim.steps, position=position, remaining=sim.steps_remaining,
                   requested=move, observation=observation, stop_reason=reason,
                   decision_s=decision_s)
        trace.append(row)
        t = perf_counter()
        if move is None:
            sim.stop()
            row.update(applied=None, simulator_s=perf_counter() - t, fresh=False)
            break
        if (len(move) != 3 or not any(move) or
                any(type(i) is not int or abs(i) > 2 for i in move)):
            raise ValueError("Invalid joint move")
        _, done, _ = sim.step(*move)
        delta = tuple(int(a - b) for a, b in zip(sim.rel_pos, position, strict=True))
        row.update(applied=delta, simulator_s=perf_counter() - t, fresh=not done)
        if done:
            break
        position = tuple(sim.rel_pos)
        frames += 1
    return {"frames": frames, "trace": trace}


def matched_check(root, upstream, volumes, config, ext, models):
    from sem_fastgym import evaluate_controller

    factories = {
        "onnx_all40": onnx_factory(upstream),
        "single": lambda: RidgeController(ext, models["single"]),
        "pair": lambda: RidgeController(ext, models["pair"], tuple(config["probe"])),
    }
    reference = None
    results = {}
    for name, factory in factories.items():
        traces = []

        def controller(sim):
            traces.append(episode(sim, factory()))

        t = perf_counter()
        report = evaluate_controller(
            controller, root, volumes=volumes, seed=config["seed"],
            max_steps=config["controller_budget"], open_world_margin=config["margin"],
            max_starts_per_volume=config["controller_starts_per_volume"])
        report["wall_s"] = perf_counter() - t
        keys = [(r["volume_id"], r["start_offset"]) for r in report["episodes"]]
        if len(set(keys)) != len(keys) or reference is not None and keys != reference:
            raise RuntimeError("Episode alignment failed")
        reference = keys
        for result, trace in zip(report["episodes"], traces, strict=True):
            result.update(trace)
            if result["steps"] != result["frames"] + (result["outcome"] == "left_area"):
                raise RuntimeError("Acquisition accounting mismatch")
        frames = [r["frames"] for r in report["episodes"]]
        successful = [r["frames"] for r in report["episodes"] if r["success"]]
        report.update(mean_frames=float(np.mean(frames)), median_frames=float(np.median(frames)),
                      success_n=len(successful),
                      success_mean_frames=float(np.mean(successful)) if successful else None)
        results[name] = report
    return results
