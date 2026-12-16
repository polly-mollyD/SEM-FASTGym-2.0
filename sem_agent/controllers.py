"""Inference on an already reset simulator. No Gym rewards or hidden state access."""

from time import perf_counter

import numpy as np

from sem_fastgym import EpisodeDone, SEMSimulator

from .actions import STOP, Action, ActionTable, FactorizedActions
from .config import Experiment
from .observations import Observer


class Policy:
    """Map a policy-safe snapshot to the public integer action contract."""

    def __init__(self, model, actions: ActionTable | FactorizedActions):
        self.model = model
        self.actions = actions

    def predict(self, observation, deterministic=True) -> Action:
        index, _ = self.model.predict(observation, deterministic=deterministic)
        return self.actions.decode(np.asarray(index).item() if np.ndim(index) == 0 else index)


class Controller:
    """Callable for sem_fastgym.evaluate_controller in simulator mode."""

    def __init__(self, policy: Policy, config: Experiment):
        self.policy = policy
        self.observer = Observer(config)

    def __call__(self, sim: SEMSimulator):
        self.run(Episode(sim))
        return sim.result

    def run(self, episode):
        memory = self.observer.memory
        if memory.max_steps != episode.max_steps:
            raise ValueError("The controller budget must match the simulator's max_steps")
        self.observer.reset()
        while not episode.done:
            observation = self.observer.acquire(episode.image, episode.position)
            action = self.policy.predict(observation)
            episode.apply(action, memory.records[-1].features.values)


class Episode:
    """Charge each request to the simulator and optionally record its observable trace."""

    def __init__(self, sim: SEMSimulator, trace=False):
        if sim.steps != 1 or sim.done:
            raise ValueError("Expected a simulator freshly reset by the evaluator")
        self._sim = sim
        self.image = sim.image
        self.max_steps = sim.max_steps
        self.position = sim.rel_pos
        self.done = False
        self.acquisitions = 1
        self.decisions = 0
        self.decision_seconds = self.simulator_seconds = 0.0
        self.trace = [] if trace else None
        self._start = perf_counter()

    def apply(self, action: Action, features=None):
        self._execute(action.delta, action.stop, features)

    def _execute(self, delta, stop, features=None):
        sim = self._sim
        previous = self.position
        remaining = sim.steps_remaining
        before = perf_counter()
        if stop:
            sim.stop()
        else:
            image, done, _ = sim.step(*delta)
            if not done:
                self.image = image
                self.acquisitions += 1
        after = perf_counter()
        self.done = sim.done
        self.position = sim.rel_pos
        self.decisions += 1
        self.decision_seconds += before - self._start
        self.simulator_seconds += after - before
        if self.trace is not None:
            self.trace.append({
                "position": previous, "remaining": remaining,
                "requested": {"delta": delta, "stop": stop},
                "applied": tuple(x - y for x, y in zip(self.position, previous)),
                "acquired": not self.done, "features": features,
                "decision_ms": 1000 * (before - self._start),
                "simulator_ms": 1000 * (after - before),
            })
        self._start = perf_counter()

    def acquire_at(self, position):
        delta = tuple(x - y for x, y in zip(position, self.position))
        # Classical methods can request repeat acquisitions. Never make one free.
        self._execute(delta, False)
        if self.done:
            raise EpisodeDone(self._sim.result)
        return self.image


class OnnxReference:
    """Use the authors' deployment code for ROI, features, history, logits and moves."""

    def __init__(self):
        from scripts import afas_rl_v2

        self.backend = afas_rl_v2
        self.policy = afas_rl_v2.RLPolicy()
        self.table = ActionTable(mode="axis")
        for idx, (axis, delta) in self.policy.moves.items():
            expected = tuple(delta if a == axis else 0 for a in "ZXY")
            if self.table.decode(idx).delta != expected:
                raise ValueError("ONNX bundle move mapping differs from full13")

    def run(self, episode):
        builder = self.backend.ObservationBuilder(self.policy.meta)
        previous = episode.position
        while not episode.done:
            roi = self.backend.prepare_roi(episode.image, self.policy.image_hw)
            features = self.policy.features(roi)
            applied = tuple(x - y for x, y in zip(episode.position, previous))
            obs = builder.build(features, step_delta=applied)
            previous = episode.position
            episode.apply(self.table.decode(self.policy.act(obs)), features.tolist())


class HillClimb:
    """Run the original greedy search, charging the final return to the chosen point."""

    def run(self, episode):
        from baselines.methods import hill_climb

        class Measurements:
            pos = episode.position
            first = True

            def value(self, name, pos):
                if name != "measure__variance":
                    raise ValueError(name)
                if self.first and pos == episode.position:
                    self.first = False
                    return episode.image.var()
                return episode.acquire_at(pos).var()

            def move(self, pos):
                self.pos = pos
                return pos

        try:
            best = hill_climb(Measurements(), {"measure": "variance", "steps": (1,)}, None)
            if best != episode.position:
                episode.acquire_at(best)
            episode.apply(STOP)
        except EpisodeDone:
            # acquire_at already charged the out-of-area or over-budget attempt.
            return


BASELINES = {"onnx_all40": OnnxReference, "hill_climb": HillClimb}
