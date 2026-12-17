"""Inference on an already reset simulator. No Gym rewards or hidden state access."""

from functools import partial
from hashlib import sha256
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
        self.reset(episode)
        while not episode.done:
            action, features = self.decide(episode)
            episode.apply(action, features)

    def reset(self, episode):
        if self.observer.memory.max_steps != episode.max_steps:
            raise ValueError("The controller budget must match the simulator's max_steps")
        self.observer.reset()

    def decide(self, episode):
        observation = self.observer.acquire(episode.image, episode.position)
        return self.policy.predict(observation), self.observer.memory.records[-1].features.values

    def measure(self, image):
        return self.observer.extractor.extract(image).values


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

    def __init__(self, bundle=None):
        from scripts import afas_rl_v2

        self.backend = afas_rl_v2
        self.policy = afas_rl_v2.RLPolicy(bundle)
        self.feature_cache = {}
        self.table = ActionTable(mode="axis")
        if self.policy.stop_action != 0 or set(self.policy.moves) != set(range(1, 13)):
            raise ValueError("Expected an ONNX bundle with full13 actions")
        for idx, (axis, delta) in self.policy.moves.items():
            expected = tuple(delta if a == axis else 0 for a in "ZXY")
            if self.table.decode(idx).delta != expected:
                raise ValueError("ONNX bundle move mapping differs from full13")

    def run(self, episode):
        self.reset(episode)
        while not episode.done:
            action, features = self.decide(episode)
            episode.apply(action, features)

    def reset(self, episode):
        self.builder = self.backend.ObservationBuilder(self.policy.meta)
        self.previous = episode.position

    def measure(self, image):
        roi = self.backend.prepare_roi(image, self.policy.image_hw)
        key = (roi.shape, sha256(np.ascontiguousarray(roi)).digest())
        values = self.feature_cache.get(key)
        if values is None:
            values = tuple(self.policy.features(roi).tolist())
            if len(self.feature_cache) >= 32768:
                del self.feature_cache[next(iter(self.feature_cache))]
            self.feature_cache[key] = values
        return values

    def decide(self, episode):
        features = self.measure(episode.image)
        applied = tuple(x - y for x, y in zip(episode.position, self.previous))
        obs = self.builder.build(features, step_delta=applied)
        self.previous = episode.position
        return self.table.decode(self.policy.act(obs)), features


class _IndexedMeasures:
    def __init__(self, episode, name):
        self.episode = episode
        self.name = name

    def __getitem__(self, position):
        return self.episode.cached_measure(self.name, position)


class _AuthorEpisode:
    """Adapt author baseline measurement calls to budgeted simulator acquisitions."""

    _ONG_NAMES = ("P", "R12", "R34", "S12", "S34")

    def __init__(self, episode):
        self.episode = episode
        self.pos = episode.position
        self.start = episode.position
        self._start_unread = True
        self._images = {self.start: episode.image}
        self._measurements = {}
        self.table = {
            f"ong3__{name}": _IndexedMeasures(self, f"ong3__{name}")
            for name in self._ONG_NAMES
        }

    @staticmethod
    def clip(position):
        return tuple(int(round(float(value))) for value in position)

    def index(self, position):
        return self.clip(position)

    def move(self, position):
        self.pos = self.clip(position)
        return self.pos

    def _acquire(self, position):
        position = self.clip(position)
        if self._start_unread and position == self.start:
            self._start_unread = False
            return self._images[position]
        image = self.episode.acquire_at(position)
        self._images[position] = image
        return image

    def _measure(self, position, name):
        position = self.clip(position)
        image = self._images.get(position)
        if image is None:
            raise RuntimeError(f"Baseline requested an unacquired measurement at {position}")
        values = self._measurements.setdefault(position, {})

        if name in values:
            return values[name]

        if name in ("measure__variance", "measure__normvar"):
            gray = image.astype(np.float64)
            mean, variance = float(gray.mean()), float(gray.var())
            values["measure__variance"] = variance
            values["measure__normvar"] = variance / max(mean, 1e-9) ** 2
        elif name == "measure__variance_med3":
            import cv2

            median = cv2.medianBlur(image, 3)
            values["measure__variance_med3"] = float(median.astype(np.float64).var())
        elif name.startswith("ong3__"):
            import cv2
            from baselines.tables import ong_counts

            median = cv2.medianBlur(image, 3)
            values.update({f"ong3__{key}": data for key, data in ong_counts(median).items()})
        elif name.startswith("measure__"):
            from baselines.tables import scalar_measures

            values.update({
                f"measure__{key}": value
                for key, value in scalar_measures(image).items()
            })
            if name == "measure__polar_total":
                from baselines.tables_open import POLAR
                from sem_fastgym.features import PolarConfig, fft_polar_features

                values[name] = float(
                    fft_polar_features(image, polar=PolarConfig.from_dict(POLAR))[0]
                )
        else:
            raise KeyError(name)

        return values[name]

    def value(self, name, position):
        position = self.clip(position)
        self._acquire(position)
        return self._measure(position, name)

    def cached_measure(self, name, position):
        return self._measure(position, name)


class AuthorBaseline:
    """Run a non-learned author method using its first declared parameter set."""

    def __init__(self, name, seed=0):
        self.name = name
        self.seed = seed
        self._episode_index = 0

    def run(self, episode):
        from baselines.methods import METHODS

        spec = METHODS[self.name]
        method = spec["fn"]
        if method is None or spec.get("fit") or not spec.get("grid"):
            raise ValueError(f"{self.name} is not a directly runnable non-learned baseline")
        params = dict(spec["grid"][0])
        baseline_episode = _AuthorEpisode(episode)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self._episode_index]))
        self._episode_index += 1
        try:
            final = baseline_episode.clip(method(baseline_episode, params, rng))
            if not episode.done and final != episode.position:
                episode.acquire_at(final)
            if not episode.done:
                episode.apply(STOP)
        except EpisodeDone:
            return


AUTHOR_BASELINES = (
    "stop_at_start",
    "random_sampling",
    "coordinate_sweep",
    "hill_climb",
    "quadratic_line_search",
    "nelder_mead",
    "ong1997",
    "beacon",
    "gpr_exploit",
)

BASELINES = {
    "onnx_all40": OnnxReference,
    **{name: partial(AuthorBaseline, name) for name in AUTHOR_BASELINES},
}
