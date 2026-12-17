"""Gymnasium environment for full-history PPO on the original raw-image simulator."""

import gymnasium as gym

from sem_fastgym import SEMSimulator
from sem_fastgym.simulator import TRUNCATED

from .actions import build_actions
from .config import Experiment
from .observations import Observer
from .rewards import OracleReward
from .tables import TableExtractor, TableSimulator, load_tables


class HistoryEnv(gym.Env):
    def __init__(self, config: Experiment, tables=None, split="train"):
        super().__init__()
        volumes = config.volumes(split)
        self.sim = (SEMSimulator if tables is None else TableSimulator)(
            config.dataset_root, volume_ids=volumes,
            max_steps=config.max_steps, open_world_margin=config.open_world_margin,
        )
        self.actions = build_actions(**config.actions)
        self.observer = Observer(config, config.training.cache_size)
        if tables is not None:
            if config.spectral_fit is not None:
                raise ValueError("spectral_fit needs images and cannot use feature tables")
            self.observer.extractor = TableExtractor(
                self.observer.extractor, self.sim, load_tables(tables, volumes))
        self.oracle = OracleReward(config.reward)
        self.observation_space = self.observer.memory.space
        self.action_space = self.actions.space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        image = self.sim.reset(
            volume_id=options.get("volume_id"), start=options.get("start"),
            seed=int(self.np_random.integers(0, 2**31 - 1)),
        )
        self.oracle.reset(self.sim)
        self.observer.reset()
        return self.observer.acquire(image, self.sim.rel_pos), {}

    def step(self, action):
        if self.sim.done or self.sim.steps == 0:
            raise gym.error.ResetNeeded("Call reset before starting another episode")
        move = self.actions.decode(action)
        invalid = False
        if move.stop:
            self.sim.stop()
        else:
            image, _, step_info = self.sim.step(*move.delta)
            invalid = step_info["invalid_action"]

        # Both left_area and truncated return the previous image. Neither is
        # another measurement, even when the official step count increases.
        if self.sim.done:
            observation = self.observer.memory.policy_view()
        else:
            observation = self.observer.acquire(image, self.sim.rel_pos)
        reward, components = self.oracle.after_step(self.sim, move.stop, invalid)
        truncated = self.sim.outcome == TRUNCATED
        info = {
            "steps": self.sim.steps,
            "acquisitions": len(self.observer.memory.records),
            "reward_components": components,
            "outcome": self.sim.outcome,
        }
        return observation, reward, self.sim.done and not truncated, truncated, info
