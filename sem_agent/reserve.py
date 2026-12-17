"""Wrap a full13 policy with budget-aware return and local STOP verification."""

import math

from .actions import Action, ActionTable, STOP
from .controllers import Controller


def _axis_move(axis, distance):
    return Action(*(distance if index == axis else 0 for index in range(3)))


def _destination(position, action):
    return tuple(value + delta for value, delta in zip(position, action.delta))


def _score(features):
    return sum(math.log(max(1e-8, float(value))) for value in features)


class Reserve:
    def __init__(self, base):
        if isinstance(base, Controller):
            actions = base.policy.actions
            if not isinstance(actions, ActionTable) or actions.table != ActionTable(mode="axis").table:
                raise ValueError("Reserve requires axis actions with limit=2")
            if base.observer.extractor.signed:
                raise ValueError("Reserve requires unsigned image features")
        self.base = base

    def run(self, episode):
        self.base.reset(episode)
        seen = {}
        while not episode.done:
            action, features = self.base.decide(episode)
            position = episode.position
            seen[position] = _score(features)
            if action.stop:
                break
            best = max(seen, key=seen.get)
            proposed = _destination(position, action)
            return_cost = sum((abs(a - b) + 1) // 2 for a, b in zip(proposed, best))
            if 1 + return_cost <= episode.max_steps - episode.acquisitions:
                episode.apply(action, features)
                continue
            for axis, target in enumerate(best):
                while episode.position[axis] != target:
                    distance = target - episode.position[axis]
                    episode.apply(_axis_move(axis, max(-2, min(2, distance))))
                    if episode.done:
                        return
            break
        if not episode.done:
            self._verify_stop(episode, seen)

    def _verify_stop(self, episode, seen):
        position = episode.position
        neighbors = [_axis_move(axis, delta) for axis in range(3) for delta in (-1, 1)]
        missing = [action for action in neighbors if _destination(position, action) not in seen]
        if episode.max_steps - episode.acquisitions >= 2 * len(missing) + 1:
            for action in missing:
                episode.apply(action)
                if episode.done:
                    return
                seen[episode.position] = _score(self.base.measure(episode.image))
                episode.apply(Action(*(-delta for delta in action.delta)))
                if episode.done:
                    return
            winner = max(neighbors, key=lambda action: seen[_destination(position, action)])
            if seen[_destination(position, winner)] > seen[position]:
                episode.apply(winner)
                if episode.done:
                    return
        episode.apply(STOP)
