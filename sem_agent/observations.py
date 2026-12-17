"""The observation boundary shared by training and inference."""

from .config import Experiment
from .features import FeatureExtractor
from .memory import EpisodeMemory
from .spectral import SpectralFit


class Observer:
    def __init__(self, config: Experiment, cache_size=0):
        self.extractor = FeatureExtractor(config.features, cache_size=cache_size)
        if config.encoder["name"] in ("baseline_config", "plain47") and (
            tuple(self.extractor.names) != ("steer_lmin_s2", "polar_total")
            or config.memory.get("channels", ["absolute"])[0] != "absolute"
        ):
            raise ValueError("plain47 requires U01 then U02 and the absolute memory channel first")
        self.paired = SpectralFit(**config.spectral_fit) if config.spectral_fit is not None else None
        self.memory = EpisodeMemory(
            self.extractor.names, self.extractor.signed, config.max_steps,
            paired_names=self.paired.names if self.paired else (),
            feature_groups=self.extractor.feature_groups,
            channels_by_group=self.extractor.channels_by_group, **config.memory
        )

    def reset(self):
        self.memory.reset()
        if self.paired:
            self.paired.reset()

    def acquire(self, image, rel_pos):
        record = self.extractor.extract(image)
        paired = self.paired.append(image) if self.paired else None
        self.memory.append(rel_pos, record, paired)
        return self.memory.policy_view()
