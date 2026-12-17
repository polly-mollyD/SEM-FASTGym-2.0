import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
pytest.importorskip("onnxruntime")

from scripts.afas_rl_v2 import ObservationBuilder, fft_polar_features
from sem_agent.config import Experiment
from sem_agent.encoders import ENCODERS
from sem_agent.features import FeatureExtractor, FeatureRecord
from sem_agent.memory import EpisodeMemory


def test_plain47_features_match_authors():
    meta = json.loads(Path("pretrained/plain47_64_64_32/deploy_meta.json").read_text())
    image = np.random.default_rng(42).integers(0, 256, (388, 388), dtype=np.uint8)
    actual = FeatureExtractor([{"name": "upstream"}]).extract(image)
    expected = fft_polar_features(image, meta["polar"])
    np.testing.assert_allclose(actual.values, expected, rtol=1e-12, atol=1e-8)


@pytest.mark.parametrize("validity_flags", [True, False])
def test_plain47_matches_authors_trajectory(validity_flags):
    cfg = Experiment.load(variant="baseline_config")
    meta = json.loads(Path("pretrained/plain47_64_64_32/deploy_meta.json").read_text())
    reference = ObservationBuilder(meta)
    memory = EpisodeMemory(meta["feature_names"], (), cfg.max_steps,
                           **{**cfg.memory, "validity_flags": validity_flags})
    options = dict(cfg.encoder)
    encoder = ENCODERS[options.pop("name")](memory.space, **options)
    previous = np.zeros(3, dtype=int)
    for i, pos in enumerate([(0,0,0), (1,0,0), (0,0,0), (0,1,0),
                             (0,1,1), (0,1,0), (0,0,0), (-1,0,0)]):
        features = (10.0 + i, 1000.0 - 20*i)
        memory.append(pos, FeatureRecord(features, (True, True)))
        obs = {k: torch.from_numpy(v[None]) for k, v in memory.policy_view().items()}
        expected = reference.build(features, step_delta=np.asarray(pos)-previous)
        np.testing.assert_allclose(encoder(obs)[0].numpy(), expected, atol=2e-6)
        previous = np.asarray(pos)
