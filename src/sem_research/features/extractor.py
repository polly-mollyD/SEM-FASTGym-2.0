import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .base import Delta, DifferentialRecord, FeatureConfig, FeatureRecord, REVISION, Schema
from .differential import compare
from .preprocessing import Frame, validate
from .registry import REGISTRY


def source_hash():
    digest = sha256(REVISION.encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class FeatureExtractor:
    def __init__(self, config: FeatureConfig = FeatureConfig(), *, cache_dir=None):
        unknown = set(config.groups) - REGISTRY.keys()
        if unknown:
            raise ValueError(f"Unknown groups {sorted(unknown)}")
        self._groups = {key: REGISTRY[key] for key in config.groups}
        scalars = tuple(s for g in self._groups.values() for s in g.scalars)
        self.schema = Schema(config, scalars, max(g.min_side for g in self._groups.values()),
                             version=1 if config.polar_convention=="legacy" else 2)
        self.digest = self.schema.digest
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._source = source_hash()

    @classmethod
    def from_schema(cls, serialized: str):
        data = json.loads(serialized)
        options=dict(data["config"])
        if data.get("version")==1:
            options.setdefault("polar_convention","legacy")
        ext = cls(FeatureConfig(**options))
        if data != json.loads(ext.schema.serialize()):
            raise ValueError("Incompatible schema")
        return ext

    def feature_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.schema.scalars)

    def extract(self, image: np.ndarray, metadata=None) -> FeatureRecord:
        if metadata is not None and metadata != {}:
            raise ValueError("No metadata channels enabled")
        validate(image, self.schema.min_side)
        if self.cache_dir is None:
            return self._compute(image)
        # Require the acquired pixels on every lookup, never key by scenario or position.
        key = sha256(f"{self._source}:{self.digest}:{image.dtype.str}:{image.shape}".encode())
        key.update(np.ascontiguousarray(image))
        path = self.cache_dir / (key.hexdigest() + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if str(data["schema"]) != self.digest or data["values"].size != len(self.schema.scalars):
                    raise ValueError("Incompatible cache entry")
                return FeatureRecord(self.digest, data["values"], data["valid"], data["counts"])
        record = self._compute(image)
        with NamedTemporaryFile(dir=self.cache_dir, delete=False) as tmp:
            np.savez(tmp, values=record.values, valid=record.valid, schema=self.digest,
                     counts=np.asarray(record.frequency_counts, dtype=int))
        Path(tmp.name).replace(path)
        return record

    def _compute(self, image):
        frame = Frame(image, self.schema.config)
        blocks = {}
        values, valid = [], []
        for key, group in self._groups.items():
            if group.compute not in blocks:
                blocks[group.compute] = group.compute(frame)
            x, mask = blocks[group.compute][key]
            if len(x) != len(group.scalars) or len(mask) != len(x):
                raise ValueError(f"Unexpected dimension for {key}")
            values.extend(x)
            valid.extend(mask)
        return FeatureRecord(self.digest, np.where(valid, values, 0), valid, frame.frequency_counts)

    def compare(self, current: FeatureRecord, reference: FeatureRecord | None,
                *, applied_delta: Delta) -> DifferentialRecord:
        return compare(self.schema, self.digest, current, reference, applied_delta)
