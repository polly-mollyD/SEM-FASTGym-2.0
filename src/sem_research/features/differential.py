"""Pair transforms use only the two supplied measurements."""
import numpy as np

from .base import DifferentialRecord, FeatureRecord


def compare(schema, digest, current, reference, applied_delta):
    delta = tuple(applied_delta)
    if len(delta) != 3 or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                               for i in delta):
        raise ValueError("Expected three integer lattice steps (Z,X,Y)")
    n = len(schema.scalars)
    for record in (current,) if reference is None else (current, reference):
        if (not isinstance(record, FeatureRecord) or record.schema_hash != digest
                or len(record.values) != n):
            raise ValueError("Incompatible single-frame record")
    values = np.zeros(n)
    valid = np.zeros(n, dtype=bool)
    if reference is not None:
        valid = current.valid & reference.valid
        a, b = current.values.astype(float), reference.values.astype(float)
        positive = np.array([s.transform == "log_ratio" for s in schema.scalars])
        signed = valid & ~positive
        values[signed] = a[signed] - b[signed]
        use = valid & positive
        eps = schema.config.epsilon
        # The smallest tensor eigenvalue can be slightly negative from roundoff.
        values[use] = np.log(np.maximum(a[use], 0) + eps) - np.log(np.maximum(b[use], 0) + eps)
    pair = FeatureRecord(digest, values, valid)
    return DifferentialRecord(digest, pair.values, pair.valid, tuple(map(int, delta)),
                              reference is not None)
