"""Delegate both measurements to the pinned MIT-licensed SEM-FASTGym implementation."""
def upstream(frame):
    from sem_fastgym.features import DEFAULT_FEATURE_CONFIG, extract_observation

    if DEFAULT_FEATURE_CONFIG.active_feature_names != ("steer_lmin_s2", "polar_total"):
        raise ValueError("Incompatible upstream feature configuration")
    a, b = extract_observation(frame.raw)
    return {"U01": ([a], [True]), "U02": ([b], [True])}
