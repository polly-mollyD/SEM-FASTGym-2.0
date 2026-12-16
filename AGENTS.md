# SEM-FASTGym experiment records

Read [record_experiment_data.md](record_experiment_data.md) before running,
evaluating or recording experiments. It defines the versioned JSON format,
field meanings, validation rules and Git workflow. Use
[the first recorded run](experiments/attention17-seed0.json) as a structural example.

- Respect the user's training permissions. For logging requests use existing
  artifacts. Keep the original UUID and record unknown values explicitly.
- For each real training run capture owner, hypothesis, configuration, seed,
  actual counters, timings and provenance. Preserve failed and cancelled runs.
- Assemble one shared JSON file per run under `experiments/` from the local
  `outputs/` artifacts. Search by UUID before creating a file. Attach one
  agreed primary evaluation, including each controller's episodes and traces.
- Check the checkpoint, scenario manifest, outcome counts and benchmark rates.
  Keep incomplete evaluation metrics unset. Protect existing primary results.
- Review the JSON and publish it to the agreed Git branch when authorized.
  Report the path, UUID, training status, evaluation outcome and publication
  status. Keep credentials, datasets and model binaries out of the record.
